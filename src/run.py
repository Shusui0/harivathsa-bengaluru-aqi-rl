"""Project 3 (Harivathsa_M_S): Predict tomorrow's Bengaluru AQI category + clean-route RL.

Single entry point: `python src/run.py`
Strict rules enforced:
- Uses ONLY today's and earlier values as features (no future leakage).
- Chronological train/val/test split (past -> future); test set used once at end.
- Imputation and scaling fit on training split only.
- 100-minute hard timer, 15-trial Optuna early stopping, run log + checkpoints.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import optuna
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier, early_stopping

from rl_city import run_rl_experiment


optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
MAX_TRAIN_SECONDS = 100 * 60  # Hard 100-minute project limit
PATIENCE_TRIALS = 15
BUCKET_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor"]
POLLUTANT_COLS = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "AQI",
]


class OptunaEarlyStopper:
    """Stop Optuna study after `patience` consecutive trials with no improvement."""

    def __init__(self, patience: int = PATIENCE_TRIALS, deadline: float | None = None) -> None:
        self.patience = patience
        self.deadline = deadline
        self.best_value: float | None = None
        self.no_improve = 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            study.stop()
            return
        if trial.value is None:
            return
        if self.best_value is None or trial.value > self.best_value + 1e-6:
            self.best_value = trial.value
            self.no_improve = 0
        else:
            self.no_improve += 1
        if self.no_improve >= self.patience:
            study.stop()


def log_event(log_path: Path, event: dict) -> None:
    event["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def check_gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return out or "No GPU reported"
    except Exception as exc:
        return f"nvidia-smi unavailable ({exc})"


def ensure_dataset(data_dir: Path) -> Path:
    csv_path = data_dir / "city_day.csv"
    if csv_path.exists():
        return csv_path
    import kagglehub
    downloaded = Path(kagglehub.dataset_download("rohanrao/air-quality-data-in-india", path="city_day.csv"))
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(downloaded.read_bytes())
    return csv_path


def load_and_engineer_bengaluru(csv_path: Path) -> tuple[pd.DataFrame, list[str], dict]:
    """Load Bengaluru rows, inspect data, and create strictly causal lag/rolling features."""
    raw = pd.read_csv(csv_path)
    blr = raw[raw["City"] == "Bengaluru"].copy()
    blr["Date"] = pd.to_datetime(blr["Date"])
    blr = blr.sort_values("Date").drop_duplicates(subset=["Date"])
    full_dates = pd.date_range(blr["Date"].min(), blr["Date"].max(), freq="D")
    blr = blr.set_index("Date").reindex(full_dates).rename_axis("Date").reset_index()

    missing_summary = blr.isna().sum().to_dict()
    bucket_counts = blr["AQI_Bucket"].value_counts(dropna=False).to_dict()
    bucket_counts_str = {("NaN" if pd.isna(k) else str(k)): int(v) for k, v in bucket_counts.items()}

    # Xylene is 100% missing (2009/2009) in Bengaluru, so drop it explicitly.
    if "Xylene" in blr.columns:
        blr = blr.drop(columns=["Xylene"])

    # Causal missing-value handling: forward-fill only up to 3 past days (never backward-fill).
    feat_df = pd.DataFrame(index=blr.index)
    feat_df["Date"] = blr["Date"]
    causal_vals = blr[POLLUTANT_COLS].ffill(limit=3)

    for col in POLLUTANT_COLS:
        s = causal_vals[col]
        feat_df[col] = s
        feat_df[f"{col}_lag1"] = s.shift(1)
        feat_df[f"{col}_roll3"] = s.rolling(3, min_periods=1).mean()
        feat_df[f"{col}_roll7"] = s.rolling(7, min_periods=1).mean()
        feat_df[f"{col}_diff1"] = s.diff(1)

    # Calendar cycles for today (day t)
    feat_df["month_sin"] = np.sin(2 * np.pi * blr["Date"].dt.month / 12.0)
    feat_df["month_cos"] = np.cos(2 * np.pi * blr["Date"].dt.month / 12.0)
    feat_df["dow_sin"] = np.sin(2 * np.pi * blr["Date"].dt.day_of_week / 7.0)
    feat_df["dow_cos"] = np.cos(2 * np.pi * blr["Date"].dt.day_of_week / 7.0)

    bucket_to_id = {name: i for i, name in enumerate(BUCKET_ORDER)}
    feat_df["today_bucket"] = blr["AQI_Bucket"]
    feat_df["today_bucket_id"] = blr["AQI_Bucket"].map(bucket_to_id)
    feat_df["target_bucket"] = blr["AQI_Bucket"].shift(-1)
    feat_df["target_id"] = feat_df["target_bucket"].map(bucket_to_id)

    # Drop rows with missing today or tomorrow real AQI_Bucket (zero synthetic labels)
    valid = feat_df.dropna(subset=["today_bucket_id", "target_id"]).copy().reset_index(drop=True)
    valid["today_bucket_id"] = valid["today_bucket_id"].astype(int)
    valid["target_id"] = valid["target_id"].astype(int)

    feature_cols = [
        c for c in valid.columns
        if c not in {"Date", "today_bucket", "target_bucket", "target_id"}
    ]

    info = {
        "raw_bengaluru_rows": int(len(blr)),
        "date_min": str(blr["Date"].min().date()),
        "date_max": str(blr["Date"].max().date()),
        "raw_missing_counts": {k: int(v) for k, v in missing_summary.items()},
        "raw_bucket_counts": bucket_counts_str,
        "valid_supervised_rows": int(len(valid)),
        "dropped_missing_label_rows": int(len(blr) - len(valid)),
        "num_features": len(feature_cols),
    }
    return valid, feature_cols, info


def tune_and_fit_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_labels: list[int],
    deadline: float,
    max_trials: int = 40,
) -> tuple[object, dict, float]:
    """Tune a classifier with Optuna + 15-trial early stopping on validation macro F1."""

    train_classes = set(np.unique(y_train).tolist())
    val_mask = np.isin(y_val, list(train_classes))
    X_val_lgb, y_val_lgb = X_val[val_mask], y_val[val_mask]

    def eval_val(model) -> float:
        preds = model.predict(X_val)
        return float(f1_score(y_val, preds, labels=val_labels, average="macro", zero_division=0))

    def objective(trial: optuna.Trial) -> float:
        if name == "LogisticRegression":
            c = trial.suggest_float("C", 1e-3, 20.0, log=True)
            cw = trial.suggest_categorical("class_weight", [None, "balanced"])
            model = LogisticRegression(C=c, class_weight=cw, max_iter=1500, random_state=SEED)
            model.fit(X_train, y_train)
            return eval_val(model)

        if name == "DecisionTree":
            model = DecisionTreeClassifier(
                max_depth=trial.suggest_int("max_depth", 2, 16),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 30),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
                class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
                random_state=SEED,
            )
            model.fit(X_train, y_train)
            return eval_val(model)

        if name == "RandomForest":
            model = RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 50, 350, step=50),
                max_depth=trial.suggest_int("max_depth", 3, 20),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 15),
                class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
                n_jobs=-1,
                random_state=SEED,
            )
            model.fit(X_train, y_train)
            return eval_val(model)

        if name == "LightGBM":
            model = LGBMClassifier(
                n_estimators=600,
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                num_leaves=trial.suggest_int("num_leaves", 7, 63),
                max_depth=trial.suggest_int("max_depth", 3, 12),
                min_child_samples=trial.suggest_int("min_child_samples", 5, 40),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val_lgb, y_val_lgb)],
                callbacks=[early_stopping(stopping_rounds=30, verbose=False)],
            )
            return eval_val(model)

        raise ValueError(f"Unknown model name: {name}")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    stopper = OptunaEarlyStopper(patience=PATIENCE_TRIALS, deadline=deadline)
    study.optimize(objective, n_trials=max_trials, callbacks=[stopper])

    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        raise RuntimeError(f"No completed Optuna trials for {name} before deadline.")
    bp = study.best_params
    if name == "LogisticRegression":
        best_model = LogisticRegression(C=bp["C"], class_weight=bp["class_weight"], max_iter=1500, random_state=SEED)
        best_model.fit(X_train, y_train)
    elif name == "DecisionTree":
        best_model = DecisionTreeClassifier(**bp, random_state=SEED)
        best_model.fit(X_train, y_train)
    elif name == "RandomForest":
        best_model = RandomForestClassifier(**bp, n_jobs=-1, random_state=SEED)
        best_model.fit(X_train, y_train)
    else:
        best_model = LGBMClassifier(n_estimators=600, **bp, random_state=SEED, n_jobs=-1, verbose=-1)
        best_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val_lgb, y_val_lgb)],
            callbacks=[early_stopping(stopping_rounds=30, verbose=False)],
        )

    val_macro_f1 = eval_val(best_model)
    return best_model, {"best_params": bp, "n_trials": len(study.trials)}, val_macro_f1


def run_kmeans_analysis(
    X_train_raw: pd.DataFrame,
    imputer: SimpleImputer,
    scaler: StandardScaler,
    feature_cols: list[str],
    results_dir: Path,
) -> dict:
    """Fit K-Means on training today-only pollutant patterns and plot PCA clusters."""
    pollutant_idx = [feature_cols.index(c) for c in POLLUTANT_COLS]
    X_imp = imputer.transform(X_train_raw)[:, pollutant_idx]
    X_sc = scaler.transform(imputer.transform(X_train_raw))[:, pollutant_idx]

    best_k, best_sil, best_km = 3, -1.0, None
    scores = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        labels = km.fit_predict(X_sc)
        sil = float(silhouette_score(X_sc, labels))
        scores[k] = round(sil, 4)
        if sil > best_sil:
            best_sil, best_k, best_km = sil, k, km

    assert best_km is not None
    cluster_labels = best_km.predict(X_sc)
    df_c = pd.DataFrame(X_imp, columns=POLLUTANT_COLS)
    df_c["cluster"] = cluster_labels
    summary_df = df_c.groupby("cluster").agg(["count", "mean"]).round(2)
    profile = df_c.groupby("cluster")[["PM2.5", "PM10", "NO2", "CO", "O3", "AQI"]].mean().round(2)
    profile["days"] = df_c.groupby("cluster").size()
    profile.to_csv(results_dir / "kmeans_clusters.csv")

    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(X_sc)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=cluster_labels, cmap="viridis", alpha=0.65, s=18)
    ax.set_title(f"Bengaluru Train Pollution Patterns: K-Means (k={best_k}, silhouette={best_sil:.3f})")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(results_dir / "kmeans_clusters.png", dpi=150)
    plt.close(fig)
    del summary_df
    return {"best_k": best_k, "silhouette_scores": scores, "best_silhouette": round(best_sil, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Harivathsa_M_S: Bengaluru AQI + Clean Route RL")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and retrain")
    args = parser.parse_args()

    t0 = time.monotonic()
    deadline = t0 + MAX_TRAIN_SECONDS

    root_dir = Path(__file__).resolve().parent.parent
    data_dir = root_dir / "data"
    models_dir = root_dir / "models"
    results_dir = root_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "run_log.jsonl"
    ckpt_path = results_dir / "checkpoint.json"

    if args.no_resume and ckpt_path.exists():
        ckpt_path.unlink()

    gpu_info = check_gpu()
    print(f"GPU check: {gpu_info}")
    log_event(log_path, {"stage": "startup", "gpu": gpu_info, "budget_minutes": 100})

    csv_path = ensure_dataset(data_dir)
    df, feature_cols, data_info = load_and_engineer_bengaluru(csv_path)
    print("Dataset check:", json.dumps(data_info, indent=2))
    log_event(log_path, {"stage": "data_check", **data_info})

    # Chronological 70% train / 15% val / 15% test
    n = len(df)
    i1 = int(0.70 * n)
    i2 = int(0.85 * n)
    train_df = df.iloc[:i1].copy()
    val_df = df.iloc[i1:i2].copy()
    test_df = df.iloc[i2:].copy()

    assert train_df["Date"].max() < val_df["Date"].min(), "Chronological leakage train->val!"
    assert val_df["Date"].max() < test_df["Date"].min(), "Chronological leakage val->test!"

    # Fit imputer and scaler strictly on training split
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = scaler.fit_transform(imputer.fit_transform(train_df[feature_cols]))
    X_val = scaler.transform(imputer.transform(val_df[feature_cols]))
    X_test = scaler.transform(imputer.transform(test_df[feature_cols]))

    y_train = train_df["target_id"].to_numpy()
    y_val = val_df["target_id"].to_numpy()
    y_test = test_df["target_id"].to_numpy()

    val_present = sorted(np.unique(y_val).tolist())
    test_present = sorted(np.unique(y_test).tolist())

    # Baseline: "tomorrow = today"
    y_val_base = val_df["today_bucket_id"].to_numpy()
    y_test_base = test_df["today_bucket_id"].to_numpy()
    val_base_f1 = float(f1_score(y_val, y_val_base, labels=val_present, average="macro", zero_division=0))
    print(f"Baseline (tomorrow = today) | Val macro F1 (present classes): {val_base_f1:.4f}")

    # Load checkpoint if resuming
    checkpoint = {}
    if ckpt_path.exists() and not args.no_resume:
        checkpoint = json.loads(ckpt_path.read_text())

    trained_models: dict[str, object] = {}
    val_scores: dict[str, float] = {"Baseline (Tomorrow=Today)": val_base_f1}

    for model_name in ["LogisticRegression", "DecisionTree", "RandomForest", "LightGBM"]:
        model_file = models_dir / f"{model_name}.joblib"
        if model_name in checkpoint.get("completed", {}) and model_file.exists():
            print(f"[Resume] Loading cached {model_name}")
            trained_models[model_name] = joblib.load(model_file)
            val_scores[model_name] = checkpoint["completed"][model_name]["val_macro_f1"]
            continue

        if time.monotonic() >= deadline:
            print("Hard 100-minute budget reached; stopping model loop.")
            break

        m_t0 = time.monotonic()
        model, info, val_f1 = tune_and_fit_model(
            model_name, X_train, y_train, X_val, y_val, val_present, deadline
        )
        elapsed = round(time.monotonic() - m_t0, 2)
        joblib.dump(model, model_file)
        trained_models[model_name] = model
        val_scores[model_name] = val_f1
        checkpoint.setdefault("completed", {})[model_name] = {
            "val_macro_f1": round(val_f1, 4),
            "elapsed_sec": elapsed,
            **info,
        }
        ckpt_path.write_text(json.dumps(checkpoint, indent=2))
        log_event(log_path, {"stage": "train", "model": model_name, "val_macro_f1": val_f1, "elapsed_sec": elapsed, **info})
        print(f"{model_name:20s} | Val macro F1: {val_f1:.4f} | trials: {info['n_trials']} | {elapsed}s")

    # Save preprocessing artifacts
    joblib.dump({"imputer": imputer, "scaler": scaler, "feature_cols": feature_cols}, models_dir / "preprocess.joblib")

    # Unsupervised K-Means pollution pattern clustering (train only)
    km_summary = run_kmeans_analysis(train_df[feature_cols], imputer, scaler, feature_cols, results_dir)
    log_event(log_path, {"stage": "kmeans", **km_summary})

    # Single final evaluation on held-out future test set
    test_preds: dict[str, np.ndarray] = {"Baseline (Tomorrow=Today)": y_test_base}
    for name, model in trained_models.items():
        test_preds[name] = model.predict(X_test)

    rows = []
    per_class_rows = []
    for name, preds in test_preds.items():
        acc = float(accuracy_score(y_test, preds))
        macro_f1_present = float(f1_score(y_test, preds, labels=test_present, average="macro", zero_division=0))
        macro_f1_all5 = float(f1_score(y_test, preds, labels=list(range(5)), average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        recalls = recall_score(y_test, preds, labels=list(range(5)), average=None, zero_division=0)
        rows.append({
            "Model": name,
            "Val_Macro_F1": round(val_scores.get(name, np.nan), 4),
            "Test_Accuracy": round(acc, 4),
            "Test_Macro_F1_Present": round(macro_f1_present, 4),
            "Test_Macro_F1_All5": round(macro_f1_all5, 4),
            "Test_Weighted_F1": round(weighted_f1, 4),
        })
        pc = {"Model": name}
        for idx, bname in enumerate(BUCKET_ORDER):
            support = int((y_test == idx).sum())
            pc[f"Recall_{bname} (n={support})"] = round(float(recalls[idx]), 4) if support > 0 else np.nan
        per_class_rows.append(pc)

    metrics_df = pd.DataFrame(rows).sort_values("Test_Macro_F1_Present", ascending=False)
    per_class_df = pd.DataFrame(per_class_rows)
    metrics_df.to_csv(results_dir / "metrics_table.csv", index=False)
    per_class_df.to_csv(results_dir / "per_class_recall.csv", index=False)

    print("\n=== Final Future Test Set Results (Evaluated Once) ===")
    print(metrics_df.to_string(index=False))
    print("\n=== Per-Class Recall on Test Set ===")
    print(per_class_df.to_string(index=False))

    # Plots: Model comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    plot_df = metrics_df.melt(id_vars="Model", value_vars=["Test_Accuracy", "Test_Macro_F1_Present", "Test_Weighted_F1"])
    sns.barplot(data=plot_df, x="Model", y="value", hue="variable", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Bengaluru Tomorrow AQI Prediction: Future Test Set")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Plots: Confusion matrices for all models
    n_models = len(test_preds)
    fig, axes = plt.subplots(1, n_models, figsize=(4.2 * n_models, 4.0))
    if n_models == 1:
        axes = [axes]
    present_names = [BUCKET_ORDER[i] for i in test_present]
    for ax, (name, preds) in zip(axes, test_preds.items()):
        cm = confusion_matrix(y_test, preds, labels=test_present)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=present_names, yticklabels=present_names, ax=ax, cbar=False)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Plot: Top features from RandomForest or LightGBM
    best_tree_name = "LightGBM" if "LightGBM" in trained_models else "RandomForest"
    if best_tree_name in trained_models:
        imp = trained_models[best_tree_name].feature_importances_
        top_idx = np.argsort(imp)[-15:]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh([feature_cols[i] for i in top_idx], imp[top_idx], color="#2ca02c")
        ax.set_title(f"Top 15 Causal Features ({best_tree_name})")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(results_dir / "feature_importance.png", dpi=150)
        plt.close(fig)

    # RL Simulation
    rl_summary = run_rl_experiment(results_dir)
    total_sec = round(time.monotonic() - t0, 2)
    summary_payload = {
        "data_info": data_info,
        "split_dates": {
            "train": [str(train_df["Date"].min().date()), str(train_df["Date"].max().date()), len(train_df)],
            "val": [str(val_df["Date"].min().date()), str(val_df["Date"].max().date()), len(val_df)],
            "test": [str(test_df["Date"].min().date()), str(test_df["Date"].max().date()), len(test_df)],
        },
        "kmeans": km_summary,
        "rl": rl_summary,
        "total_runtime_seconds": total_sec,
        "classification_report_best": classification_report(
            y_test,
            test_preds[metrics_df.iloc[0]["Model"]],
            labels=test_present,
            target_names=present_names,
            zero_division=0,
            output_dict=True,
        ),
    }
    (results_dir / "run_summary.json").write_text(json.dumps(summary_payload, indent=2))
    log_event(log_path, {"stage": "complete", "total_runtime_seconds": total_sec})
    print(f"\nCompleted Project 3 in {total_sec}s. Results saved to {results_dir}")


if __name__ == "__main__":
    main()
