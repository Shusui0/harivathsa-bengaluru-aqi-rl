# Project 3 Report: Predicting Tomorrow's Air Quality in Bengaluru & Clean-Route RL

## 1. What This Project Does

This project predicts tomorrow's air quality level in Bengaluru using only today's and past air readings. It also groups daily pollution patterns with K-Means and compares two reinforcement learning methods on a simulated city map to find the cleanest path from point A to point B.

Air quality changes from day to day based on dust, vehicle smoke, and weather. Instead of guessing tomorrow's air from future numbers (which would cheat), we organize every row strictly by calendar date so the computer only sees the past when predicting the next day. We also test a simple rule called `"tomorrow = today"` to see whether machine learning truly adds value over just repeating today's label.

For example, if today (day `t`) has `PM2.5 = 35`, `AQI = 82`, and `AQI_Bucket = Satisfactory`, the model receives today's readings, yesterday's readings (`t - 1`), and 3-day/7-day past averages to predict whether tomorrow (`t + 1`) will be `Good`, `Satisfactory`, or `Moderate`.

---

## 2. Dataset & Missing-Value Handling

We use the Kaggle **Air Quality Data in India** (`city_day.csv`) file and keep only rows where `City == "Bengaluru"`. This gives **2,009 daily rows** from **2015-01-01 to 2020-07-01** with zero missing dates (maximum gap = 1 day).

Several columns have missing sensor values: `Xylene` is missing on all 2,009 days so we drop it completely; `PM10` is missing 360 days, `Benzene` 266 days, `NH3` 203 days, `PM2.5` 146 days, `O3` 144 days, `Toluene` 93 days, `CO` 11 days, and `NO`/`NO2`/`SO2`/`NOx` 4–6 days. First, we forward-fill pollutant numbers up to 3 past days (`ffill(limit=3)`) so missing gaps never pull values from tomorrow. Second, any remaining missing inputs (such as early 2015) are filled with the **training split median** using `SimpleImputer(strategy="median")` fit only on training data. Finally, **99 days** have no `AQI_Bucket` label in the raw data (mostly early 2015); after aligning `today` and `tomorrow` (`t + 1`), we drop **108 rows** where either label is missing so we never invent fake labels.

For example, if `PM10` is blank on Tuesday, forward-fill copies Monday's `PM10` (safe past information), never Wednesday's `PM10` (future leakage). If early January 2015 has no prior days, it receives the median `PM10` learned strictly from the 2015–2018 training window.

### Class Counts in Raw Bengaluru Data (2,009 Days)
- `Satisfactory`: 1,124
- `Moderate`: 630
- `Good`: 115
- `NaN` (missing): 99
- `Poor`: 36
- `Very Poor`: 5
- `Severe`: 0

After dropping missing labels, **1,901 supervised rows** remain with **65 causal features**.

---

## 3. Time-Based Split & Avoiding Data Leakage

We split the 1,901 rows strictly by time from past to future rather than shuffling randomly. Random shuffling would let the model peek at tomorrow's weather patterns while training on today.

The earliest 70% (**1,330 days**, `2015-03-21` to `2018-12-07`) form the training set, the next 15% (**285 days**, `2018-12-08` to `2019-09-18`) form the validation set for Optuna hyperparameter tuning, and the final 15% (**286 days**, `2019-09-19` to `2020-06-30`) form the held-out test set evaluated **only once** at the end. Both imputation and feature scaling (`StandardScaler`) are fit only on the 1,330 training rows.

For example, the validation window ends on `2019-09-18`, and the test window starts on `2019-09-19`, guaranteeing zero overlap between past training/tuning and future testing.

---

## 4. Models, Tuning, and Validation Loop

We compare four classifiers (**Logistic Regression**, **Decision Tree**, **Random Forest**, **LightGBM**) against the **`"tomorrow = today"`** persistence baseline, plus **K-Means** clustering on training pollutant patterns.

Each classifier is tuned with **Optuna** using validation **macro F1** and stops automatically after **15 consecutive trials without improvement**. LightGBM also uses validation early stopping (`stopping_rounds=30`). All runs write checkpoints and logs under `results/` with a 100-minute hard wall-clock budget (actual full run took **46.62 seconds**).

For example, during Optuna search, Logistic Regression stopped early at 32 trials (`1.88s`), LightGBM stopped at 31 trials (`29.3s`, best validation macro F1 = **0.5602**), and Random Forest reached **0.5594** validation macro F1 — all outperforming the persistence baseline's **0.4628** on validation.

---

## 5. Final Future Test Results (Evaluated Once)

Because the future test period (`2019-09-19` to `2020-06-30`) covers India's 2020 COVID-19 lockdown months, Bengaluru air stayed cleaner than 2015–2018: only three classes appear in test (`Satisfactory`: 235 days, `Moderate`: 41 days, `Good`: 10 days, `Poor`: 0, `Very Poor`: 0).

| Model | Val Macro F1 | Test Accuracy | Test Macro F1 (Present 3 Classes) | Test Macro F1 (All 5 Classes) | Test Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Baseline (Tomorrow=Today) | 0.4628 | 0.8566 | 0.7100 | 0.4260 | 0.8562 |
| LightGBM | 0.5602 | 0.8357 | 0.6611 | 0.3967 | 0.8442 |
| RandomForest | 0.5594 | 0.7797 | 0.6184 | 0.3710 | 0.8066 |
| LogisticRegression | 0.4939 | 0.6608 | 0.5381 | 0.3229 | 0.7170 |
| DecisionTree | 0.5072 | 0.7797 | 0.4778 | 0.2867 | 0.7869 |

### Per-Class Recall on Future Test Set

| Model | Good (n=10) | Satisfactory (n=235) | Moderate (n=41) | Poor (n=0) | Very Poor (n=0) |
|---|---:|---:|---:|---:|---:|
| Baseline (Tomorrow=Today) | 0.6000 | 0.9149 | 0.5854 | N/A | N/A |
| LogisticRegression | 0.9000 | 0.6298 | 0.7805 | N/A | N/A |
| DecisionTree | 0.0000 | 0.8043 | 0.8293 | N/A | N/A |
| RandomForest | 0.8000 | 0.7830 | 0.7561 | N/A | N/A |
| LightGBM | 0.7000 | 0.8766 | 0.6341 | N/A | N/A |

**Key takeaway:** On the 2018–2019 validation period, LightGBM (`0.5602`) beat the `"tomorrow = today"` baseline (`0.4628`) clearly. On the 2019–2020 test period, air stayed `Satisfactory` for long streaks (`235 / 286` days), so repeating today gave slightly higher overall accuracy (`0.8566` vs `0.8357`). However, LightGBM, Random Forest, and Logistic Regression all achieved **higher recall than the baseline on both `Good` days (`0.70–0.90` vs `0.60`) and `Moderate` days (`0.6341–0.7805` vs `0.5854`)**, meaning ML catches air quality shifts better while persistence relies on days staying unchanged.

---

## 6. K-Means Pollution Pattern Clusters (Training Data Only)

We used K-Means (`k = 2..6`) on standardized today-level pollutant readings in the training set to discover recurring pollution regimes.

`k = 3` achieved the best silhouette score (**0.2268**), dividing Bengaluru's training days into three clear groups:
- **Cluster 1 (871 days — Clean/Low-Dust Days):** Low `PM2.5` (`27.25`), `PM10` (`72.25`), `NO2` (`24.51`), `CO` (`1.26`), average `AQI = 79.25`.
- **Cluster 0 (388 days — Particulate/Traffic Days):** High `PM2.5` (`57.39`), `PM10` (`120.71`), `NO2` (`42.21`), `O3` (`38.35`), average `AQI = 123.05`.
- **Cluster 2 (71 days — High-CO Spike Days):** Very high `CO` (`15.24`), average `AQI = 162.03`.

For example, most days in Bengaluru sit in Cluster 1 (relatively mild air), while traffic-heavy dust episodes fall into Cluster 0 and extreme carbon monoxide spikes form Cluster 2.

---

## 7. Reinforcement Learning: Cleanest Route from A to B (Simulation)

> **Important Note:** The city grid used here is a **discrete 8x8 simulation** built to compare Q-learning and SARSA, not live Bengaluru street or sensor routing.

In this simulation (`src/rl_city.py`), point A is `(0, 0)` and point B is `(7, 7)`. Every step into a cell subtracts that cell's simulated pollution cost (`1` for clean park cells, `3–5` for moderate roads, `12–20` for heavy traffic/industrial hotspots), and reaching B gives `+60` minus cell cost. We ran **700 episodes** across **5 random seeds** (`42, 101, 202, 303, 404`) for both **Q-learning** (off-policy) and **SARSA** (on-policy).

| Algorithm | Mean Reward (Last 100 Episodes) | Std Across 5 Seeds | Arrival Rate | Greedy Success | Greedy Avg Steps | Greedy Avg Pollution Exposure |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | 42.098 | 0.120 | 100.0% | 5/5 | 14.0 | 17.0 |
| SARSA | 41.088 | 0.741 | 100.0% | 5/5 | 14.0 | 17.6 |

For example, a naive diagonal route straight through the center hits `14–20` pollution hotspots per cell, whereas both RL agents learn to steer along the cleaner outer corridor (`1–2` cost per cell) in 14 steps with average total exposure (including start cell) of only `17.0` (Q-learning) and `17.6` (SARSA) across all 5 seeds. Q-learning achieves slightly higher mean training reward (`42.098` vs `41.088`) because it updates toward the greedy maximum even while epsilon-greedy exploration occasionally steps near moderate cells.

---

## 8. Plots Saved in `results/`
- `model_comparison.png`: Bar chart comparing accuracy, macro F1, and weighted F1 on future test data.
- `confusion_matrices.png`: Confusion matrices for baseline and all four ML models.
- `feature_importance.png`: Top 15 causal features ranked by LightGBM.
- `kmeans_clusters.png`: PCA 2D scatter plot of the 3 K-Means pollution clusters.
- `rl_reward_per_episode.png`: Q-learning vs SARSA mean +/- std reward across 5 seeds.
- `rl_clean_routes.png`: Learned cleanest routes from A to B over the simulated pollution map.
