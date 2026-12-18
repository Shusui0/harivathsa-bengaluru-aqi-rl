"""Simulated city grid RL for cleanest route from A to B (Q-learning vs SARSA).

NOTE: This city pollution grid is a simulation environment comparing Q-learning
and SARSA over 5 random seeds, not live Bengaluru traffic/sensor routing.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class CityPollutionGrid:
    """8x8 simulated Bengaluru-inspired grid where each cell has pollution cost."""

    def __init__(self) -> None:
        # Pollution penalty per cell (1=park/clean, 3-5=moderate, 12-20=hotspot)
        self.pollution = np.array([
            [1, 1, 2, 4, 8, 6, 3, 2],
            [1, 2, 3, 14, 16, 10, 4, 2],
            [1, 2, 12, 18, 20, 12, 5, 2],
            [2, 2, 3, 10, 14, 8, 4, 2],
            [2, 1, 1, 2, 4, 6, 4, 2],
            [3, 2, 1, 1, 2, 12, 8, 3],
            [4, 3, 2, 1, 1, 2, 4, 2],
            [5, 4, 3, 2, 1, 1, 1, 1],
        ], dtype=np.float64)
        self.rows, self.cols = self.pollution.shape
        self.start = (0, 0)  # Point A
        self.goal = (7, 7)   # Point B
        self.state = self.start

    def reset(self) -> tuple[int, int]:
        self.state = self.start
        return self.state

    def step(self, action: int) -> tuple[tuple[int, int], float, bool]:
        dr, dc = ACTIONS[action]
        r, c = self.state
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.rows and 0 <= nc < self.cols):
            return self.state, -10.0, False
        self.state = (nr, nc)
        if self.state == self.goal:
            return self.state, 60.0 - float(self.pollution[nr, nc]), True
        return self.state, -float(self.pollution[nr, nc]), False


def _choose(q: np.ndarray, s: tuple[int, int], eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(0, len(ACTIONS)))
    vals = q[s[0], s[1]]
    best = np.flatnonzero(vals == vals.max())
    return int(rng.choice(best))


def train_tabular(
    algo: str,
    seed: int,
    episodes: int = 700,
    alpha: float = 0.2,
    gamma: float = 0.96,
    max_steps: int = 100,
) -> tuple[np.ndarray, list[float], list[bool]]:
    rng = np.random.default_rng(seed)
    env = CityPollutionGrid()
    q = np.zeros((env.rows, env.cols, len(ACTIONS)), dtype=np.float64)
    rewards: list[float] = []
    arrived: list[bool] = []

    for ep in range(episodes):
        eps = max(0.05, 1.0 - 0.95 * (ep / max(1, int(episodes * 0.75))))
        s = env.reset()
        a = _choose(q, s, eps, rng) if algo != "q_learning" else 0
        ep_reward = 0.0
        reached = False

        for _ in range(max_steps):
            if algo == "q_learning":
                a = _choose(q, s, eps, rng)
            ns, r, done = env.step(a)
            ep_reward += r
            if algo == "q_learning":
                target = r if done else r + gamma * float(np.max(q[ns[0], ns[1]]))
                q[s[0], s[1], a] += alpha * (target - q[s[0], s[1], a])
                s = ns
            else:
                na = _choose(q, ns, eps, rng) if not done else 0
                target = r if done else r + gamma * float(q[ns[0], ns[1], na])
                q[s[0], s[1], a] += alpha * (target - q[s[0], s[1], a])
                s, a = ns, na
            if done:
                reached = True
                break
        rewards.append(ep_reward)
        arrived.append(reached)

    return q, rewards, arrived


def _rollout_greedy(env: CityPollutionGrid, q: np.ndarray, max_steps: int = 60) -> tuple[list[tuple[int, int]], float, bool]:
    s = env.reset()
    path = [s]
    visited = {s}
    total_pollution = float(env.pollution[s])
    for _ in range(max_steps):
        a = int(np.argmax(q[s[0], s[1]]))
        ns, _, done = env.step(a)
        if not done and ns in visited:
            return path, total_pollution, False
        path.append(ns)
        total_pollution += float(env.pollution[ns])
        if done:
            return path, total_pollution, True
        visited.add(ns)
        s = ns
    return path, total_pollution, False


def run_rl_experiment(results_dir: Path, seeds: tuple[int, ...] = (42, 101, 202, 303, 404)) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    episodes = 700
    summary: dict[str, dict] = {
        "note": "Simulated 8x8 city pollution grid from A=(0,0) to B=(7,7).",
        "seeds": list(seeds),
        "episodes": episodes,
    }
    curves: dict[str, np.ndarray] = {}
    last_q: dict[str, np.ndarray] = {}

    for algo in ("q_learning", "sarsa"):
        all_r, all_a, greedy_ok, greedy_steps, greedy_pol = [], [], [], [], []
        for s in seeds:
            q, rew, arr = train_tabular(algo, seed=s, episodes=episodes)
            all_r.append(rew)
            all_a.append(arr)
            last_q[algo] = q
            p, pol, ok = _rollout_greedy(CityPollutionGrid(), q)
            greedy_ok.append(ok)
            if ok:
                greedy_steps.append(len(p) - 1)
                greedy_pol.append(pol)
        mat = np.asarray(all_r, dtype=np.float64)
        a_mat = np.asarray(all_a, dtype=np.float64)
        curves[algo] = mat
        summary[algo] = {
            "mean_reward_last_100": round(float(mat[:, -100:].mean()), 3),
            "std_reward_last_100": round(float(mat[:, -100:].mean(axis=1).std()), 3),
            "arrival_rate_last_100": round(float(a_mat[:, -100:].mean()), 4),
            "greedy_success_seeds": f"{sum(greedy_ok)}/{len(seeds)}",
            "greedy_path_steps": round(float(np.mean(greedy_steps)), 2) if greedy_steps else None,
            "greedy_path_pollution_exposure": round(float(np.mean(greedy_pol)), 2) if greedy_pol else None,
        }

    fig, ax = plt.subplots(figsize=(8, 4.5))
    kernel = np.ones(20) / 20
    for algo, label, color in [("q_learning", "Q-learning", "#1f77b4"), ("sarsa", "SARSA", "#d62728")]:
        sm = np.array([np.convolve(row, kernel, mode="valid") for row in curves[algo]])
        x = np.arange(sm.shape[1]) + 20
        mean, std = sm.mean(axis=0), sm.std(axis=0)
        ax.plot(x, mean, label=label, color=color, linewidth=2)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2)
    ax.set_title("Simulated City Clean-Route Grid: Q-learning vs SARSA (5 Seeds)")
    ax.set_xlabel("Episode (20-episode moving average)")
    ax.set_ylabel("Reward per Episode")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "rl_reward_per_episode.png", dpi=150)
    plt.close(fig)

    env = CityPollutionGrid()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (algo, title) in zip(axes, [("q_learning", "Q-learning Route"), ("sarsa", "SARSA Route")]):
        ax.imshow(env.pollution, cmap="YlOrRd")
        path, pol_cost, _ = _rollout_greedy(env, last_q[algo])
        ys = [p[0] for p in path]
        xs = [p[1] for p in path]
        ax.plot(xs, ys, marker="o", color="#1f77b4", linewidth=2.5, markersize=5)
        ax.scatter([env.start[1]], [env.start[0]], color="green", s=80, label="A (Start)")
        ax.scatter([env.goal[1]], [env.goal[0]], color="cyan", s=100, marker="*", label="B (Goal)")
        ax.set_title(f"{title} (Sim, Exposure={pol_cost:.0f})")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "rl_clean_routes.png", dpi=150)
    plt.close(fig)

    (results_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run_rl_experiment(Path(__file__).resolve().parent.parent / "results"), indent=2))
