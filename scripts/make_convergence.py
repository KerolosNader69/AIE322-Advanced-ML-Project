"""Convergence plot: training reward per episode, 100-episode moving average, mean +/- std across seeds.

Reads agents/logs/{qlearning,reinforce}_seed*.csv and writes docs/figures/convergence.png.
Run from the project root:  python -m scripts.make_convergence
"""
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
WINDOW = 100


def load(pattern):
    curves = []
    for path in sorted(glob.glob(os.path.join(ROOT, "agents", "logs", pattern))):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        rewards = np.array([float(r["reward"]) for r in rows])
        curves.append(np.convolve(rewards, np.ones(WINDOW) / WINDOW, mode="valid"))
    return np.array(curves)


def main():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for pattern, label, color in (("qlearning_seed*.csv", "Q-learning", "#1f77b4"),
                                  ("reinforce_seed*.csv", "REINFORCE", "#d62728")):
        c = load(pattern)
        x = np.arange(WINDOW, WINDOW + c.shape[1])
        mean, std = c.mean(axis=0), c.std(axis=0)
        ax.plot(x, mean, color=color, label=f"{label} (n={len(c)} seeds)")
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2)
    ax.axhline(77.39, color="grey", ls="--", lw=1, label="DP greedy policy, avg reward (eval)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode reward (100-episode moving avg)")
    ax.set_title("Training convergence: mean and std across seeds")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(ROOT, "docs", "figures", "convergence.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
