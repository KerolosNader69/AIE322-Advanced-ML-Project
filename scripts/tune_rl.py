"""Hyperparameter search for Q-learning and REINFORCE.

Each configuration is trained on the training seeds (0-4) and scored on VALIDATION seeds 500-599
(100 greedy episodes per seed). Evaluation seeds 1000+ are never used here, so the final numbers
stay clean. The best configuration by mean validation success rate is written to
agents/tuned_config.json, which the final runs read.

Run from the project root:  python -m scripts.tune_rl
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agents.qlearning import QLearningAgent  # noqa: E402
from agents.reinforce import ReinforceAgent  # noqa: E402
from env import FuelNavigatorEnv  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TRAIN_SEEDS = (0, 1, 2, 3, 4)
VAL_SEEDS = range(500, 600)

QL_GRID = {"decay_episodes": [1000, 2500, 4000, 4500, 5000], "q_init": [0.0, 10.0]}
RF_GRID = {"lr": [0.001, 0.003, 0.01, 0.02, 0.03], "baseline_beta": [0.5, 0.9, 0.99]}


def score(make_agent):
    """Mean validation success and mean validation reward over the training seeds' agents."""
    succ, rew = [], []
    for seed in TRAIN_SEEDS:
        agent = make_agent(seed).train()
        m = agent.evaluate(len(VAL_SEEDS), seeds=VAL_SEEDS)
        succ.append(m["success_rate"])
        rew.append(m["avg_reward"])
    return float(np.mean(succ)), float(np.mean(rew))


def search(name, cls, grid):
    keys = list(grid)
    results = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        s, r = score(lambda seed, p=params: cls(FuelNavigatorEnv(seed=seed), seed=seed, **p))
        results.append({"params": params, "val_success": round(s, 4), "val_avg_reward": round(r, 3)})
        print(f"{name} {params}  val success={s:.3f}  val reward={r:.2f}", flush=True)
    best = max(results, key=lambda x: (x["val_success"], x["val_avg_reward"]))
    return best, results


def main():
    ql_best, ql_all = search("QL", QLearningAgent, QL_GRID)
    rf_best, rf_all = search("RF", ReinforceAgent, RF_GRID)
    out = {"validation_seeds": "500..599", "training_seeds": list(TRAIN_SEEDS),
           "qlearning": {"best": ql_best, "all": ql_all},
           "reinforce": {"best": rf_best, "all": rf_all}}
    with open(os.path.join(ROOT, "agents", "tuned_config.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("best QL:", ql_best)
    print("best RF:", rf_best)


if __name__ == "__main__":
    sys.exit(main())
