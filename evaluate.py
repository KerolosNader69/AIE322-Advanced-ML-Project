"""One shared evaluation for all methods.

Protocol (docs/SETUP.md): 5 training seeds (0-4); each trained policy is evaluated greedily on
100 held-out episodes per seed, using evaluation seeds 1000-1099 that are never used for training
or tuning. The same evaluation seeds are used for every method. Mean and standard deviation are
reported across the 5 seeds. DP is deterministic, so it is trained once and evaluated on the same
seeds. The random baseline draws uniform actions on the same seeds, split into five blocks of 20.

Outputs:
  results/results.json     all metrics, per seed and summarised
  results/results_table.md the table for report section 5
  results/training_time.json

Run from the project root:  python -m evaluate
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents.dp import DPAgent  # noqa: E402
from agents.qlearning import QLearningAgent  # noqa: E402
from agents.reinforce import ReinforceAgent  # noqa: E402
from env import FuelNavigatorEnv  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results")
TRAIN_SEEDS = (0, 1, 2, 3, 4)
EVAL_SEEDS = list(range(1000, 1100))
METRICS = ("success_rate", "avg_reward", "fuel_out_rate", "hazard_rate", "timeout_rate")


def evaluate_random(env, seeds):
    """Uniform random policy, one episode per seed (same protocol as the agents)."""
    counts = dict.fromkeys(("goal", "no_fuel", "hazard", "timeout"), 0)
    total = 0.0
    for seed in seeds:
        env.rng = np.random.default_rng(seed)
        act_rng = np.random.default_rng(seed + 10_000)   # separate RNG for action choices
        s, done = env.reset(), False
        while not done:
            s, r, done, info = env.step(int(act_rng.integers(env.n_actions)))
            total += r
        counts[info["outcome"]] += 1
    n = len(seeds)
    return {"success_rate": counts["goal"] / n, "fuel_out_rate": counts["no_fuel"] / n,
            "hazard_rate": counts["hazard"] / n, "timeout_rate": counts["timeout"] / n,
            "avg_reward": total / n}


def summarise(per_seed):
    """Mean and std across seeds for each metric."""
    out = {}
    for m in METRICS:
        vals = [r[m] for r in per_seed]
        out[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    results, times = {}, {}

    # Dynamic Programming: deterministic, one run.
    env = FuelNavigatorEnv()
    dp = DPAgent(env).train()
    times["Value Iteration"] = [round(dp.train_time, 4)]
    results["Value Iteration"] = {"per_seed": [dp.evaluate(len(EVAL_SEEDS), seeds=EVAL_SEEDS)] * len(TRAIN_SEEDS)}

    # Q-learning and REINFORCE: one training run per training seed.
    for name, cls in (("Q-learning", QLearningAgent), ("REINFORCE", ReinforceAgent)):
        per_seed, t = [], []
        for seed in TRAIN_SEEDS:
            env = FuelNavigatorEnv(seed=seed)
            agent = cls(env, seed=seed).train()
            t.append(round(agent.train_time, 4))
            per_seed.append(agent.evaluate(len(EVAL_SEEDS), seeds=EVAL_SEEDS))
        results[name] = {"per_seed": per_seed}
        times[name] = t

    # Sensitivity check (not the spec run): Q-learning with a 4x episode budget.
    per_seed, t = [], []
    for seed in TRAIN_SEEDS:
        env = FuelNavigatorEnv(seed=seed)
        agent = QLearningAgent(env, seed=seed, n_episodes=20000, decay_episodes=16000).train()
        t.append(round(agent.train_time, 4))
        per_seed.append(agent.evaluate(len(EVAL_SEEDS), seeds=EVAL_SEEDS))
    results["Q-learning (20,000 episodes)"] = {"per_seed": per_seed}
    times["Q-learning (20,000 episodes)"] = t

    # Random baseline: no training.
    env = FuelNavigatorEnv()
    # No training, so the 5 "seeds" are 5 disjoint blocks of 20 evaluation episodes.
    blocks = [EVAL_SEEDS[i::len(TRAIN_SEEDS)] for i in range(len(TRAIN_SEEDS))]
    results["Random baseline"] = {"per_seed": [evaluate_random(env, b) for b in blocks]}

    for name in results:
        results[name]["summary"] = summarise(results[name]["per_seed"])
        results[name]["training_time_s"] = times.get(name, [None])

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"eval_seeds": "1000..1099", "episodes_per_seed": len(EVAL_SEEDS),
                   "train_seeds": list(TRAIN_SEEDS), "methods": results}, f, indent=2)
    with open(os.path.join(OUT, "training_time.json"), "w") as f:
        json.dump(times, f, indent=2)

    lines = ["| Method | Average reward | Success rate | Fuel-out rate | Training time (s) |",
             "|---|---:|---:|---:|---:|"]
    for name, r in results.items():
        s = r["summary"]
        t = times.get(name)
        ttxt = "N/A" if t is None else f"{np.mean(t):.2f}"
        lines.append(f"| {name} | {s['avg_reward']['mean']:.2f} ± {s['avg_reward']['std']:.2f} "
                     f"| {100 * s['success_rate']['mean']:.1f}% ± {100 * s['success_rate']['std']:.1f} "
                     f"| {100 * s['fuel_out_rate']['mean']:.1f}% | {ttxt} |")
    table = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "results_table.md"), "w") as f:
        f.write(table)
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
