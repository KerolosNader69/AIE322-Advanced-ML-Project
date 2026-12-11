"""REINFORCE (Monte Carlo policy gradient) agent for Fuel Navigator.

Policy: softmax over a table of logits theta[s, a] for all 8,192 states.

    pi(a|s) = exp(theta[s,a]) / sum_b exp(theta[s,b])

After each full episode, with discounted returns G_t (gamma = 0.95) and a moving-average baseline b:

    theta[s_t, :] += lr * (G_t - b) * (onehot(a_t) - pi(.|s_t))

The baseline is updated after each episode: b <- beta * b + (1 - beta) * G_0 (beta = 0.9).
The gradient step uses the gradient of log pi, so this is the standard REINFORCE-with-baseline.

Hyperparameters: softmax over 8,192 states, lr = 0.02 (tuned from the spec default 0.01), moving-average
baseline (beta = 0.9), 5,000 training episodes per seed. Reward per episode is logged.

Evaluation uses the greedy (argmax) policy on evaluation seeds (1000 and up), never the training seeds.

Run from the project root:  python -m agents.reinforce
"""
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from env import GAMMA, FuelNavigatorEnv  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTCOMES = ("goal", "no_fuel", "hazard", "timeout")

LR = 0.02          # tuned on validation seeds 500-599 (spec default was 0.01; see scripts/tune_rl.py)
BASELINE_BETA = 0.9
N_EPISODES = 5000
TRAIN_SEEDS = (0, 1, 2, 3, 4)
EVAL_SEEDS = range(1000, 1100)   # 100 held-out episodes per seed (design protocol)


class ReinforceAgent:
    def __init__(self, env, gamma=GAMMA, lr=LR, baseline_beta=BASELINE_BETA,
                 n_episodes=N_EPISODES, seed=0):
        self.env, self.gamma, self.lr, self.beta = env, gamma, lr, baseline_beta
        self.n_episodes = n_episodes
        self.rng = np.random.default_rng(seed)
        self.theta = np.zeros((env.n_states, env.n_actions))   # softmax logits
        self.baseline = 0.0
        self.episode_rewards = []   # total reward per training episode
        self.train_time = None      # wall-clock seconds

    def probs(self, state):
        """Softmax action distribution for one state (numerically stable)."""
        z = self.theta[state] - self.theta[state].max()
        e = np.exp(z)
        return e / e.sum()

    @property
    def pi(self):
        """Greedy action per state (ties to the lowest index), for DPAgent-style use."""
        return self.theta.argmax(axis=1)

    def act(self, state):
        """Greedy action (0..3) for an integer state."""
        return int(np.argmax(self.theta[state]))

    def _sample(self, state):
        return int(self.rng.choice(self.env.n_actions, p=self.probs(state)))

    def train(self):
        """Run n_episodes of REINFORCE with a moving-average baseline on the env's RNG."""
        t0 = time.perf_counter()
        self.episode_rewards = []
        for _ in range(self.n_episodes):
            states, actions, rewards = [], [], []
            s, done = self.env.reset(), False
            while not done:
                a = self._sample(s)
                s2, r, done, _ = self.env.step(a)
                states.append(s)
                actions.append(a)
                rewards.append(r)
                s = s2

            # Discounted return from each step to the end of the episode.
            G, returns = 0.0, np.zeros(len(rewards))
            for t in range(len(rewards) - 1, -1, -1):
                G = rewards[t] + self.gamma * G
                returns[t] = G

            # Gradient ascent on the baseline-subtracted return.
            for t, (st, a) in enumerate(zip(states, actions)):
                p = self.probs(st)
                grad = -p
                grad[a] += 1.0                               # onehot(a) - pi
                self.theta[st] += self.lr * (returns[t] - self.baseline) * grad

            self.baseline = self.beta * self.baseline + (1 - self.beta) * returns[0]
            self.episode_rewards.append(sum(rewards))
        self.train_time = time.perf_counter() - t0
        return self

    def evaluate(self, n_episodes=1000, seeds=None):
        """Run the greedy policy through env.step(); episode i uses RNG seed seeds[i]."""
        seeds = list(range(n_episodes)) if seeds is None else list(seeds)
        assert len(seeds) == n_episodes, "need one seed per episode"
        counts = dict.fromkeys(OUTCOMES, 0)
        total = 0.0
        for seed in seeds:
            self.env.rng = np.random.default_rng(seed)
            s, done = self.env.reset(), False
            while not done:
                s, r, done, info = self.env.step(self.act(s))
                total += r
            counts[info["outcome"]] += 1
        n = n_episodes
        return {"success_rate": counts["goal"] / n, "fuel_out_rate": counts["no_fuel"] / n,
                "hazard_rate": counts["hazard"] / n, "timeout_rate": counts["timeout"] / n,
                "avg_reward": total / n}


def main():
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    runs = []
    for seed in TRAIN_SEEDS:
        env = FuelNavigatorEnv(seed=seed)
        agent = ReinforceAgent(env, seed=seed).train()
        metrics = agent.evaluate(len(EVAL_SEEDS), seeds=EVAL_SEEDS)

        log_path = os.path.join(HERE, "logs", f"reinforce_seed{seed}.csv")
        with open(log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "reward"])
            for ep, rew in enumerate(agent.episode_rewards):
                w.writerow([ep + 1, rew])

        runs.append({"seed": seed, "train_time_s": round(agent.train_time, 4),
                     "final_train_reward_last100": round(float(np.mean(agent.episode_rewards[-100:])), 3),
                     **{k: round(v, 4) for k, v in metrics.items()}})
        print(f"seed={seed} time={agent.train_time:.2f}s  "
              f"success={metrics['success_rate']:.3f}  avg_reward={metrics['avg_reward']:.2f}")

    rates = [r["success_rate"] for r in runs]
    rewards = [r["avg_reward"] for r in runs]
    summary = {"algorithm": "reinforce", "lr": LR, "gamma": GAMMA,
               "baseline_beta": BASELINE_BETA, "n_episodes": N_EPISODES,
               "train_seeds": list(TRAIN_SEEDS), "eval_seeds": "1000..1099",
               "eval_episodes_per_seed": len(EVAL_SEEDS),
               "runs": runs,
               "success_rate_mean": round(float(np.mean(rates)), 4),
               "success_rate_std": round(float(np.std(rates)), 4),
               "avg_reward_mean": round(float(np.mean(rewards)), 3),
               "train_time_mean_s": round(float(np.mean([r["train_time_s"] for r in runs])), 4),
               "dp_benchmark_success_rate": 0.926}
    with open(os.path.join(HERE, "reinforce_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"mean success={summary['success_rate_mean']:.3f} "
          f"(DP benchmark 0.926), mean avg reward={summary['avg_reward_mean']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
