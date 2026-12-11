"""Tabular Q-learning agent for Fuel Navigator.

Update (off-policy, one sampled transition per step):

    Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

Terminal outcomes (goal, hazard, out of fuel) do not bootstrap. A step-limit truncation is not a
real terminal state, so it does bootstrap.

Exploration: epsilon-greedy with epsilon decayed geometrically from 1.0 to 0.05 over the first
`decay_episodes` episodes, then held at 0.05.

Hyperparameters (from the project spec): epsilon 1.0 -> 0.05, alpha = 0.1, gamma = 0.95,
5,000 training episodes per seed. Reward per episode is logged.

Evaluation uses the greedy policy on evaluation seeds (1000 and up), never the training seeds.

Run from the project root:  python -m agents.qlearning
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

EPS_START, EPS_END = 1.0, 0.05
ALPHA = 0.1
N_EPISODES = 5000
DECAY_EPISODES = 4000   # epsilon reaches EPS_END at this episode, then stays there
TRAIN_SEEDS = (0, 1, 2, 3, 4)
EVAL_SEEDS = range(1000, 1100)   # 100 held-out episodes per seed (design protocol)


class QLearningAgent:
    def __init__(self, env, gamma=GAMMA, alpha=ALPHA, eps_start=EPS_START, eps_end=EPS_END,
                 n_episodes=N_EPISODES, decay_episodes=DECAY_EPISODES, q_init=0.0, seed=0):
        self.env, self.gamma, self.alpha = env, gamma, alpha
        self.eps_start, self.eps_end = eps_start, eps_end
        self.n_episodes, self.decay_episodes = n_episodes, decay_episodes
        self.rng = np.random.default_rng(seed)
        self.Q = np.full((env.n_states, env.n_actions), float(q_init))
        self.episode_rewards = []   # total reward per training episode
        self.train_time = None      # wall-clock seconds

    def epsilon(self, episode):
        """Geometric decay from eps_start to eps_end over decay_episodes, then constant."""
        if episode >= self.decay_episodes:
            return self.eps_end
        ratio = self.eps_end / self.eps_start
        return self.eps_start * ratio ** (episode / self.decay_episodes)

    @property
    def pi(self):
        """Greedy action per state (ties to the lowest index), for DPAgent-style use."""
        return self.Q.argmax(axis=1)

    def act(self, state):
        """Greedy action (0..3) for an integer state."""
        return int(np.argmax(self.Q[state]))

    def _explore(self, state, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(self.env.n_actions))
        return self.act(state)

    def train(self):
        """Run n_episodes of epsilon-greedy Q-learning on the env's current RNG seed."""
        t0 = time.perf_counter()
        self.episode_rewards = []
        for ep in range(self.n_episodes):
            eps = self.epsilon(ep)
            s, done, total = self.env.reset(), False, 0.0
            while not done:
                a = self._explore(s, eps)
                s2, r, done, info = self.env.step(a)
                total += r
                if info["outcome"] in ("goal", "hazard", "no_fuel"):
                    target = r                       # real terminal: no bootstrap
                else:
                    target = r + self.gamma * self.Q[s2].max()
                self.Q[s, a] += self.alpha * (target - self.Q[s, a])
                s = s2
            self.episode_rewards.append(total)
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
    runs, summaries = [], []
    for seed in TRAIN_SEEDS:
        env = FuelNavigatorEnv(seed=seed)
        agent = QLearningAgent(env, seed=seed).train()
        metrics = agent.evaluate(len(EVAL_SEEDS), seeds=EVAL_SEEDS)

        log_path = os.path.join(HERE, "logs", f"qlearning_seed{seed}.csv")
        with open(log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "epsilon", "reward"])
            for ep, rew in enumerate(agent.episode_rewards):
                w.writerow([ep + 1, round(agent.epsilon(ep), 6), rew])

        runs.append({"seed": seed, "train_time_s": round(agent.train_time, 4),
                     "final_train_reward_last100": round(float(np.mean(agent.episode_rewards[-100:])), 3),
                     **{k: round(v, 4) for k, v in metrics.items()}})
        print(f"seed={seed} time={agent.train_time:.2f}s  "
              f"success={metrics['success_rate']:.3f}  avg_reward={metrics['avg_reward']:.2f}")

    rates = [r["success_rate"] for r in runs]
    rewards = [r["avg_reward"] for r in runs]
    summary = {"algorithm": "qlearning", "alpha": ALPHA, "gamma": GAMMA,
               "eps_start": EPS_START, "eps_end": EPS_END, "n_episodes": N_EPISODES,
               "decay_episodes": DECAY_EPISODES, "train_seeds": list(TRAIN_SEEDS),
               "eval_seeds": "1000..1099", "eval_episodes_per_seed": len(EVAL_SEEDS),
               "runs": runs,
               "success_rate_mean": round(float(np.mean(rates)), 4),
               "success_rate_std": round(float(np.std(rates)), 4),
               "avg_reward_mean": round(float(np.mean(rewards)), 3),
               "train_time_mean_s": round(float(np.mean([r["train_time_s"] for r in runs])), 4),
               "dp_benchmark_success_rate": 0.926}
    with open(os.path.join(HERE, "qlearning_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"mean success={summary['success_rate_mean']:.3f} "
          f"(DP benchmark 0.926), mean avg reward={summary['avg_reward_mean']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
