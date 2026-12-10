"""Value Iteration agent (NumPy only) for Fuel Navigator.

Implements the Value Iteration update of section 3 of the report:

    V_{k+1}(s) = max_a  sum_{s'} P(s'|s,a) [ R(s,a,s') + gamma * V_k(s') ]

using the transition model `env.P[s][a] = [(prob, next_state, reward, done), ...]` straight from
env.py (nothing about the rules is re-implemented here). A transition with done=True does not
bootstrap (V of a terminal outcome counts as 0), which is the standard terminal convention.
Sweeping stops when max_s |V_{k+1}(s) - V_k(s)| < theta.

Greedy policy: pi(s) = argmax_a of the same bracketed sum evaluated at the final V (ties go to
the lowest action index).

Run from the project root:  python -m agents.dp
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


class DPAgent:
    def __init__(self, env, gamma=GAMMA, theta=1e-6, max_sweeps=10000):
        self.env, self.gamma, self.theta, self.max_sweeps = env, gamma, theta, max_sweeps
        self.V = None            # state values, shape (n_states,)
        self.pi = None           # greedy action per state, shape (n_states,)
        self.deltas = []         # max |V_{k+1} - V_k| for each sweep
        self.train_time = None   # wall-clock seconds
        self._flatten_P()

    def _flatten_P(self):
        """Lay P out as flat arrays (one row per (s, a, outcome)) so a sweep is vectorised."""
        n_s, n_a = self.env.n_states, self.env.n_actions
        src, prob, nxt, rew, done = [], [], [], [], []
        for s in range(n_s):
            for a in range(n_a):
                outs = self.env.P[s][a]
                for p, ns, r, d in outs:
                    src.append(s * n_a + a)
                    prob.append(p)
                    nxt.append(ns)
                    rew.append(r)
                    done.append(d)
        self._src = np.array(src)
        self._prob = np.array(prob)
        self._nxt = np.array(nxt)
        self._rew = np.array(rew, dtype=float)
        self._cont = 1.0 - np.array(done, dtype=float)   # 0 where the outcome is terminal

    def _q(self, V):
        """Q(s,a) = sum_{s'} P(s'|s,a) [R + gamma V(s')]  for every (s, a)."""
        n_s, n_a = self.env.n_states, self.env.n_actions
        terms = self._prob * (self._rew + self.gamma * self._cont * V[self._nxt])
        return np.bincount(self._src, weights=terms, minlength=n_s * n_a).reshape(n_s, n_a)

    def train(self):
        """Value Iteration until max value change < theta. Fills V, pi, deltas, train_time."""
        t0 = time.perf_counter()
        V = np.zeros(self.env.n_states)
        self.deltas = []
        for _ in range(self.max_sweeps):
            V_new = self._q(V).max(axis=1)                 # the Bellman optimality update
            delta = float(np.abs(V_new - V).max())
            self.deltas.append(delta)
            V = V_new
            if delta < self.theta:
                break
        self.V = V
        self.pi = self._q(V).argmax(axis=1)               # greedy policy w.r.t. the final V
        self.train_time = time.perf_counter() - t0
        return self

    def act(self, state):
        """Greedy action (0..3) for an integer state."""
        return int(self.pi[state])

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
    env = FuelNavigatorEnv()
    agent = DPAgent(env).train()
    metrics = agent.evaluate(1000, seeds=range(1000))
    start = env.encode(0, 0, 15, 0)
    sweeps, v_start = len(agent.deltas), float(agent.V[start])

    with open(os.path.join(HERE, "convergence_dp.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sweep", "max_delta"])
        for i, d in enumerate(agent.deltas, start=1):
            w.writerow([i, d])
    summary = {"sweeps": sweeps, "V_start": round(v_start, 6),
               "training_time_s": round(agent.train_time, 4),
               "gamma": agent.gamma, "theta": agent.theta,
               "eval_episodes": 1000, "eval_seeds": "0..999", **metrics}
    with open(os.path.join(HERE, "dp_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"sweeps={sweeps}  V(start)={v_start:.3f}  time={agent.train_time:.3f}s")
    print({k: round(v, 4) for k, v in metrics.items()})
    checks = [("sweeps == 41", sweeps == 41),
              ("V(start) == 34.806", round(v_start, 3) == 34.806),
              ("success rate == 92.6%", round(metrics["success_rate"], 3) == 0.926),
              ("average reward == 79.62", round(metrics["avg_reward"], 2) == 79.62)]
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
