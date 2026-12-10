"""Quick sanity check any teammate can run:  python scripts/teammate_smoke_test.py

Plays 3 seeded episodes with a random policy and checks
  1. every state the env returns decodes to a valid (row, col, fuel, mask),
  2. P contains every transition the simulator produced.
Exit code 0 if both pass, 1 otherwise.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import env as E  # noqa: E402
from env import FuelNavigatorEnv  # noqa: E402

SEED = 123
N_EPISODES = 3


def main():
    env = FuelNavigatorEnv(seed=SEED)
    policy_rng = np.random.default_rng(SEED)   # separate RNG for the random policy
    states, transitions = [], []               # everything the simulator produced

    for _ in range(N_EPISODES):
        s, done = env.reset(), False
        states.append(s)
        while not done:
            a = int(policy_rng.integers(env.n_actions))
            s2, r, done, info = env.step(a)
            states.append(s2)
            # 'done' from a step-limit truncation is not in P (P only models real terminations).
            transitions.append((s, a, s2, r, done and not info["truncated"]))
            s = s2

    # Check 1: valid state indices
    bad = []
    for s in states:
        valid = isinstance(s, (int, np.integer)) and 0 <= s < env.n_states
        if valid:
            row, col, fuel, mask = env.decode(s)
            valid = (0 <= row < E.GRID_SIZE and 0 <= col < E.GRID_SIZE and 0 <= fuel <= E.MAX_FUEL
                     and 0 <= mask < (1 << len(E.COLLECTIBLES))
                     and (row, col) not in E.WALLS and env.encode(row, col, fuel, mask) == s)
        if not valid:
            bad.append(s)
    ok1 = not bad

    # Check 2: P covers every simulated transition
    missing = [t for t in transitions
               if not any(ns == t[2] and r == t[3] and d == t[4] for _, ns, r, d in env.P[t[0]][t[1]])]
    ok2 = not missing

    n_steps = len(transitions)
    print(f"{'PASS' if ok1 else 'FAIL'}  states decode to valid (row, col, fuel, mask)"
          f"  [{len(states)} states checked" + (f", bad: {bad[:5]}" if bad else "") + "]")
    print(f"{'PASS' if ok2 else 'FAIL'}  P covers every simulated transition"
          f"  [{n_steps} transitions checked" + (f", missing: {missing[:3]}" if missing else "") + "]")
    all_ok = ok1 and ok2
    print(f"{'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'} "
          f"({N_EPISODES} episodes, seed {SEED}, {n_steps} steps)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
