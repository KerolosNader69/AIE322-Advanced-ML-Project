"""Design check: do the recharge stations change the optimal policy?

Uses the existing FuelNavigatorEnv (its P, encode/decode, step). env.py is NOT edited.
The "no recharge" variant temporarily replaces the module-level RECHARGE constant in
memory (a context manager restores it), then builds a fresh env so P is rebuilt from it.
"""
import os
import sys
from collections import deque
from contextlib import contextmanager

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import env as E  # noqa: E402
from env import FuelNavigatorEnv, GAMMA  # noqa: E402

THETA = 1e-6
N_EPISODES = 1000
ARROWS = {0: "^", 1: "v", 2: "<", 3: ">"}


@contextmanager
def layout(recharge):
    """Temporarily override the recharge-station layout constant."""
    saved = E.RECHARGE
    E.RECHARGE = frozenset(recharge)
    try:
        yield
    finally:
        E.RECHARGE = saved


# ---------------------------------------------------------------- (a) value iteration
def value_iteration(env):
    """Value Iteration on env.P. Returns (V, greedy_policy, sweeps)."""
    src, prob, nxt, rew, dn = [], [], [], [], []
    for s in range(env.n_states):
        for a in range(env.n_actions):
            for p, ns, r, d in env.P[s][a]:
                src.append(s * env.n_actions + a)
                prob.append(p)
                nxt.append(ns)
                rew.append(r)
                dn.append(float(d))
    src, prob, nxt, rew, dn = map(np.array, (src, prob, nxt, rew, dn))
    nsa = env.n_states * env.n_actions

    def q_values(V):
        contrib = prob * (rew + GAMMA * V[nxt] * (1.0 - dn))   # no bootstrap past a terminal
        return np.bincount(src, weights=contrib, minlength=nsa).reshape(env.n_states, env.n_actions)

    V = np.zeros(env.n_states)
    sweeps = 0
    while True:
        sweeps += 1
        V_new = q_values(V).max(axis=1)
        delta = np.abs(V_new - V).max()
        V = V_new
        if delta < THETA:
            break
    return V, q_values(V).argmax(axis=1), sweeps


# ---------------------------------------------------------------- (b) reachable states
def reachable_under_policy(env, policy, start):
    seen, q = {start}, deque([start])
    while q:
        s = q.popleft()
        for p, ns, r, d in env.P[s][int(policy[s])]:
            if p > 0 and not d and ns not in seen:
                seen.add(ns)
                q.append(ns)
    return seen


# ---------------------------------------------------------------- (c) simulation
def simulate(env, policy):
    counts = {"goal": 0, "no_fuel": 0, "hazard": 0, "timeout": 0}
    total, recharge_steps, eps_with_recharge = 0.0, 0, 0
    for ep in range(N_EPISODES):
        env.rng = np.random.default_rng(ep)          # fixed seed per episode
        s, done, used = env.reset(), False, 0
        while not done:
            s, r, done, info = env.step(int(policy[s]))
            total += r
            row, col, _, _ = env.decode(s)
            if (row, col) in E.RECHARGE:
                used += 1
        counts[info["outcome"]] += 1
        recharge_steps += used
        eps_with_recharge += used > 0
    n = N_EPISODES
    return {"success": counts["goal"] / n, "fuel_out": counts["no_fuel"] / n,
            "hazard": counts["hazard"] / n, "timeout": counts["timeout"] / n,
            "avg_reward": total / n, "recharge_steps": recharge_steps,
            "eps_with_recharge": eps_with_recharge}


def evaluate(recharge, verbose=False):
    """Full pipeline for one recharge layout. Returns (results dict, env, policy, V)."""
    with layout(recharge):
        env = FuelNavigatorEnv()
        V, policy, sweeps = value_iteration(env)
        res = simulate(env, policy)
        res["sweeps"] = sweeps
        res["start_value"] = V[env.encode(*E.START, E.MAX_FUEL, 0)]
        start = env.encode(*E.START, E.MAX_FUEL, 0)
        reach = reachable_under_policy(env, policy, start)
        res["n_reachable"] = len(reach)
        if verbose:
            res["detail"] = recharge_detail(env, policy, reach)
        return res, env, policy, V


# ---------------------------------------------------------------- (d) recharge usage
def goal_distances():
    """Steps to the goal ignoring slips, avoiding walls and hazards (BFS from the goal)."""
    dist = {E.GOAL: 0}
    q = deque([E.GOAL])
    while q:
        r, c = q.popleft()
        for dr, dc in E.ACTIONS.values():
            n = (r + dr, c + dc)
            if (0 <= n[0] < E.GRID_SIZE and 0 <= n[1] < E.GRID_SIZE and n not in E.WALLS
                    and n not in E.HAZARDS and n not in dist):
                dist[n] = dist[(r, c)] + 1
                q.append(n)
    return dist


def recharge_detail(env, policy, reach):
    dist = goal_distances()
    onto, needed = [], []
    for s in sorted(reach):
        row, col, fuel, mask = env.decode(s)
        a = int(policy[s])
        # Does the chosen action have an outcome that lands on a recharge station?
        if any(p > 0 and not d and env.decode(ns)[:2] in E.RECHARGE for p, ns, r, d in env.P[s][a]):
            onto.append((row, col, fuel, mask, a))
        # Is the agent already too low on fuel to reach the goal without recharging?
        if fuel < dist.get((row, col), 10**9):
            needed.append((row, col, fuel, mask, a))
    return {"onto": onto, "needed": needed}


# ---------------------------------------------------------------- (4) ASCII map
def ascii_map(env, policy):
    lines = ["     " + " ".join(f"{c:>2}" for c in range(E.GRID_SIZE))]
    for r in range(E.GRID_SIZE):
        cells = []
        for c in range(E.GRID_SIZE):
            pos = (r, c)
            arrow = ARROWS[int(policy[env.encode(r, c, E.MAX_FUEL, 0)])]
            if pos in E.WALLS:
                cells.append("##")
            elif pos in E.HAZARDS:
                cells.append("XX")
            elif pos == E.GOAL:
                cells.append("GG")
            elif pos == E.START:
                cells.append("S" + arrow)
            elif pos in E.COLLECTIBLES:
                cells.append("C" + arrow)
            elif pos in E.RECHARGE:
                cells.append("R" + arrow)
            else:
                cells.append(" " + arrow)
        lines.append(f"  {r}  " + " ".join(cells))
    lines.append("  ## wall   XX hazard   GG goal   S start   C collectible   R recharge   arrows = greedy action")
    lines.append(f"  (fuel = {E.MAX_FUEL} slice, no collectibles picked up yet)")
    return "\n".join(lines)


def fmt(res, label):
    print(f"[{label}]")
    print(f"  value-iteration sweeps : {res['sweeps']}")
    print(f"  V(start, fuel 15)      : {res['start_value']:.3f}")
    print(f"  states reachable       : {res['n_reachable']}")
    print(f"  success rate           : {res['success']:.1%}")
    print(f"  fuel-out rate          : {res['fuel_out']:.1%}")
    print(f"  hazard rate            : {res['hazard']:.1%}")
    print(f"  timeout rate           : {res['timeout']:.1%}")
    print(f"  average reward         : {res['avg_reward']:.2f}")


def main():
    base_recharge = set(E.RECHARGE)

    print("=" * 70)
    print(f"DESIGN CHECK  (gamma={GAMMA}, theta={THETA}, {N_EPISODES} episodes, seeds 0..{N_EPISODES-1})")
    print("=" * 70)

    with_r, env_r, pol_r, _ = evaluate(base_recharge, verbose=True)
    fmt(with_r, f"WITH recharge {sorted(base_recharge)}")

    det = with_r["detail"]
    print(f"\n  Greedy-path states whose action can land on a recharge station: {len(det['onto'])}")
    for row, col, fuel, mask, a in det["onto"][:15]:
        print(f"    (r={row}, c={col}, fuel={fuel}, mask={mask:03b}) -> {ARROWS[a]}")
    if len(det["onto"]) > 15:
        print(f"    ... {len(det['onto']) - 15} more")
    print(f"  Greedy-path states where fuel < steps-to-goal (recharge needed): {len(det['needed'])}")
    for row, col, fuel, mask, a in det["needed"][:15]:
        print(f"    (r={row}, c={col}, fuel={fuel}, mask={mask:03b}) -> {ARROWS[a]}")
    if len(det["needed"]) > 15:
        print(f"    ... {len(det['needed']) - 15} more")
    print(f"  Recharge-station steps in {N_EPISODES} simulated episodes: {with_r['recharge_steps']} "
          f"(episodes touching one: {with_r['eps_with_recharge']})")

    print()
    without_r, env_n, pol_n, _ = evaluate(set())
    fmt(without_r, "WITHOUT recharge")

    print("\nSIDE BY SIDE")
    print(f"  {'':22}{'with':>10}{'without':>10}")
    for key, name in [("success", "success rate"), ("fuel_out", "fuel-out rate"),
                      ("hazard", "hazard rate"), ("timeout", "timeout rate")]:
        print(f"  {name:22}{with_r[key]:>10.1%}{without_r[key]:>10.1%}")
    print(f"  {'average reward':22}{with_r['avg_reward']:>10.2f}{without_r['avg_reward']:>10.2f}")

    print("\nGREEDY POLICY MAP (with recharge)")
    print(ascii_map(env_r, pol_r))

    diff = with_r["success"] - without_r["success"]
    uses = with_r["recharge_steps"] > 0
    print("\n" + "=" * 70)
    if diff < 0.05 or not uses:
        print("RECHARGE HAS NO EFFECT")
        print(f"  success with {with_r['success']:.1%} vs without {without_r['success']:.1%} "
              f"(diff {diff:+.1%}); recharge steps used: {with_r['recharge_steps']}")
        suggest_positions()
    else:
        print(f"RECHARGE MATTERS: success rate {diff:+.1%} higher "
              f"({with_r['success']:.1%} vs {without_r['success']:.1%})")
    print("=" * 70)


def suggest_positions():
    """Try each free cell as the only recharge station; keep the 3 with the best success rate
    among layouts where the greedy policy actually steps on it."""
    taken = {E.START, E.GOAL, *E.WALLS, *E.HAZARDS, *E.COLLECTIBLES}
    cands = [(r, c) for r in range(E.GRID_SIZE) for c in range(E.GRID_SIZE) if (r, c) not in taken]
    global N_EPISODES
    saved, N_EPISODES = N_EPISODES, 200      # cheaper sweep over ~50 candidate layouts
    scored = []
    for cell in cands:
        res, *_ = evaluate({cell})
        scored.append((res["success"], res["recharge_steps"], cell))
    N_EPISODES = saved
    used = [x for x in scored if x[1] > 0]
    used.sort(key=lambda x: (-x[0], -x[1]))
    print("  Single-station layouts tried: " + str(len(scored)) + " (200 episodes each)")
    print("  Top 3 recharge positions that would make it matter:")
    for succ, steps, cell in used[:3]:
        print(f"    {cell}: success {succ:.1%}, recharge steps {steps}")
    if len(used) < 3:
        print(f"    (only {len(used)} candidate position(s) made the policy use a recharge station)")


if __name__ == "__main__":
    main()
