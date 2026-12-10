import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import env as E  # noqa: E402
from agents.dp import DPAgent  # noqa: E402


@pytest.fixture(scope="module")
def trained():
    env = E.FuelNavigatorEnv()
    return env, DPAgent(env).train()


def test_value_satisfies_bellman_optimality(trained):
    """V(s) = max_a sum P [R + gamma V(s')] to within theta, checked with plain loops over P."""
    env, agent = trained
    worst = 0.0
    for s in range(env.n_states):
        best = max(sum(p * (r + agent.gamma * (0.0 if d else agent.V[ns]))
                       for p, ns, r, d in env.P[s][a]) for a in range(env.n_actions))
        worst = max(worst, abs(best - agent.V[s]))
    assert worst < agent.theta


def goal_still_possible(env):
    """States from which some chain of positive-probability outcomes in P reaches the goal."""
    preds, ok, stack = {}, set(), []
    for s in range(env.n_states):
        for a in range(env.n_actions):
            for p, ns, r, d in env.P[s][a]:
                if d and r == E.R_GOAL:
                    if s not in ok:
                        ok.add(s)
                        stack.append(s)
                elif not d:
                    preds.setdefault(ns, set()).add(s)
    while stack:
        for s in preds.get(stack.pop(), ()):
            if s not in ok:
                ok.add(s)
                stack.append(s)
    return ok


def test_policy_never_bumps_a_wall(trained):
    """Where the goal can still be reached, the greedy action never walks into a wall or the edge.

    A pointless bump = the most likely outcome keeps the agent in its cell without refuelling.
    Not tested (and why a bump there can be correct):
      * doomed states (goal unreachable, e.g. fuel 5 in the start corner): staying put avoids
        hazard exposure, so the optimal action is a (very slightly) better bump;
      * recharge cells with fuel < 15: bumping a wall there refuels, so it is not a no-op
        (those states cannot occur in play: arriving on a station always sets fuel to 15).
    """
    env, agent = trained
    can_succeed = goal_still_possible(env)
    assert env.encode(0, 0, 15, 0) in can_succeed
    bumps = []
    for s in sorted(can_succeed):
        row, col, fuel, mask = env.decode(s)
        if (row, col) in E.WALLS or (row, col) in E.HAZARDS or (row, col) == E.GOAL or fuel == 0:
            continue  # absorbing: no decision is made
        _, ns, _, _ = max(env.P[s][agent.act(s)], key=lambda o: o[0])  # most likely outcome
        nrow, ncol, nfuel, _ = env.decode(ns)
        if (nrow, ncol) == (row, col) and nfuel <= fuel:
            bumps.append((row, col, fuel, mask, agent.act(s)))
    assert not bumps, f"{len(bumps)} pointless bumps, e.g. {bumps[:5]}"


def test_reproduces_reference_numbers(trained):
    env, agent = trained
    assert len(agent.deltas) == 41
    assert round(float(agent.V[env.encode(0, 0, 15, 0)]), 3) == 34.806
    m = agent.evaluate(1000, seeds=range(1000))
    assert round(m["success_rate"], 3) == 0.926
    assert round(m["avg_reward"], 2) == 79.62


def test_training_records_diagnostics(trained):
    _, agent = trained
    assert agent.train_time > 0
    assert agent.deltas[-1] < agent.theta and all(d >= agent.theta for d in agent.deltas[:-1])
    assert np.isfinite(agent.V).all()
