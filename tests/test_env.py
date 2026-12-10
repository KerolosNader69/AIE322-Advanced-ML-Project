import os
import sys
from collections import deque

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import env as E  # noqa: E402
from env import FuelNavigatorEnv  # noqa: E402

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


class NoSlip:
    """Stub RNG that never slips, so step() is deterministic in tests."""
    def random(self):
        return 1.0

    def integers(self, n):
        return 0


@pytest.fixture
def env():
    e = FuelNavigatorEnv(seed=0)
    e.rng = NoSlip()
    return e


def test_layout_is_valid():
    cells = [E.START, E.GOAL, *E.WALLS, *E.HAZARDS, *E.COLLECTIBLES, *E.RECHARGE]
    assert len(cells) == len(set(cells))  # no overlaps
    assert (len(E.WALLS), len(E.HAZARDS), len(E.COLLECTIBLES), len(E.RECHARGE)) == (6, 4, 3, 2)
    # A hazard-free path from start to goal exists.
    seen, q = {E.START}, deque([E.START])
    while q:
        r, c = q.popleft()
        for dr, dc in E.ACTIONS.values():
            n = (r + dr, c + dc)
            if (0 <= n[0] < 8 and 0 <= n[1] < 8 and n not in E.WALLS
                    and n not in E.HAZARDS and n not in seen):
                seen.add(n)
                q.append(n)
    assert E.GOAL in seen


def test_probabilities_sum_to_one():
    e = FuelNavigatorEnv()
    for s in range(e.n_states):
        for a in range(e.n_actions):
            assert sum(p for p, *_ in e.P[s][a]) == pytest.approx(1.0, abs=1e-9)


def test_encode_decode_roundtrip():
    e = FuelNavigatorEnv()
    for s in range(e.n_states):
        assert e.encode(*e.decode(s)) == s


def test_wall_keeps_agent_in_place(env):
    env.set_state(1, 2, 10)           # wall at (1, 3) is to the right
    s, r, done, _ = env.step(RIGHT)
    assert env.decode(s)[:2] == (1, 2)
    assert (r, done) == (-1, False)
    assert env.decode(s)[2] == 9      # a bump still costs fuel


def test_grid_edge_keeps_agent_in_place(env):
    env.reset()
    s, *_ = env.step(UP)
    assert env.decode(s)[:2] == (0, 0)


def test_goal_ends_episode_with_100(env):
    env.set_state(7, 6, 10)
    s, r, done, info = env.step(RIGHT)
    assert (r, done, info["outcome"]) == (100, True, "goal")


def test_hazard_ends_episode_with_minus_50(env):
    env.set_state(1, 4, 10)           # hazard at (1, 5)
    s, r, done, info = env.step(RIGHT)
    assert (r, done, info["outcome"]) == (-50, True, "hazard")


def test_out_of_fuel_ends_episode_with_minus_50(env):
    env.set_state(0, 0, 1)
    s, r, done, info = env.step(RIGHT)
    assert (r, done, info["outcome"]) == (-50, True, "no_fuel")
    assert env.decode(s)[2] == 0


def test_recharge_restores_fuel(env):
    env.set_state(3, 3, 4)            # recharge at (3, 4)
    s, r, done, _ = env.step(RIGHT)
    assert env.decode(s)[2] == 15
    assert not done


def test_recharge_with_last_fuel_is_not_death(env):
    env.set_state(3, 3, 1)
    s, r, done, _ = env.step(RIGHT)
    assert env.decode(s)[2] == 15 and not done


def test_collectible_pays_once(env):
    env.set_state(2, 5, 10)           # collectible at (2, 6)
    _, r1, _, _ = env.step(RIGHT)
    assert r1 == -1 + 5
    env.step(LEFT)
    _, r2, _, _ = env.step(RIGHT)     # second visit: nothing
    assert r2 == -1


def test_truncation_flag(env):
    env.set_state(0, 0, 15, t=E.MAX_STEPS - 1)
    _, _, done, info = env.step(UP)
    assert done and info["truncated"] is True and info["outcome"] == "timeout"


def test_P_matches_simulator_support(env):
    """Every sampled step must be one of the outcomes listed in P."""
    e = FuelNavigatorEnv(seed=3)
    for _ in range(20):
        s = e.reset()
        done = False
        while not done:
            a = int(e.rng.integers(4))
            outcomes = {(ns, r, d) for _, ns, r, d in e.P[s][a]}
            s2, r, done, info = e.step(a)
            assert (s2, r, done and not info["truncated"]) in outcomes
            s = s2


def test_seeded_runs_reproducible():
    def run(seed):
        e = FuelNavigatorEnv(seed=seed)
        states = [e.reset()]
        for i in range(50):
            s, _, done, _ = e.step(i % 4)
            states.append(s)
            if done:
                break
        return states

    assert run(42) == run(42)
    assert run(42) != run(43)
