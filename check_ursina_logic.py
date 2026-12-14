"""Headless check of the logic behind ursina_app.py (no window, no Ursina import).

Runs one greedy episode exactly the way the game does (a fresh FuelNavigatorEnv(seed=seed), then
env.step(agent.act(state)) until done) and prints the numbers the HUD and banner would show.
Every number comes straight from env.step(); nothing is recomputed here.

Run from the project root:  python check_ursina_logic.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env as E  # noqa: E402
from agents.dp import DPAgent  # noqa: E402


def live_episode(act, seed):
    env = E.FuelNavigatorEnv(seed=seed)
    s, done, steps, total = env.reset(), False, 0, 0.0
    info = {"outcome": None}
    while not done:
        s, r, done, info = env.step(act(s))
        steps += 1
        total += r
    row, col, fuel, mask = env.decode(s)
    return {"outcome": info["outcome"], "steps": steps, "reward": total, "fuel": fuel,
            "coins": bin(mask).count("1"), "end_cell": (row, col)}


def main():
    agent = DPAgent(E.FuelNavigatorEnv(seed=0)).train()
    res = live_episode(agent.act, 1000)
    print(f"DP seed=1000: outcome={res['outcome']} steps={res['steps']} reward={res['reward']:g} "
          f"fuel={res['fuel']} coins={res['coins']}/{len(E.COLLECTIBLES)} end_cell={res['end_cell']}")
    checks = [("outcome == goal", res["outcome"] == "goal"),
              ("steps == 14", res["steps"] == 14),
              ("reward == 92", res["reward"] == 92)]
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
