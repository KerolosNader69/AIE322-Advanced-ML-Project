"""Pygame visualization of the Fuel Navigator: the grid, a fuel gauge, and the agent's path.

Shows one greedy episode of the chosen policy (default: Value Iteration, which needs no training
run). Walls are dark, hazards red, the goal green, recharge stations blue, and uncollected
collectibles yellow. The fuel gauge is on the right; the path fades as the episode runs.

Controls: SPACE restarts the episode with a new seed; N switches the policy (DP -> Q-learning
-> REINFORCE); ESC or closing the window quits.

Run from the project root:  python viz.py [--policy dp|qlearning|reinforce] [--seed N]
Headless check:             SDL_VIDEODRIVER=dummy python viz.py --snapshot out.png
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

import env as E  # noqa: E402
from agents.dp import DPAgent  # noqa: E402
from agents.qlearning import QLearningAgent  # noqa: E402
from agents.reinforce import ReinforceAgent  # noqa: E402

CELL = 72
MARGIN = 24
GAUGE_W = 46
FPS = 4
BG = (24, 26, 33)
COL = {
    "empty": (58, 62, 74), "wall": (18, 18, 22), "hazard": (200, 52, 52),
    "goal": (60, 180, 90), "recharge": (60, 130, 220), "collect": (235, 200, 60),
    "agent": (255, 255, 255), "path": (150, 160, 190), "text": (230, 230, 235),
}
POLICIES = ("dp", "qlearning", "reinforce")


def build_policy(name):
    """Train (or solve) the chosen policy and return an act(state) function."""
    env = E.FuelNavigatorEnv(seed=0)
    if name == "dp":
        agent = DPAgent(env).train()
    elif name == "qlearning":
        agent = QLearningAgent(env, seed=0).train()
    else:
        agent = ReinforceAgent(env, seed=0).train()
    return agent.act, name


def run_episode(act, seed):
    """One greedy episode; returns the path of (row, col, fuel) and the final outcome."""
    env = E.FuelNavigatorEnv(seed=seed)
    s, done = env.reset(), False
    path = [env.decode(s)[:3]]
    outcome, total = None, 0.0
    while not done:
        s, r, done, info = env.step(act(s))
        path.append(env.decode(s)[:3])
        outcome, total = info["outcome"], total + r
    return path, outcome, total


def draw(screen, fonts, path, outcome, total, policy_name, seed):
    screen.fill(BG)
    board = E.GRID_SIZE * CELL
    for r in range(E.GRID_SIZE):
        for c in range(E.GRID_SIZE):
            pos = (r, c)
            if pos in E.WALLS:
                kind = "wall"
            elif pos in E.HAZARDS:
                kind = "hazard"
            elif pos == E.GOAL:
                kind = "goal"
            elif pos in E.RECHARGE:
                kind = "recharge"
            elif pos in E.COLLECTIBLES:
                kind = "collect"
            else:
                kind = "empty"
            rect = pygame.Rect(MARGIN + c * CELL + 2, MARGIN + r * CELL + 2, CELL - 4, CELL - 4)
            pygame.draw.rect(screen, COL[kind], rect, border_radius=8)

    # Path: older cells fade out, drawn as dots at the cell centres.
    n = len(path)
    for i, (r, c, _) in enumerate(path):
        alpha = 60 + int(195 * i / max(1, n - 1))
        cx, cy = MARGIN + c * CELL + CELL // 2, MARGIN + r * CELL + CELL // 2
        layer = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
        pygame.draw.circle(layer, (*COL["path"], alpha), (CELL // 2, CELL // 2), 6)
        screen.blit(layer, (cx - CELL // 2, cy - CELL // 2))

    # Agent at its last position.
    r, c, fuel = path[-1]
    cx, cy = MARGIN + c * CELL + CELL // 2, MARGIN + r * CELL + CELL // 2
    pygame.draw.circle(screen, COL["agent"], (cx, cy), CELL // 3)
    pygame.draw.circle(screen, BG, (cx, cy), CELL // 3, 3)

    # Fuel gauge on the right.
    gx = MARGIN * 2 + board
    gy_top, gy_bot = MARGIN, MARGIN + board
    pygame.draw.rect(screen, (40, 43, 54), (gx, gy_top, GAUGE_W, board), border_radius=6)
    frac = fuel / E.MAX_FUEL
    fill_h = int((board - 4) * frac)
    color = COL["goal"] if frac > 0.5 else (235, 170, 60) if frac > 0.2 else COL["hazard"]
    pygame.draw.rect(screen, color, (gx + 4, gy_bot - 2 - fill_h, GAUGE_W - 8, fill_h), border_radius=4)
    screen.blit(fonts["small"].render(f"fuel {fuel}", True, COL["text"]), (gx - 4, gy_bot + 6))

    # Status line.
    status = f"{policy_name}  seed {seed}  steps {n - 1}  reward {total:.0f}  outcome {outcome}"
    screen.blit(fonts["main"].render(status, True, COL["text"]), (MARGIN, gy_bot + 30))
    help_txt = "SPACE new seed    N next policy    ESC quit"
    screen.blit(fonts["small"].render(help_txt, True, (150, 155, 170)), (MARGIN, gy_bot + 60))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=POLICIES, default="dp")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--snapshot", help="save one frame to this PNG and exit (headless check)")
    args = parser.parse_args()

    pygame.init()
    board = E.GRID_SIZE * CELL
    width = MARGIN * 2 + board + GAUGE_W + MARGIN
    height = MARGIN * 2 + board + 90
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Fuel Navigator")
    fonts = {"main": pygame.font.SysFont(None, 26), "small": pygame.font.SysFont(None, 20)}

    policy_idx = POLICIES.index(args.policy)
    act, name = build_policy(POLICIES[policy_idx])
    seed = args.seed
    path, outcome, total = run_episode(act, seed)

    if args.snapshot:
        draw(screen, fonts, path, outcome, total, name, seed)
        pygame.image.save(screen, args.snapshot)
        print("saved", args.snapshot, "outcome", outcome, "reward", round(total, 2))
        pygame.quit()
        return 0

    clock = pygame.time.Clock()
    shown = 1
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    seed += 1
                    path, outcome, total = run_episode(act, seed)
                    shown = 1
                elif event.key == pygame.K_n:
                    policy_idx = (policy_idx + 1) % len(POLICIES)
                    act, name = build_policy(POLICIES[policy_idx])
                    path, outcome, total = run_episode(act, seed)
                    shown = 1
        if shown < len(path):
            shown += 1
        draw(screen, fonts, path[:shown], outcome if shown == len(path) else None,
             total, name, seed)
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
