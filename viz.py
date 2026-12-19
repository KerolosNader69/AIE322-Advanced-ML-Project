"""Pygame visualization of the Fuel Navigator: a main menu, a 2D board, and the agent's path.

The main menu lets you choose the policy, the seed, the path trail, the cosmetic chaser and the
speed before a game starts. In the game, the board is drawn with simple 2D sprites: walls are
stone blocks, hazards warning signs, collectibles coins, recharge stations bolts, the goal a flag,
and the agent a small robot. The path fades as the episode runs.

The chaser is display only. It follows the agent's path CHASE_LAG steps behind, and it does not
touch the environment, the rewards, or any result.

Menu:  UP/DOWN move, LEFT/RIGHT change a value, ENTER select, ESC quit.
Game:  SPACE new seed, N next policy, ESC back to the menu.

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
CHASE_LAG = 3  # cosmetic chaser stays this many path steps behind the agent
BG = (24, 26, 33)
PANEL = (34, 37, 48)
COL = {
    "empty": (58, 62, 74), "wall": (34, 36, 46), "hazard": (200, 52, 52),
    "goal": (60, 180, 90), "recharge": (60, 130, 220), "collect": (235, 200, 60),
    "path": (150, 160, 190), "text": (230, 230, 235), "accent": (52, 82, 128),
    "chaser": (235, 130, 40),
}
POLICY_CHOICES = [("dp", "Value Iteration (DP)"), ("qlearning", "Q-learning"), ("reinforce", "REINFORCE")]
POLICY_KEYS = [k for k, _ in POLICY_CHOICES]
POLICY_LABEL = dict(POLICY_CHOICES)
POLICIES = tuple(POLICY_KEYS)
SPEEDS = [("Slow", 2), ("Normal", 4), ("Fast", 8)]
MENU_ITEMS = ["start", "policy", "seed", "trail", "chaser", "speed", "quit"]
OUTCOME_TEXT = {"goal": "GOAL REACHED", "hazard": "HAZARD", "no_fuel": "OUT OF FUEL", "timeout": "TIME LIMIT"}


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


# ---------- drawing helpers ----------

def shade(c, d):
    return tuple(max(0, min(255, v + d)) for v in c)


def tile_rect(r, c):
    return pygame.Rect(MARGIN + c * CELL, MARGIN + r * CELL, CELL, CELL)


def draw_tile(s, rect, base):
    body = rect.inflate(-6, -6)
    pygame.draw.rect(s, shade(base, -45), body.move(0, 3), border_radius=8)
    pygame.draw.rect(s, base, body, border_radius=8)
    pygame.draw.line(s, shade(base, 28), (body.left + 8, body.top + 3), (body.right - 8, body.top + 3), 2)


def draw_bricks(s, rect):
    line = (48, 52, 64)
    for k in (1, 2):
        y = rect.top + k * rect.h // 3
        pygame.draw.line(s, line, (rect.left + 5, y), (rect.right - 5, y), 2)
    pygame.draw.line(s, line, (rect.centerx, rect.top + 5), (rect.centerx, rect.top + rect.h // 3), 2)


def draw_warning(s, cx, cy):
    pts = [(cx, cy - 20), (cx - 20, cy + 15), (cx + 20, cy + 15)]
    pygame.draw.polygon(s, (250, 236, 200), pts)
    pygame.draw.polygon(s, (120, 20, 20), pts, 3)
    pygame.draw.rect(s, (120, 20, 20), (cx - 2, cy - 8, 4, 13))
    pygame.draw.circle(s, (120, 20, 20), (cx, cy + 9), 2)


def draw_flag(s, cx, cy):
    pygame.draw.rect(s, (235, 240, 235), (cx - 14, cy - 20, 3, 40))
    pygame.draw.polygon(s, (255, 255, 255), [(cx - 11, cy - 20), (cx + 14, cy - 12), (cx - 11, cy - 4)])


def draw_bolt(s, cx, cy):
    pts = [(cx + 4, cy - 20), (cx - 10, cy + 3), (cx - 1, cy + 3), (cx - 5, cy + 20), (cx + 10, cy - 4), (cx + 1, cy - 4)]
    pygame.draw.polygon(s, (255, 240, 120), pts)


def draw_coin(s, cx, cy):
    pygame.draw.circle(s, (170, 130, 30), (cx + 2, cy + 3), 18)
    pygame.draw.circle(s, (240, 200, 70), (cx, cy), 18)
    pygame.draw.circle(s, (255, 235, 140), (cx - 5, cy - 5), 6)


def draw_robot(s, cx, cy):
    body = pygame.Rect(0, 0, 34, 30)
    body.center = (cx, cy + 4)
    pygame.draw.line(s, (200, 205, 215), (cx, body.top), (cx, body.top - 8), 2)
    pygame.draw.circle(s, (255, 90, 90), (cx, body.top - 9), 3)
    pygame.draw.rect(s, (30, 34, 44), body.move(0, 3), border_radius=9)
    pygame.draw.rect(s, (235, 238, 245), body, border_radius=9)
    for ex in (cx - 7, cx + 7):
        pygame.draw.circle(s, (40, 40, 50), (ex, body.centery - 2), 5)
        pygame.draw.circle(s, (80, 170, 255), (ex, body.centery - 2), 3)
    pygame.draw.line(s, (120, 125, 140), (cx - 6, body.bottom - 6), (cx + 6, body.bottom - 6), 2)


def draw_chaser(s, cx, cy):
    pygame.draw.circle(s, (120, 60, 20), (cx, cy + 3), 15)
    pygame.draw.circle(s, COL["chaser"], (cx, cy), 15)
    for ex in (cx - 6, cx + 6):
        pygame.draw.circle(s, (255, 255, 255), (ex, cy - 3), 4)
        pygame.draw.circle(s, (30, 20, 10), (ex + 1, cy - 3), 2)
    pygame.draw.line(s, (60, 20, 10), (cx - 6, cy + 6), (cx + 6, cy + 6), 2)


def draw_board(s):
    for r in range(E.GRID_SIZE):
        for c in range(E.GRID_SIZE):
            pos = (r, c)
            rect = tile_rect(r, c)
            checker = COL["empty"] if (r + c) % 2 == 0 else shade(COL["empty"], -6)
            if pos in E.WALLS:
                draw_tile(s, rect, COL["wall"])
                draw_bricks(s, rect)
            elif pos in E.HAZARDS:
                draw_tile(s, rect, COL["hazard"])
                draw_warning(s, *rect.center)
            elif pos == E.GOAL:
                draw_tile(s, rect, COL["goal"])
                draw_flag(s, *rect.center)
            elif pos in E.RECHARGE:
                draw_tile(s, rect, COL["recharge"])
                draw_bolt(s, *rect.center)
            elif pos in E.COLLECTIBLES:
                draw_tile(s, rect, checker)
                draw_coin(s, *rect.center)
            else:
                draw_tile(s, rect, checker)


def draw_background(s):
    w, h = s.get_size()
    for y in range(h):
        t = y / h
        pygame.draw.line(s, (int(20 + 10 * t), int(22 + 10 * t), int(30 + 12 * t)), (0, y), (w, y))


def draw_message(s, fonts, text):
    draw_background(s)
    t = fonts["main"].render(text, True, COL["text"])
    s.blit(t, t.get_rect(center=(s.get_width() // 2, s.get_height() // 2)))
    pygame.display.flip()
    pygame.event.pump()


# ---------- game screen ----------

def draw_gauge(s, fonts, fuel):
    board = E.GRID_SIZE * CELL
    gx = MARGIN * 2 + board
    top, bot = MARGIN, MARGIN + board
    pygame.draw.rect(s, PANEL, (gx, top, GAUGE_W, board), border_radius=10)
    frac = max(0, fuel) / E.MAX_FUEL
    fill_h = int((board - 8) * frac)
    color = COL["goal"] if frac > 0.5 else (235, 170, 60) if frac > 0.2 else COL["hazard"]
    if fill_h > 0:
        pygame.draw.rect(s, color, (gx + 6, bot - 4 - fill_h, GAUGE_W - 12, fill_h), border_radius=6)
    lab = fonts["small"].render("FUEL", True, COL["text"])
    s.blit(lab, lab.get_rect(center=(gx + GAUGE_W // 2, top - 12)))
    val = fonts["small"].render(f"{fuel}/{E.MAX_FUEL}", True, COL["text"])
    s.blit(val, val.get_rect(center=(gx + GAUGE_W // 2, bot + 14)))


def draw_banner(s, fonts, outcome):
    board = E.GRID_SIZE * CELL
    text = OUTCOME_TEXT.get(outcome, str(outcome))
    color = COL["goal"] if outcome == "goal" else COL["hazard"]
    overlay = pygame.Surface((board, 64), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 185))
    y = MARGIN + board // 2 - 32
    s.blit(overlay, (MARGIN, y))
    t = fonts["big"].render(text, True, color)
    s.blit(t, t.get_rect(center=(MARGIN + board // 2, y + 32)))


def draw_status(s, fonts, label, seed, steps, total):
    panel = pygame.Rect(MARGIN, MARGIN + E.GRID_SIZE * CELL + 14, s.get_width() - 2 * MARGIN, 68)
    pygame.draw.rect(s, PANEL, panel, border_radius=12)
    l1 = fonts["main"].render(f"{label}   seed {seed}", True, COL["text"])
    l2 = fonts["main"].render(f"steps {steps}   reward {total:.0f}", True, COL["text"])
    s.blit(l1, (panel.left + 16, panel.top + 10))
    s.blit(l2, (panel.left + 16, panel.top + 38))
    hint = fonts["small"].render("SPACE new seed    N next policy    ESC menu", True, (130, 135, 150))
    s.blit(hint, hint.get_rect(midright=(panel.right - 16, panel.top + 38)))


def draw_game(s, fonts, path, outcome, total, label, seed, settings):
    s.fill(BG)
    draw_board(s)
    n = len(path)
    if settings["trail"]:
        for i, (r, c, _) in enumerate(path):
            alpha = 70 + int(185 * i / max(1, n - 1))
            cx, cy = tile_rect(r, c).center
            dot = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
            pygame.draw.circle(dot, (*COL["path"], alpha), (CELL // 2, CELL // 2), 6)
            s.blit(dot, (cx - CELL // 2, cy - CELL // 2))
    r, c, fuel = path[-1]
    if settings["chaser"] and n > CHASE_LAG:
        kr, kc, _ = path[-1 - CHASE_LAG]
        draw_chaser(s, *tile_rect(kr, kc).center)
    draw_robot(s, *tile_rect(r, c).center)
    if outcome:
        draw_banner(s, fonts, outcome)
    draw_gauge(s, fonts, fuel)
    draw_status(s, fonts, label, seed, n - 1, total)


# ---------- main menu ----------

def menu_row(key, settings):
    if key == "start":
        return "Start game", ""
    if key == "policy":
        return "Policy", POLICY_LABEL[POLICY_KEYS[settings["policy"]]]
    if key == "seed":
        return "Seed", str(settings["seed"])
    if key == "trail":
        return "Path trail", "On" if settings["trail"] else "Off"
    if key == "chaser":
        return "Chaser", "On" if settings["chaser"] else "Off"
    if key == "speed":
        return "Speed", SPEEDS[settings["speed"]][0]
    return "Quit", ""


def adjust(settings, key, step):
    if key == "policy":
        settings["policy"] = (settings["policy"] + step) % len(POLICY_KEYS)
    elif key == "seed":
        settings["seed"] = max(0, settings["seed"] + step)
    elif key == "trail":
        settings["trail"] = not settings["trail"]
    elif key == "chaser":
        settings["chaser"] = not settings["chaser"]
    elif key == "speed":
        settings["speed"] = (settings["speed"] + step) % len(SPEEDS)


def draw_menu(s, fonts, settings, sel):
    draw_background(s)
    w, h = s.get_size()
    t = fonts["title"].render("FUEL NAVIGATOR", True, COL["text"])
    s.blit(t, t.get_rect(center=(w // 2, 90)))
    sub = fonts["small"].render("A stochastic gridworld with a fuel limit", True, (150, 155, 170))
    s.blit(sub, sub.get_rect(center=(w // 2, 130)))

    panel = pygame.Rect(0, 0, 440, len(MENU_ITEMS) * 58 + 24)
    panel.midtop = (w // 2, 170)
    pygame.draw.rect(s, PANEL, panel, border_radius=14)
    for i, key in enumerate(MENU_ITEMS):
        row = pygame.Rect(panel.left + 12, panel.top + 12 + i * 58, panel.w - 24, 48)
        if i == sel:
            pygame.draw.rect(s, COL["accent"], row, border_radius=10)
            pygame.draw.polygon(s, COL["text"], [(row.left + 12, row.centery - 7),
                                                 (row.left + 12, row.centery + 7),
                                                 (row.left + 20, row.centery)])
        label, value = menu_row(key, settings)
        s.blit(fonts["main"].render(label, True, COL["text"]), (row.left + 34, row.centery - 12))
        if value:
            vs = fonts["main"].render(value, True, (170, 200, 255))
            s.blit(vs, vs.get_rect(midright=(row.right - 16, row.centery)))

    hint = fonts["small"].render("UP/DOWN move    LEFT/RIGHT change    ENTER select    ESC quit",
                                 True, (130, 135, 150))
    s.blit(hint, hint.get_rect(center=(w // 2, h - 40)))


def run_menu(screen, fonts, settings, clock):
    sel = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return "quit"
            if event.key == pygame.K_UP:
                sel = (sel - 1) % len(MENU_ITEMS)
            elif event.key == pygame.K_DOWN:
                sel = (sel + 1) % len(MENU_ITEMS)
            elif event.key == pygame.K_LEFT:
                adjust(settings, MENU_ITEMS[sel], -1)
            elif event.key == pygame.K_RIGHT:
                adjust(settings, MENU_ITEMS[sel], 1)
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                item = MENU_ITEMS[sel]
                if item == "start":
                    return "start"
                if item == "quit":
                    return "quit"
                adjust(settings, item, 1)
        draw_menu(screen, fonts, settings, sel)
        pygame.display.flip()
        clock.tick(30)


def get_agent(cache, key, screen, fonts):
    if key not in cache:
        draw_message(screen, fonts, f"Training {POLICY_LABEL[key]}...")
        cache[key] = build_policy(key)[0]
    return cache[key]


def run_game(screen, fonts, settings, cache, clock):
    act = get_agent(cache, POLICY_KEYS[settings["policy"]], screen, fonts)
    path, outcome, total = run_episode(act, settings["seed"])
    shown = 1
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return "menu"
            if event.key == pygame.K_SPACE:
                settings["seed"] += 1
                path, outcome, total = run_episode(act, settings["seed"])
                shown = 1
            elif event.key == pygame.K_n:
                settings["policy"] = (settings["policy"] + 1) % len(POLICY_KEYS)
                act = get_agent(cache, POLICY_KEYS[settings["policy"]], screen, fonts)
                path, outcome, total = run_episode(act, settings["seed"])
                shown = 1
        if shown < len(path):
            shown += 1
        label = POLICY_LABEL[POLICY_KEYS[settings["policy"]]]
        draw_game(screen, fonts, path[:shown], outcome if shown == len(path) else None,
                  total, label, settings["seed"], settings)
        pygame.display.flip()
        clock.tick(SPEEDS[settings["speed"]][1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=POLICIES, default="dp")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--snapshot", help="save one frame to this PNG and exit (headless check)")
    args = parser.parse_args()

    pygame.init()
    board = E.GRID_SIZE * CELL
    width = MARGIN * 2 + board + GAUGE_W + MARGIN
    height = MARGIN * 2 + board + 82
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Fuel Navigator")
    fonts = {
        "title": pygame.font.Font(None, 80),
        "big": pygame.font.Font(None, 52),
        "main": pygame.font.Font(None, 30),
        "small": pygame.font.Font(None, 22),
    }
    settings = {"policy": POLICY_KEYS.index(args.policy), "seed": args.seed,
                "trail": True, "chaser": True, "speed": 1}
    cache = {}

    if args.snapshot:
        act = get_agent(cache, args.policy, screen, fonts)
        path, outcome, total = run_episode(act, args.seed)
        draw_game(screen, fonts, path, outcome, total, POLICY_LABEL[args.policy], args.seed, settings)
        pygame.image.save(screen, args.snapshot)
        print("saved", args.snapshot, "outcome", outcome, "reward", round(total, 2))
        pygame.quit()
        return 0

    clock = pygame.time.Clock()
    while True:
        if run_menu(screen, fonts, settings, clock) == "quit":
            break
        if run_game(screen, fonts, settings, cache, clock) == "quit":
            break
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
