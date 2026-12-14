"""Regenerate every documentation figure for Fuel Navigator.

Usage (from the project root):   python scripts/make_figures.py
Needs matplotlib (pip install -r requirements-docs.txt). Writes into docs/figures/:
  grid_map.png, state_transition.png, state_transition_caption.txt,
  step_flowchart.md, pseudocode.md
Every number comes from env.py (layout constants, rewards, and the real P model); nothing
is hand-typed, so re-run this after changing the layout or rules.
"""
import os
import sys
from collections import deque

import matplotlib

matplotlib.use("Agg")  # headless: write files only
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import env as E  # noqa: E402
from check_design import value_iteration  # noqa: E402  (reuses Value Iteration on the real P)
from env import FuelNavigatorEnv, GAMMA  # noqa: E402
from make_comparison import make_comparison  # noqa: E402
from make_policy_figure import make_policy_map  # noqa: E402

OUT = os.path.join(ROOT, "docs", "figures")
DPI = 300
ACTION_NAMES = {0: "up", 1: "down", 2: "left", 3: "right"}
MAX_DEPTH = 2  # state-transition diagram horizon (steps from the start state)


# =============================================================== 1. grid_map.png
def make_grid_map():
    """Draw the layout straight from env.py's constants."""
    n = E.GRID_SIZE
    fig, ax = plt.subplots(figsize=(7, 7.8))
    colors = {"wall": "#4a4a4a", "hazard": "#e04848", "collect": "#ffe14d",
              "recharge": "#5cc26a", "start": "#9ecbff", "goal": "#b69cff", "empty": "#f7f7f7"}

    for r in range(n):
        for c in range(n):
            cell = (r, c)
            kind = ("wall" if cell in E.WALLS else "hazard" if cell in E.HAZARDS
                    else "collect" if cell in E.COLLECTIBLES else "recharge" if cell in E.RECHARGE
                    else "start" if cell == E.START else "goal" if cell == E.GOAL else "empty")
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=colors[kind], edgecolor="#888", lw=1))
            cx, cy = c + 0.5, r + 0.5
            if kind == "hazard":
                ax.plot([c + .25, c + .75], [r + .25, r + .75], color="white", lw=3)
                ax.plot([c + .25, c + .75], [r + .75, r + .25], color="white", lw=3)
            elif kind == "collect":
                ax.plot(cx, cy, marker="*", ms=26, color="#d4a000", mec="#7a5c00")
            elif kind == "recharge":
                ax.text(cx, cy, "R", ha="center", va="center", fontsize=22, fontweight="bold",
                        color="white")
            elif kind in ("start", "goal"):
                ax.text(cx, cy, "S" if kind == "start" else "G", ha="center", va="center",
                        fontsize=24, fontweight="bold", color="#1b1b4b")

    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)  # row 0 at the top
    ax.set_aspect("equal")
    ax.set_xticks([i + .5 for i in range(n)], labels=range(n))
    ax.set_yticks([i + .5 for i in range(n)], labels=range(n))
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle(f"Fuel-Limited Navigator: Layout ({n} x {n})", fontsize=15, fontweight="bold",
                 y=0.985)

    def patch(color):
        return Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="#888")

    handles = [
        (patch(colors["wall"]), f"Wall ({len(E.WALLS)})"),
        (patch(colors["hazard"]), f"Hazard, X ({len(E.HAZARDS)}): {E.R_HAZARD} and episode ends"),
        (patch(colors["collect"]), f"Collectible, star ({len(E.COLLECTIBLES)}): +{E.R_COLLECT} once"),
        (patch(colors["recharge"]), f"Recharge, R ({len(E.RECHARGE)}): fuel = {E.MAX_FUEL}"),
        (patch(colors["start"]), "S = start"),
        (patch(colors["goal"]), f"G = goal: +{E.R_GOAL}"),
    ]
    fig.legend([h for h, _ in handles], [t for _, t in handles], loc="lower center", ncol=2,
               frameon=False, fontsize=10)
    fig.subplots_adjust(top=0.90, bottom=0.14)
    fig.savefig(os.path.join(OUT, "grid_map.png"), dpi=DPI)
    plt.close(fig)


# =============================================================== 2. state_transition.png
def terminal_kind(env, s):
    row, col, fuel, _ = env.decode(s)
    if (row, col) == E.GOAL:
        return "goal"
    if (row, col) in E.HAZARDS:
        return "hazard"
    return "fuel-out"


def make_state_transition():
    """BFS over the real P, following ONLY the greedy action, up to MAX_DEPTH steps."""
    env = FuelNavigatorEnv()
    _, policy, _ = value_iteration(env)
    start = env.encode(*E.START, E.MAX_FUEL, 0)

    depth, terminal = {start: 0}, set()
    edges = []  # (src, dst, action, prob)
    q = deque([start])
    while q:
        s = q.popleft()
        if depth[s] == MAX_DEPTH:
            continue  # nodes at the horizon are shown but not expanded
        a = int(policy[s])
        for p, ns, r, done in env.P[s][a]:
            edges.append((s, ns, a, p))
            if done:
                terminal.add(ns)
            if ns not in depth:
                depth[ns] = depth[s] + 1
                q.append(ns)

    # Layered layout: one column per step, nodes spread vertically.
    xgap, ygap, w, h = 6.2, 1.5, 2.5, 0.7
    pos, cols = {}, {}
    for d in range(MAX_DEPTH + 1):
        nodes = sorted(s for s in depth if depth[s] == d)
        if d > 0:
            # Order each column by the probability-weighted height of its parents (fewer crossings).
            def bary(s):
                inc = [(p, pos[src][1]) for src, dst, _, p in edges if dst == s and src in pos]
                return sum(p * y for p, y in inc) / sum(p for p, _ in inc)
            nodes.sort(key=lambda s: -bary(s))
        cols[d] = nodes
        for i, s in enumerate(nodes):
            pos[s] = (d * xgap, ((len(nodes) - 1) / 2 - i) * ygap)

    tallest = max(len(v) for v in cols.values())
    fig, ax = plt.subplots(figsize=(4.2 * (MAX_DEPTH + 1), max(4.5, 1.1 * tallest + 1.8)))
    ax.set_axis_off()

    for s, (x, y) in pos.items():
        row, col, fuel, mask = env.decode(s)
        label = f"({row}, {col}, {fuel}, {mask:03b})"
        face = "#cfe8ff" if s == start else "#f4f4f4"
        if s in terminal:
            label += f"\n[{terminal_kind(env, s)}]"
            face = "#ffd9d9"
            ax.add_patch(FancyBboxPatch((x - w / 2 - .09, y - h / 2 - .09), w + .18, h + .18,
                                        boxstyle="round,pad=0.02,rounding_size=0.12",
                                        fc="none", ec="black", lw=1.4, zorder=2))
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=face, ec="black", lw=1.4, zorder=3))
        ax.text(x, y, label, ha="center", va="center", fontsize=11, zorder=4)

    for src, dst, a, p in edges:
        (x0, y0), (x1, y1) = pos[src], pos[dst]
        ax.annotate("", xy=(x1 - w / 2 - .12, y1), xytext=(x0 + w / 2 + .12, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#333", shrinkA=0, shrinkB=0),
                    zorder=1)
        t = 0.70  # label near the arrowhead, where edges into different nodes are far apart
        ax.text(x0 + w / 2 + .12 + t * (x1 - x0 - w - .24), y0 + t * (y1 - y0),
                f"{ACTION_NAMES[a]}, {p:.3f}",
                ha="center", va="center", fontsize=9, zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.5))

    ax.set_xlim(-w / 2 - .4, MAX_DEPTH * xgap + w / 2 + .4)
    ymax = (tallest - 1) / 2 * ygap + h
    ax.set_ylim(-ymax - .3, ymax + .9)
    for d in range(MAX_DEPTH + 1):
        ax.text(d * xgap, ymax + .45, "start" if d == 0 else f"after {d} step{'s' * (d > 1)}",
                ha="center", fontsize=11, color="#555")
    ax.set_title(f"Greedy-policy transitions from the start state, first {MAX_DEPTH} steps",
                 fontsize=14, fontweight="bold")
    fig.text(0.5, 0.01, "Node = (row, col, fuel, collected-mask bits). Edge = greedy action, "
             "probability from P. Double border = terminal.", ha="center", fontsize=9,
             color="#555")
    fig.savefig(os.path.join(OUT, "state_transition.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    s0_action = ACTION_NAMES[int(policy[start])]
    caption = (
        "state_transition.png\n"
        f"States reachable from the start state (row 0, col 0, fuel {E.MAX_FUEL}, mask 000) within "
        f"{MAX_DEPTH} steps when following the greedy policy (Value Iteration on P, gamma = {GAMMA}).\n"
        "The full diagram (thousands of states) is too large, so it is reduced to this "
        f"{MAX_DEPTH}-step horizon: {len(depth)} states, {len(edges)} edges. States at the horizon "
        "are drawn but not expanded.\n"
        "Only the greedy action's outgoing transitions are drawn, and every edge and probability is "
        "read from env.P (outcomes with the same next state are merged, so the greedy action "
        f"'{s0_action}' from the start has probability "
        f"{max(p for _, _, _, p in [e for e in edges if e[0] == start]):.3f} "
        "for the intended move).\n"
        f"Node label = (row, col, fuel, mask); mask bit i is set once collectible i "
        f"(index order in env.COLLECTIBLES) has been picked up.\n"
        + ("Terminal states are drawn double-bordered. " if terminal else
           "No terminal state (goal, hazard, fuel-out) is reachable within this horizon, so none "
           "appears; the drawing code double-borders them when present. ")
        + "\nRegenerate with: python scripts/make_figures.py\n")
    with open(os.path.join(OUT, "state_transition_caption.txt"), "w", encoding="utf-8") as f:
        f.write(caption)


# =============================================================== 3. step_flowchart.md
def make_flowchart():
    """Mermaid flowchart. Order and constants mirror env.py (_transition + step)."""
    md = f"""# Flowchart of `step(action)`

Mirrors `FuelNavigatorEnv.step` and `_transition` in `env.py`.
Priority when several events coincide: hazard, goal, recharge, out of fuel.
Terminal rewards replace the {E.R_STEP} step cost. The collectible bonus is only reached on
non-terminal steps, after the fuel check.

```mermaid
flowchart TD
    A(["step(action)"]) --> B{{"rand() < {E.SLIP_PROB} (slip)?"}}
    B -- yes --> C["move = uniformly random direction of {E.N_ACTIONS}"]
    B -- no --> D["move = action"]
    C --> E
    D --> E{{"target cell outside grid or a wall?"}}
    E -- yes --> F["stay in place"]
    E -- no --> G["move to target cell"]
    F --> H
    G --> H["fuel = fuel - 1"]
    H --> I{{"cell is a hazard?"}}
    I -- yes --> I2["reward = {E.R_HAZARD}, terminated"]
    I -- no --> J{{"cell is the goal?"}}
    J -- yes --> J2["reward = +{E.R_GOAL}, terminated"]
    J -- no --> K{{"cell is a recharge station?"}}
    K -- yes --> K2["fuel = {E.MAX_FUEL}"]
    K -- no --> L
    K2 --> L{{"fuel <= 0?"}}
    L -- yes --> L2["reward = {E.R_NO_FUEL}, terminated (out of fuel)"]
    L -- no --> M["reward = {E.R_STEP}"]
    M --> N{{"collectible not yet picked up?"}}
    N -- yes --> N2["reward += {E.R_COLLECT}, set its mask bit"]
    N -- no --> O
    N2 --> O["t = t + 1"]
    I2 --> O
    J2 --> O
    L2 --> O
    O --> P{{"not terminated and t >= {E.MAX_STEPS}?"}}
    P -- yes --> P2["truncated = true"]
    P -- no --> Q
    P2 --> Q(["return state, reward, done, info"])
```
"""
    with open(os.path.join(OUT, "step_flowchart.md"), "w", encoding="utf-8") as f:
        f.write(md)


# =============================================================== 4. pseudocode.md
def make_pseudocode():
    """Pseudocode written from env.py; constants are filled in from the module."""
    body = f"""TRANSITION(pos, fuel, mask, move):   # the one rule function, used by step and P
  cell <- pos + delta[move]
  if cell is off-grid or in WALLS: cell <- pos
  fuel <- fuel - 1
  if cell in HAZARDS: return cell, fuel, mask, {E.R_HAZARD}, terminated
  if cell == GOAL:    return cell, fuel, mask, +{E.R_GOAL}, terminated
  if cell in RECHARGE: fuel <- {E.MAX_FUEL}
  if fuel <= 0: return cell, 0, mask, {E.R_NO_FUEL}, terminated
  reward <- {E.R_STEP}
  if cell is an unpicked collectible: reward += {E.R_COLLECT}; set its mask bit
  return cell, fuel, mask, reward, not terminated

RESET(): pos <- START; fuel <- {E.MAX_FUEL}; mask <- 0; t <- 0; return encode(state)

STEP(action):
  error if episode already over
  move <- random direction if rand() < {E.SLIP_PROB} else action
  (pos, fuel, mask, reward, terminated) <- TRANSITION(state, move)
  t <- t + 1
  truncated <- not terminated and t >= {E.MAX_STEPS}
  return encode(state), reward, terminated or truncated, {{truncated, outcome}}

BUILD_P():
  for every state s and action a:
    if cell(s) is wall/hazard/goal or fuel(s) == 0: P[s][a] <- [(1, s, 0, done)]
    else for each direction d of {E.N_ACTIONS}:
      prob <- {E.SLIP_PROB}/{E.N_ACTIONS} + ({1 - E.SLIP_PROB:g} if d == a else 0)
      (outcome) <- TRANSITION(s, d); merge equal outcomes by summing prob
"""
    text = "# Pseudocode (from env.py)\n\n```\n" + body + "```\n"
    assert len(text.splitlines()) < 40, "pseudocode.md must stay under 40 lines"
    with open(os.path.join(OUT, "pseudocode.md"), "w", encoding="utf-8") as f:
        f.write(text)


def main():
    os.makedirs(OUT, exist_ok=True)
    make_grid_map()
    make_state_transition()
    make_flowchart()
    make_pseudocode()
    make_policy_map()  # scripts/make_policy_figure.py (asserts the reported success rate)
    make_comparison()  # scripts/make_comparison.py (reads results/results.json, checks the table)
    for name in sorted(os.listdir(OUT)):
        print("wrote", os.path.join("docs", "figures", name))


if __name__ == "__main__":
    main()
