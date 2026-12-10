"""Publication figure of the optimal (Value Iteration) policy -> docs/figures/policy_map.png.

Regenerate:  python scripts/make_policy_figure.py   (or python scripts/make_figures.py for all figures)
Value Iteration and the 1000-episode success rate come from check_design.evaluate(), i.e. the same
settings (gamma 0.95, theta 1e-6, seeds 0..999) as the design check. The script asserts the
published numbers before it saves anything.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import check_design  # noqa: E402
import env as E  # noqa: E402

OUT = os.path.join(ROOT, "docs", "figures")
DPI = 300
DELTA = {a: (dr, dc) for a, (dr, dc) in E.ACTIONS.items()}  # action -> (d_row, d_col)

# Numbers the report quotes; the figure refuses to render if the code disagrees.
EXPECTED_SWEEPS = 41
EXPECTED_V_START = 34.806
EXPECTED_SUCCESS = 0.926


def make_policy_map():
    res, env, policy, _ = check_design.evaluate(set(E.RECHARGE))

    # ---- check the numbers against the report before drawing anything
    print("Success-rate check")
    print(f"  VI sweeps          : {res['sweeps']} (expected {EXPECTED_SWEEPS})")
    print(f"  V(start, fuel 15)  : {res['start_value']:.3f} (expected {EXPECTED_V_START})")
    print(f"  success rate       : {res['success']:.1%} over {check_design.N_EPISODES} episodes "
          f"(expected {EXPECTED_SUCCESS:.1%})")
    assert res["sweeps"] == EXPECTED_SWEEPS, f"sweeps {res['sweeps']} != {EXPECTED_SWEEPS}"
    assert round(res["start_value"], 3) == EXPECTED_V_START, f"V(start) {res['start_value']:.3f}"
    assert round(res["success"], 3) == EXPECTED_SUCCESS, f"success {res['success']:.3%}"
    assert check_design.N_EPISODES == 1000

    n = E.GRID_SIZE
    fig, ax = plt.subplots(figsize=(9.4, 8.65), facecolor="white")
    ax.set_facecolor("white")
    colors = {"wall": "#4a4a4a", "hazard": "#e04848", "collect": "#ffe14d",
              "recharge": "#5cc26a", "start": "#cfe4ff", "goal": "#b69cff", "empty": "#fafafa"}
    arrow_color = "#1b2a49"

    for r in range(n):
        for c in range(n):
            cell = (r, c)
            kind = ("wall" if cell in E.WALLS else "hazard" if cell in E.HAZARDS
                    else "goal" if cell == E.GOAL else "collect" if cell in E.COLLECTIBLES
                    else "recharge" if cell in E.RECHARGE else "start" if cell == E.START
                    else "empty")
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=colors[kind], edgecolor="#d0d0d0", lw=0.8))

            if kind == "hazard":
                ax.plot([c + .27, c + .73], [r + .27, r + .73], color="white", lw=3)
                ax.plot([c + .27, c + .73], [r + .73, r + .27], color="white", lw=3)
            elif kind == "goal":
                ax.text(c + .5, r + .5, "G", ha="center", va="center", fontsize=24,
                        fontweight="bold", color="#1b1b4b")
            if kind in ("wall", "hazard", "goal"):
                continue  # no action is taken in these cells

            # Arrow for the greedy action at fuel = MAX_FUEL, mask = 0.
            a = int(policy[env.encode(r, c, E.MAX_FUEL, 0)])
            dr, dc = DELTA[a]
            cx, cy = c + .5, r + .5
            ax.add_patch(FancyArrowPatch((cx - .27 * dc, cy - .27 * dr), (cx + .27 * dc, cy + .27 * dr),
                                         arrowstyle="-|>", mutation_scale=18, lw=2.2,
                                         color=arrow_color, shrinkA=0, shrinkB=0, zorder=4))
            # Small corner badge for special cells so the arrow stays unobstructed.
            if kind == "start":
                ax.text(c + .12, r + .13, "S", ha="left", va="top", fontsize=15,
                        fontweight="bold", color="#1b1b4b")
            elif kind == "recharge":
                ax.text(c + .12, r + .13, "R", ha="left", va="top", fontsize=15,
                        fontweight="bold", color="white")
            elif kind == "collect":
                ax.plot(c + .22, r + .22, marker="*", ms=15, color="#d4a000", mec="#7a5c00", zorder=3)

    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)  # row 0 at the top
    ax.set_aspect("equal")
    ax.set_xticks([i + .5 for i in range(n)], labels=range(n))
    ax.set_yticks([i + .5 for i in range(n)], labels=range(n))
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("column", fontsize=11)
    ax.set_ylabel("row", fontsize=11)
    ax.tick_params(length=0, labelsize=11)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.suptitle("Optimal policy from Value Iteration (fuel = 15, no collectibles collected)",
                 fontsize=13, fontweight="bold", y=0.975)
    caption = (f"Optimal policy, {res['success']:.1%} success rate over {check_design.N_EPISODES} "
               "simulated episodes. Arrows show the greedy action.")
    fig.text(0.5, 0.03, caption, ha="center", fontsize=10.5, color="#333")
    # Same grid size as before (6.24 in tall): 1.04 in above it, 1.35 in below for legend + caption.
    fig.subplots_adjust(top=0.88, bottom=0.156, left=0.08, right=0.97)

    # ---- legend: two rows between the grid and the caption, drawn with the grid's colours/symbols
    fig_w, fig_h = fig.get_size_inches()
    lax = fig.add_axes([0.05, 0.50 / fig_h, 0.90, 0.78 / fig_h])  # axes units == inches
    lax.set_xlim(0, 0.90 * fig_w)
    lax.set_ylim(0, 0.78)
    lax.axis("off")
    sq, fs = 0.24, 9.5  # swatch size (in), label font size

    def swatch(x, y, kind):
        lax.add_patch(Rectangle((x, y), sq, sq, facecolor=colors[kind], edgecolor="#b0b0b0", lw=0.8))
        cx, cy = x + sq / 2, y + sq / 2
        if kind == "hazard":
            for p, q in (((-1, -1), (1, 1)), ((-1, 1), (1, -1))):
                lax.plot([cx + p[0] * .07, cx + q[0] * .07], [cy + p[1] * .07, cy + q[1] * .07],
                         color="white", lw=2)
        elif kind == "collect":
            lax.plot(cx, cy, marker="*", ms=11, color="#d4a000", mec="#7a5c00")
        elif kind in ("recharge", "start", "goal"):
            lax.text(cx, cy - .005, {"recharge": "R", "start": "S", "goal": "G"}[kind], ha="center",
                     va="center", fontsize=11, fontweight="bold",
                     color="white" if kind == "recharge" else "#1b1b4b")

    def arrow_swatch(x, y):
        lax.add_patch(FancyArrowPatch((x, y + sq / 2), (x + sq + .06, y + sq / 2), arrowstyle="-|>",
                                      mutation_scale=13, lw=2, color=arrow_color,
                                      shrinkA=0, shrinkB=0))

    rows = [
        [("wall", "Wall"), ("hazard", f"Hazard ({E.R_HAZARD})"),
         ("collect", f"Collectible (+{E.R_COLLECT})"),
         ("recharge", f"Recharge station (fuel reset to {E.MAX_FUEL})")],
        [("start", "Start"), ("goal", f"Goal (+{E.R_GOAL})"),
         ("arrow", f"Greedy action at fuel = {E.MAX_FUEL}, no collectibles collected")],
    ]
    char_w, gap = 0.0745, 0.40  # approx label width per character (in), space between entries
    for row_i, entries in enumerate(rows):
        widths = [sq + 0.1 + len(t) * char_w for _, t in entries]
        x = (0.90 * fig_w - (sum(widths) + gap * (len(entries) - 1))) / 2
        y = 0.46 - row_i * 0.40
        for (kind, text), wd in zip(entries, widths):
            arrow_swatch(x, y) if kind == "arrow" else swatch(x, y, kind)
            lax.text(x + sq + (0.14 if kind == "arrow" else 0.1), y + sq / 2 - .005, text,
                     ha="left", va="center", fontsize=fs, color="#222")
            x += wd + gap + (0.04 if kind == "arrow" else 0)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "policy_map.png")
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("  wrote", os.path.join("docs", "figures", "policy_map.png"))


if __name__ == "__main__":
    make_policy_map()
