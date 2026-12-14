"""Comparison figure: success rate and average reward per method (mean and std across seeds).

Reads results/results.json (nothing is recomputed) and writes docs/figures/comparison.png.
Afterwards it checks every number drawn on the figure against results/results_table.md and
stops with an error naming the first mismatch.
Run from the project root:  python -m scripts.make_comparison   (also called by make_figures.py)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS = os.path.join(ROOT, "results", "results.json")
TABLE = os.path.join(ROOT, "results", "results_table.md")
OUT = os.path.join(ROOT, "docs", "figures", "comparison.png")

# (results.json key, label on the figure, colour, hatch). Colours match convergence.png.
METHODS = [
    ("Value Iteration", "Dynamic\nProgramming", "#7f7f7f", None),
    ("Q-learning", "Q-learning", "#1f77b4", None),
    ("REINFORCE", "REINFORCE", "#d62728", None),
    ("Q-learning (20,000 episodes)", "Q-learning\n(20,000 episodes)\nsensitivity check", "#1f77b4", "///"),
    ("Random baseline", "Random\nbaseline", "#d9d9d9", None),
]


def fmt_success(stats):
    return f"{stats['mean'] * 100:.1f}", f"{stats['std'] * 100:.1f}"


def fmt_reward(stats):
    return f"{stats['mean']:.2f}", f"{stats['std']:.2f}"


def draw_panel(ax, methods, metric, fmt, scale, ylabel, title, suffix=""):
    for i, (key, label, color, hatch) in enumerate(METHODS):
        s = methods[key]["summary"][metric]
        mean, std = s["mean"] * scale, s["std"] * scale
        bar = ax.bar(i, mean, color=color, edgecolor="#1f77b4" if hatch else "#444444",
                     hatch=hatch, linewidth=1.0, width=0.65, zorder=2)
        if hatch:
            bar[0].set_facecolor("#c6dcec")  # lighter fill so the hatch reads
        ax.errorbar(i, mean, yerr=std, color="black", capsize=5, lw=1.3, zorder=3)
        m, sd = fmt(s)
        top = max(mean + std, 0)
        ax.annotate(f"{m}{suffix}\n({sd}{suffix})", (i, top), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(METHODS)), [m[1] for m in METHODS], fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.axhline(0, color="#444444", lw=0.8, zorder=1)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.margins(y=0.18)
    ax.set_axisbelow(True)


def check_against_table(methods):
    """Compare the numbers drawn on the figure with results_table.md; raise on any mismatch."""
    rows = {}
    with open(TABLE, encoding="utf-8") as f:
        for line in f:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 3 and cells[0] in methods:
                rows[cells[0]] = cells
    bad = []
    for key, *_ in METHODS:
        s = methods[key]["summary"]
        sm, ss = fmt_success(s["success_rate"])
        rm, rs = fmt_reward(s["avg_reward"])
        drawn = {"Average reward": f"{rm} ± {rs}", "Success rate": f"{sm}% ± {ss}"}
        cells = rows.get(key)
        if cells is None:
            bad.append(f"{key}: row missing from results_table.md")
            continue
        for col, val in drawn.items():
            idx = {"Average reward": 1, "Success rate": 2}[col]
            ok = cells[idx] == val
            print(f"  {'OK ' if ok else 'BAD'} {key:30s} {col:15s} figure: {val:18s} table: {cells[idx]}")
            if not ok:
                bad.append(f"{key} / {col}: figure {val!r} vs table {cells[idx]!r}")
    if bad:
        raise SystemExit("Figure does not match results_table.md:\n  " + "\n  ".join(bad))
    print("Check passed: every number on comparison.png matches results/results_table.md")


def make_comparison():
    with open(RESULTS, encoding="utf-8") as f:
        methods = json.load(f)["methods"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), facecolor="white")
    draw_panel(ax1, methods, "success_rate", fmt_success, 100, "Success rate (%)",
               "Success rate (%)", suffix="%")
    draw_panel(ax2, methods, "avg_reward", fmt_reward, 1, "Average reward per episode",
               "Average reward")
    ax1.set_ylim(top=118)  # leave room for the labels above the 100% mark
    fig.suptitle("Evaluation on held-out seeds 1000 to 1099 (mean and std across 5 seeds)",
                 fontsize=13, fontweight="bold")
    fig.text(0.5, 0.012, "DP is deterministic, so its std is 0.", ha="center", fontsize=10,
             color="#333333")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", OUT)
    check_against_table(methods)


if __name__ == "__main__":
    make_comparison()
