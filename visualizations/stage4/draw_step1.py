"""Which changes hurt a trained agent? Reads stage4/step1_results.json.  Run:  python draw_step1.py"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage4"))
from changes import CHANGES

results = json.loads((HERE.parents[1] / "stage4" / "step1_results.json").read_text())
INK, MUTED = "#191919", "#666666"
COLORS = {"-": "#8a8a8a", "dynamics": "#257de0", "reward": "#c2571a", "observations": "#1b8a5a"}

fig, axes = plt.subplots(1, 2, figsize=(17, 7.6))
fig.subplots_adjust(left=0.165, right=0.98, top=0.79, bottom=0.10, wspace=0.46)
fig.text(0.02, 0.94, "Which changes hurt a trained agent?", fontsize=20, weight="bold", color=INK)
fig.text(0.02, 0.895, "Trained on the normal game, then tested on a changed one without any learning. "
         "Bar = average of 5 agents, dots = each agent.", fontsize=13, color=MUTED)
for ax, game in zip(axes, CHANGES):
    names = ["normal"] + sorted(list(CHANGES[game])[1:], key=lambda c: -np.mean(results[game][c]))
    for y, c in enumerate(names):
        x = results[game][c]
        ax.barh(y, np.mean(x), color=COLORS[CHANGES[game][c][0]], alpha=0.55, height=0.62)
        ax.plot(x, [y] * len(x), "o", color=INK, ms=4.5, alpha=0.7)
    ax.set_yticks(range(len(names)), names, fontsize=12)
    ax.invert_yaxis()
    ax.axvline(np.mean(results[game]["normal"]), color=MUTED, lw=1, ls="--")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_title(game, fontsize=15, weight="bold", color=INK, loc="left")
    ax.set_xlabel("score", fontsize=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.55) for c in COLORS.values()]
fig.legend(handles, ["normal game", "dynamics changed", "reward changed", "observations changed"],
           loc="upper left", bbox_to_anchor=(0.012, 0.885), ncol=4, frameon=False, fontsize=12)
fig.savefig(HERE / "1_which_changes_hurt.png", dpi=130)
