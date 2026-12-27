"""Picture for stage 5, step 1: how well the agent learns B after some parts were renewed."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
results = json.loads((HERE.parents[1] / "stage5" / "step1_results.json").read_text())
INK, MUTED, BLUE, ORANGE, GRAY = "#191919", "#666666", "#257de0", "#c2571a", "#9a9a9a"

fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
fig.subplots_adjust(left=0.17, right=0.97, top=0.78, bottom=0.11, wspace=0.08)
fig.text(0.02, 0.94, "Which new part lets the HalfCheetah agent learn again?", fontsize=17, weight="bold", color=INK)
fig.text(0.02, 0.885, "Score at the end of B. Bar = average of 5 runs, dots = each run.", fontsize=11.5, color=MUTED)
for ax, (change, tests) in zip(axes, results.items()):
    names = list(tests)
    for y, name in enumerate(names):
        end = [np.mean(r[change][-5:]) for r in tests[name]]
        color = GRAY if name == "nothing" else ORANGE if name.startswith("everything") else BLUE
        ax.barh(y, np.mean(end), color=color, height=0.6)
        ax.scatter(end, [y] * len(end), s=22, color="white", edgecolor=INK, lw=1, zorder=3)
        ax.text(max(max(end), np.mean(end), 0) + 150, y, f"{np.mean(end):.0f}", va="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(names)), names, fontsize=11)
    ax.set_title(f"B = {change}", loc="left", fontsize=12.5, weight="bold", color=INK, pad=10)
    ax.set_xlabel("score at the end of B", color=INK)
    ax.margins(x=0.12)
    ax.axvline(0, color=INK, lw=1)
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
axes[0].invert_yaxis()
axes[0].set_ylabel("new part", color=INK, fontsize=11)
fig.savefig(HERE / "1_which_part_is_guilty.png", dpi=120)
