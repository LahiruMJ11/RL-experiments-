"""Picture for stage 5, step 3: how well old and new networks learn the same exercise."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
d = json.loads((HERE.parents[1] / "stage5" / "step3_results.json").read_text())
r = d["reward for running backwards"]
INK, MUTED, BLUE, ORANGE, GRAY = "#191919", "#666666", "#257de0", "#c2571a", "#8a8a8a"
LINES = [("new", ORANGE, "-", "new network"), ("old, end of A", BLUE, "-", "old network, end of A"),
         ("old, end of B", BLUE, "--", "old network, end of B"), ("fresh agent, end of B", GRAY, "-", "fresh agent, end of B")]
fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), sharex=True)
fig.subplots_adjust(left=0.09, right=0.98, top=0.8, bottom=0.08, wspace=0.16, hspace=0.24)
fig.text(0.02, 0.95, "Can the old network still learn a new exercise?", fontsize=17, weight="bold", color=INK)
fig.text(0.02, 0.915, "Remaining error, lower is better (both scales are logarithmic). Average of 5 runs, no game involved.",
         fontsize=11.5, color=MUTED)
x = [max(s, 10) for s in d["steps"]]                         # step 0 is drawn at the left edge
for row, part in zip(axes, ("actor", "critic")):
    for ax, kind in zip(row, ("smooth pattern", "pure noise")):
        for name, color, style, label in LINES:
            ax.plot(x, np.mean(r[f"{part} | {kind} | {name}"], 0), color=color, ls=style, lw=2.4, marker="o", ms=5, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1, 130)
        ax.set_yticks([1, 3, 10, 30, 100], ["1%", "3%", "10%", "30%", "100%"])
        ax.set_xticks([10, 30, 100, 300, 1000, 3000], ["0", "30", "100", "300", "1000", "3000"])
        ax.minorticks_off()
        ax.set_title(f"{part.upper()}: {kind}", loc="left", fontsize=12.5, weight="bold", color=INK)
        ax.grid(axis="y", color="#e5e5e5")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
for ax in axes[1]:
    ax.set_xlabel("learning steps", color=INK)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.012, 0.9), ncol=4, frameon=False, fontsize=11.5)
fig.savefig(HERE / "3_exercise.png", dpi=110)
