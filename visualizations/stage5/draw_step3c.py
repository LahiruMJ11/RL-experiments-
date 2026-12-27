"""Picture for stage 5, step 3c: learning B after shrinking the actor by different amounts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
d = json.loads((HERE.parents[1] / "stage5" / "step3c_results.json").read_text())
INK, MUTED = "#191919", "#666666"
STYLE = {"1 (unchanged)": ("#9a9a9a", "unchanged"), "0.8": ("#9cc4f2", "x 0.8"), "0.6": ("#4a90e0", "x 0.6"),
         "0.4": ("#134a8e", "x 0.4"), "new actor": ("#c2571a", "new actor")}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
fig.subplots_adjust(left=0.07, right=0.98, top=0.75, bottom=0.11, wspace=0.16)
fig.text(0.02, 0.935, "How much must the old actor shrink before it can learn B?", fontsize=17, weight="bold", color=INK)
fig.text(0.02, 0.885, "All weights of the actor are multiplied by one factor when B starts. Average of 5 runs.", fontsize=11.5, color=MUTED)
for ax, (change, tests) in zip(axes, d.items()):
    for name, (color, label) in STYLE.items():
        runs = tests[name]
        ax.plot(np.array(runs[0]["step"]) / 1000, np.mean([r[change] for r in runs], 0), color=color, lw=2.6, label=label)
    ax.set_title(f"B = {change}", loc="left", fontsize=12.5, weight="bold", color=INK)
    ax.set_xlabel("training steps in B (thousands)", color=INK)
    ax.set_xlim(0, 1000)
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_ylabel("score on B", color=INK)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.012, 0.87), ncol=5, frameon=False, fontsize=11.5)
fig.savefig(HERE / "5_how_much_shrink.png", dpi=110)
