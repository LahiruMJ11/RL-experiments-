"""Picture for stage 5, step 3b: is the old actor held back by its size or by its skill?"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
d = json.loads((HERE.parents[1] / "stage5" / "step3b_results.json").read_text())
INK, MUTED = "#191919", "#666666"
STYLE = {"new actor (small, no skill)": ("#c2571a", "-", "new: small weights, no skill"),
         "shrunk (small, skill)": ("#c2571a", "--", "shrunk: small weights, old pattern"),
         "shuffled (large, no skill)": ("#257de0", "--", "shuffled: large weights, no skill"),
         "old actor (large, skill)": ("#257de0", "-", "old: large weights, old skill")}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
fig.subplots_adjust(left=0.07, right=0.98, top=0.72, bottom=0.11, wspace=0.16)
fig.text(0.02, 0.935, "What holds the old actor back: its large weights or its old skill?", fontsize=17, weight="bold", color=INK)
fig.text(0.02, 0.885, "HalfCheetah learning B after A. Only the actor differs. Average of 5 runs.", fontsize=11.5, color=MUTED)
for ax, (change, tests) in zip(axes, d.items()):
    for name, (color, dash, label) in STYLE.items():
        runs = tests[name]
        ax.plot(np.array(runs[0]["step"]) / 1000, np.mean([r[change] for r in runs], 0), color=color, ls=dash, lw=2.5, label=label)
    ax.set_title(f"B = {change}", loc="left", fontsize=12.5, weight="bold", color=INK)
    ax.set_xlabel("training steps in B (thousands)", color=INK)
    ax.set_xlim(0, 1000)
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_ylabel("score on B", color=INK)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.012, 0.87), ncol=2, frameon=False, fontsize=11.5)
fig.savefig(HERE / "4_size_or_skill.png", dpi=110)
