"""Picture for stage 6, step 3b: the complete agent on both sequences, beside the agent without memory."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
load = lambda n: json.loads((HERE.parents[1] / "stage6" / f"{n}_results.json").read_text())
WEAK, MIXED, BACK = "joints 2x weaker", "state numbers reordered", "reward for running backwards"
SHORT = {"normal": "normal", WEAK: "weaker joints", MIXED: "reordered", BACK: "backward"}
new = load("step3b")
ROWS = [(["normal", WEAK, "normal", MIXED, WEAK, MIXED], new["harder changes"], load("step2")["no memory"]),
        (["normal", BACK] * 3, new["forward and backward"], load("step1b")["no memory"])]
INK, MUTED = "#191919", "#666666"
fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.07, hspace=0.17)
fig.text(0.02, 0.955, "The complete agent recognises every old task it notices, and continues almost at once", fontsize=16.5, weight="bold", color=INK)
fig.text(0.02, 0.925, "HalfCheetah, score on the task of the moment. Average of 10 seeds for each sequence.", fontsize=11.5, color=MUTED)
for ax, (phases, complete, without) in zip(axes, ROWS):
    for r, color, style, label in [(complete, "#257de0", "-", "complete agent (step 3b)"), (without, "#c2571a", "--", "no memory, no new normalizer")]:
        for p, game in enumerate(phases):
            x = np.array(r["lives"][0][p]["step"]) / 1000 + 500 * p
            ax.plot(x, np.mean([l[p][game] for l in r["lives"]], 0), color=color, ls=style, lw=2.4, label=label if p == 0 else None)
    for p, game in enumerate(phases):
        if p % 2:
            ax.axvspan(p * 500, (p + 1) * 500, color="#f1f1f1")
        ax.text(500 * p + 250, 1.02, f"{p + 1} {SHORT[game]}", transform=ax.get_xaxis_transform(), ha="center", color=MUTED)
    ax.set_xlim(0, 3000)
    ax.grid(axis="y", color="#e0e0e0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_ylabel("score", color=INK)
axes[1].set_xlabel("training steps (thousands)", color=INK)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.012, 0.918), ncol=2, frameon=False, fontsize=11.5)
fig.savefig(HERE / "5_complete_agent.png", dpi=100)
