"""Picture for stage 7, step 2: the final exam, with fallen robots helped up in training."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
results = json.loads((HERE.parents[1] / "stage7" / "step2_results.json").read_text())
GAMES = ["normal", "reward for running backwards", "joints 2x weaker", "state numbers reordered",
         "reward for running backwards", "normal", "state numbers reordered", "joints 2x weaker"]
SHORT = dict(zip(GAMES, ["normal", "backward", "weaker joints", "reordered"]))
INK, MUTED = "#191919", "#666666"
LINES = [("complete", "#257de0", "-", "complete agent"), ("no memory", "#c2571a", "--", "no memory (same alarm and repair)"),
         ("new agent", "#7a4fc4", "-.", "new agent for every task (told about changes)"), ("plain", "#666666", ":", "plain PPO")]
fig, ax = plt.subplots(figsize=(14, 6))
fig.subplots_adjust(left=0.06, right=0.985, top=0.76, bottom=0.1)
fig.text(0.02, 0.94, "Final exam: the memory gives a fast start whenever an old task returns", fontsize=16.5, weight="bold", color=INK)
fig.text(0.02, 0.895, "HalfCheetah, score on the task of the moment. Average of 10 unused seeds, with all rules frozen. In training, a fallen robot is put back on its feet.", fontsize=11.5, color=MUTED)
for kind, color, style, label in LINES:
    for p, game in enumerate(GAMES):
        runs = [l[p] for l in results[kind]["lives"]]
        start = 0 if kind != "new agent" or p == 0 else 1   # a new agent's first test is before any training
        x = np.array(runs[0]["step"]) / 1000 + 500 * p
        ax.plot(x[start:], np.mean([r[game] for r in runs], 0)[start:], color=color, ls=style, lw=2.3, label=label if p == 0 else None)
for p, game in enumerate(GAMES):
    if p % 2:
        ax.axvspan(p * 500, (p + 1) * 500, color="#f1f1f1")
    ax.text(500 * p + 250, 1.02, f"{p + 1} {SHORT[game]}" + (" returns" if p > 3 else ""), transform=ax.get_xaxis_transform(), ha="center", color=MUTED, fontsize=9.5)
ax.set_xlim(0, 4000)
ax.grid(axis="y", color="#e0e0e0")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(length=0)
ax.set_ylabel("score", color=INK)
ax.set_xlabel("training steps (thousands)", color=INK)
fig.legend(loc="upper left", bbox_to_anchor=(0.012, 0.885), ncol=4, frameon=False, fontsize=11)
fig.savefig(HERE / "1_final_exam.png", dpi=105)
