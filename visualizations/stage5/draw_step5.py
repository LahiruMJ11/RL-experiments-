"""Picture for stage 5, step 5: can a simple controller match perfect timing?"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1] / "stage5"
GAMES = ["normal", "reward for running backwards"]
step4 = json.loads((STAGE5 / "step4_results.json").read_text())["lives"]
step5 = json.loads((STAGE5 / "step5_results.json").read_text())
INK, MUTED, PURPLE, PINK = "#191919", "#666666", "#7a4fc4", "#c4388a"
LINES = [(step4["plain"], "#257de0", "-", "plain: nothing special"), (step4["new"], "#c2571a", "-", "new agent at each change"),
         (step4["timed"], PURPLE, "-", "told when: shrink"), (step5["detect"]["lives"], PURPLE, "--", "detects itself: shrink"),
         (step5["timed + explore"]["lives"], PINK, "-", "told when: shrink + explore"),
         (step5["detect + explore"]["lives"], PINK, "--", "detects itself: shrink + explore")]
fig, ax = plt.subplots(figsize=(13, 6))
fig.subplots_adjust(left=0.07, right=0.98, top=0.73, bottom=0.1)
fig.text(0.02, 0.94, "Can the agent notice the change by itself and repair itself?", fontsize=17, weight="bold", color=INK)
fig.text(0.02, 0.895, "HalfCheetah, score on the game of the moment. Average of 5 runs.", fontsize=11.5, color=MUTED)
for lives, color, dash, label in LINES:
    for p in range(6):
        x = np.array(lives[0][p]["step"]) / 1000 + 500 * p
        ax.plot(x, np.mean([r[p][GAMES[p % 2]] for r in lives], 0), color=color, ls=dash, lw=2.3, label=label if p == 0 else None)
for p in range(6):
    if p % 2:
        ax.axvspan(p * 500, (p + 1) * 500, color="#f1f1f1")
    ax.text(500 * p + 250, 1.02, ["forward", "backward"][p % 2], transform=ax.get_xaxis_transform(), ha="center", color=MUTED)
ax.set_xlim(0, 3000)
ax.grid(axis="y", color="#e0e0e0")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(length=0)
ax.set_ylabel("score", color=INK)
ax.set_xlabel("training steps (thousands)", color=INK)
fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.012, 0.885), ncol=3, frameon=False, fontsize=11.5)
fig.savefig(HERE / "8_simple_controller.png", dpi=110)
