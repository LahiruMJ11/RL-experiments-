"""Curves of the A -> B -> A experiment.  Run:  python draw_step2.py CartPole"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
game = sys.argv[1] if len(sys.argv) > 1 else "CartPole"
results = json.loads((HERE.parents[1] / "stage4" / f"step2_results_{game.lower()}.json").read_text())
INK, MUTED, BLUE, ORANGE, GREY = "#191919", "#666666", "#257de0", "#c2571a", "#7a7a7a"

fig, axes = plt.subplots(3, 1, figsize=(13, 12.5), sharex=True)
fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.06, hspace=0.34)
n = len(next(iter(results.values())))
fig.text(0.07, 0.955, f"{game}: learn A, then B, then A again", fontsize=20, weight="bold", color=INK)
fig.text(0.07, 0.928, f"Average of {n} runs. Thin lines in B = each run of the trained agent. "
         "The agent is never told about the changes.", fontsize=12.5, color=MUTED)
for ax, (change, runs) in zip(axes, results.items()):
    phases = [[r["phases"][i] for r in runs] for i in range(3)]
    fresh = [r["fresh"] for r in runs]
    x = np.array(phases[0][0]["step"]) / 1000
    L = x[-1]
    mean = lambda curves, c: np.mean([p[c] for p in curves], axis=0)
    ax.axvspan(L, 2 * L, color="#f4f4f4")
    for p in phases[1]:
        ax.plot(x + L, p[change], color=BLUE, alpha=0.25, lw=1)
    ax.plot(x + L, mean(phases[1], "normal"), color=GREY, lw=2, ls=":", label="trained agent, tested on A during B")
    ax.plot(x + L, mean(fresh, change), color=ORANGE, lw=3, label="fresh agent on B")
    if "uncertain" in runs[0]:
        ax.plot(x + L, mean([r["uncertain"] for r in runs], change), color="#1b8a5a", lw=2.2, ls="--",
                label="trained agent, made uncertain at B")
    for i, c in enumerate(["normal", change, "normal"]):
        ax.plot(x + i * L, mean(phases[i], c), color=BLUE, lw=3, label="trained agent on the current game" if i == 0 else None)
    ax.set_title(f"B = {change}", fontsize=14, weight="bold", color=INK, loc="left", pad=24)
    for i, word in enumerate(["A: normal game", "B: changed game", "A again"]):
        ax.text((i + 0.5) * L, 1.0, word, ha="center", va="bottom", fontsize=11.5, color=MUTED, transform=ax.get_xaxis_transform())
    ax.set_xlim(0, 3 * L)
    ax.set_ylabel("score", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e2e2")
    ax.set_axisbelow(True)
axes[-1].set_xlabel("training steps (thousands)", fontsize=12)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0.06, 0.925), ncol=2, frameon=False, fontsize=12)
fig.savefig(HERE / f"2_a_b_a_{game.lower()}.png", dpi=120)
