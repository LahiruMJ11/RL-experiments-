"""Pictures for stage 5, step 4: six phases, and the signals that could warn a controller."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
lives = json.loads((HERE.parents[1] / "stage5" / "step4_results.json").read_text())["lives"]
GAMES = ["normal", "reward for running backwards"]
INK, MUTED = "#191919", "#666666"
STYLE = {"plain": ("#257de0", "plain: nothing special"), "constant": ("#1b8a5a", "constant shrink"),
         "timed": ("#7a4fc4", "shrink at the change"), "new": ("#c2571a", "new agent at each change")}


def frame(ax):
    for p in range(6):
        if p % 2:
            ax.axvspan(p * 500, (p + 1) * 500, color="#f1f1f1")
    ax.set_xlim(0, 3000)
    ax.grid(axis="y", color="#e0e0e0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


fig, ax = plt.subplots(figsize=(13, 5.6))
fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.11)
fig.text(0.02, 0.935, "The game changes five times: the plain agent learns less and less", fontsize=17, weight="bold", color=INK)
fig.text(0.02, 0.885, "HalfCheetah, score on the game of the moment. Average of 5 runs.", fontsize=11.5, color=MUTED)
frame(ax)
for kind, (color, label) in STYLE.items():
    for p in range(6):
        x = np.array(lives[kind][0][p]["step"]) / 1000 + 500 * p
        ax.plot(x, np.mean([r[p][GAMES[p % 2]] for r in lives[kind]], 0), color=color, lw=2.5, label=label if p == 0 else None)
        ax.text(500 * p + 250, 1.02, ["forward", "backward"][p % 2], transform=ax.get_xaxis_transform(), ha="center", color=MUTED)
ax.set_ylabel("score", color=INK)
ax.set_xlabel("training steps (thousands)", color=INK)
fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.012, 0.87), ncol=4, frameon=False, fontsize=11.5)
fig.savefig(HERE / "6_many_changes.png", dpi=110)

fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.07, hspace=0.42)
fig.text(0.02, 0.955, "Fast signals show that the game changed, slow signals show that learning gets harder", fontsize=16, weight="bold", color=INK)
fig.text(0.02, 0.92, "The plain agent, average of 5 runs. The background colour changes when the game changes.", fontsize=11.5, color=MUTED)
for ax, (key, title) in zip(axes, [("reward", "FAST: reward per step"), ("critic error", "FAST: critic's error"),
                                   ("weight size", "SLOW: size of an actor weight"), ("saturated", "SLOW: saturated actor outputs (%)")]):
    frame(ax)
    for p in range(6):
        y = np.mean([r[p][key] for r in lives["plain"]], 0)
        ax.plot(500 * p + np.arange(len(y)) * 500 / len(y), y, color="#257de0", lw=1.8)
    ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK)
axes[-1].set_xlabel("training steps (thousands)", color=INK)
fig.savefig(HERE / "7_warning_signals.png", dpi=110)
