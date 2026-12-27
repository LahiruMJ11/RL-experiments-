"""Picture for stage 6, step 1b: the fixed memory on ten new seeds."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
GAMES = ["normal", "reward for running backwards"]
results = json.loads((HERE.parents[1] / "stage6" / "step1b_results.json").read_text())
INK, MUTED = "#191919", "#666666"
fig, ax = plt.subplots(figsize=(13, 5.8))
fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.11)
fig.text(0.02, 0.94, "Memory gives a fast start when an old task comes back, but forward stays weaker", fontsize=16.5, weight="bold", color=INK)
fig.text(0.02, 0.89, "HalfCheetah, score on the task of the moment. Average of 10 new seeds. Both agents notice the changes by themselves.",
         fontsize=11.5, color=MUTED)
for kind, color, style in [("memory", "#257de0", "-"), ("no memory", "#c2571a", "--")]:
    for p in range(6):
        x = np.array(results[kind]["lives"][0][p]["step"]) / 1000 + 500 * p
        ax.plot(x, np.mean([l[p][GAMES[p % 2]] for l in results[kind]["lives"]], 0), color=color, ls=style, lw=2.4,
                label=kind if p == 0 else None)
for p in range(6):
    if p % 2:
        ax.axvspan(p * 500, (p + 1) * 500, color="#f1f1f1")
    ax.text(500 * p + 250, 1.02, f"{p + 1} {['forward', 'backward'][p % 2]}", transform=ax.get_xaxis_transform(), ha="center", color=MUTED)
ax.set_xlim(0, 3000)
ax.grid(axis="y", color="#e0e0e0")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(length=0)
ax.set_ylabel("score", color=INK)
ax.set_xlabel("training steps (thousands)", color=INK)
fig.legend(loc="upper left", bbox_to_anchor=(0.012, 0.88), ncol=2, frameon=False, fontsize=11.5)
fig.savefig(HERE / "2_fixed_memory.png", dpi=110)
