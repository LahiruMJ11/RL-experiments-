"""Picture for stage 6, step 1: what happens when an old task comes back?"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GAMES = ["normal", "reward for running backwards"]
memory = json.loads((ROOT / "stage6" / "step1_results.json").read_text())["newest"]
before = json.loads((ROOT / "stage5" / "step5_results.json").read_text())["detect + explore"]["lives"]
INK, MUTED = "#191919", "#666666"
PER_PHASE = 500_000 // 2048
curves = {"copy": [], "rejected": [], "none": [], "missed": []}
for life, events in zip(memory["lives"], memory["events"]):
    decided = {e["batch"] // PER_PHASE: e["decision"] for e in events if e["batch"] % PER_PHASE == 0}
    for p in range(2, 6):                                   # tasks 3 to 6 are all old tasks coming back
        kind = "missed" if p not in decided else "rejected" if decided[p] == "new" else "copy"
        curves[kind].append(life[p][GAMES[p % 2]])
for life in before:
    curves["none"] += [life[p][GAMES[p % 2]] for p in range(2, 6)]
print({k: len(v) for k, v in curves.items()})
x = np.array(memory["lives"][0][0]["step"]) / 1000
LINES = [("copy", "#257de0", "memory: the saved copy was used"), ("rejected", "#c2571a", "memory: the right copy was wrongly rejected"),
         ("none", "#7a4fc4", "no memory (Stage 5 agent)"), ("missed", "#666666", "memory: the change was not noticed")]
fig, ax = plt.subplots(figsize=(11, 5.8))
fig.subplots_adjust(left=0.08, right=0.98, top=0.72, bottom=0.11)
fig.text(0.02, 0.94, "An old task comes back: a saved copy continues almost at once", fontsize=16.5, weight="bold", color=INK)
fig.text(0.02, 0.89, "HalfCheetah, tasks 3 to 6, five seeds. Average score after the task changes.", fontsize=11.5, color=MUTED)
for (k, color, label), style in zip(LINES, ["-", "-", "--", ":"]):
    ax.plot(x, np.mean(curves[k], 0), color=color, ls=style, lw=2.4, label=f"{label} ({len(curves[k])} times)")
ax.axhline(0, color="#bbbbbb", lw=0.8)
ax.set_xlim(0, 500)
ax.grid(axis="y", color="#e0e0e0")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(length=0)
ax.set_ylabel("score", color=INK)
ax.set_xlabel("training steps since the old task came back (thousands)", color=INK)
fig.legend(loc="upper left", bbox_to_anchor=(0.012, 0.875), ncol=2, frameon=False, fontsize=11.5)
fig.savefig(HERE / "1_memory.png", dpi=110)
