"""REINFORCE with and without a baseline, 5 runs each.  Run:  python draw.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage3"))
import reinforce as rf

SEEDS = [5, 6, 7, 8, 9]
INK, MUTED = "#191919", "#666666"
BLOCK = 50                                    # average the scores over 50 episodes


def run(job):
    baseline, seed = job
    policy, scores = rf.train(seed=seed, baseline=baseline)
    return rf.evaluate(policy, True), rf.evaluate(policy, False), scores


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(11, 6.2))
    fig.subplots_adjust(left=0.08, right=0.84, top=0.80, bottom=0.12)
    x = np.arange(BLOCK, rf.EPISODES + 1, BLOCK)
    with ProcessPoolExecutor(8) as pool:
        out = list(pool.map(run, [(b, s) for b in (True, False) for s in SEEDS]))
    for name, color, runs in [("with baseline", "#257de0", out[:5]), ("no baseline", "#c2571a", out[5:])]:
        curves = np.array([np.reshape(scores, (-1, BLOCK)).mean(axis=1) for _, _, scores in runs])
        print(f"{name}: greedy {[round(float(g)) for g, _, _ in runs]}, "
              f"sampling {[round(float(s)) for _, s, _ in runs]}, "
              f"steps played {[int(sum(scores)) for _, _, scores in runs]}")
        for c in curves:
            ax.plot(x, c, color=color, alpha=0.3, lw=1.3)
        ax.plot(x, curves.mean(axis=0), color=color, lw=3, label=name)
        ax.text(rf.EPISODES + 12, curves.mean(axis=0)[-1], name, color=INK, fontsize=12, va="center")
    ax.axhline(500, color=MUTED, lw=1, ls="--")
    ax.text(10, 507, "maximum: 500", color=MUTED, fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), frameon=False, fontsize=11)
    ax.set(xlim=(0, rf.EPISODES), ylim=(0, 540))
    ax.set_xlabel("episodes played", fontsize=12)
    ax.set_ylabel("score: steps the pole stayed up", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    fig.text(0.08, 0.92, "REINFORCE needs a baseline", fontsize=19, weight="bold", color=INK)
    fig.text(0.08, 0.865, "Thick line = average of 5 runs. Thin lines = each run (a different random seed).",
             fontsize=12, color=MUTED)
    fig.savefig(HERE / "1_reinforce_baseline.png", dpi=140)
