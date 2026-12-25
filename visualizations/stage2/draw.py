"""Draws the Stage 2 learning curve from 5 training runs.  Run:  python draw.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage2"))
import dqn

SEEDS = [5, 6, 7, 8, 9]
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def run(seed):
    net, returns = dqn.train(seed=seed)
    return dqn.evaluate(net), returns


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        runs = list(pool.map(run, SEEDS))
    edges = np.arange(0, dqn.STEPS + 1, 5_000)
    curves = np.array([[np.mean([ret for step, ret in returns if a < step <= b])
                        for a, b in zip(edges[:-1], edges[1:])] for _, returns in runs])
    print("trained agents, no exploration:", [round(float(score)) for score, _ in runs])
    print("mean of 5 runs per 5,000 steps:", curves.mean(axis=0).round().astype(int))

    fig, ax = plt.subplots(figsize=(11, 6.2))
    fig.subplots_adjust(left=0.08, right=0.95, top=0.80, bottom=0.12)
    x = edges[1:] / 1000
    for c in curves:
        ax.plot(x, c, color=BLUE, alpha=0.3, lw=1.3)
    ax.plot(x, curves.mean(axis=0), color=BLUE, lw=3)
    ax.axhline(500, color=MUTED, lw=1, ls="--")
    ax.text(1, 507, "maximum: 500", color=MUTED, fontsize=11)
    ax.axvline(dqn.EPS_STEPS / 1000, color=MUTED, lw=1, ls=":")
    ax.text(dqn.EPS_STEPS / 1000 + 0.8, 12, "ε reaches 0.05", color=MUTED, fontsize=11)
    ax.set(xlim=(0, 100), ylim=(0, 540))
    ax.set_xlabel("training steps (thousands)", fontsize=12)
    ax.set_ylabel("return: steps the pole stayed up", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    fig.text(0.08, 0.92, "DQN learns to balance the pole", fontsize=19, weight="bold", color=INK)
    fig.text(0.08, 0.865, "Thick line = average of 5 runs. Thin lines = each run (a different random seed).",
             fontsize=12, color=MUTED)
    fig.savefig(HERE / "1_dqn_learning_curve.png", dpi=140)
