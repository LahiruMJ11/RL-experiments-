"""DQN, REINFORCE and PPO on CartPole, 5 new seeds each.  Run:  python draw_compare.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parents[1] / "stage2"), str(HERE.parents[1] / "stage3")]
import dqn
import ppo
import reinforce

SEEDS, LIMIT, WINDOW = [5, 6, 7, 8, 9], 100_000, 10_000
INK, MUTED = "#191919", "#666666"
COLORS = {"PPO": "#257de0", "DQN": "#c2571a", "REINFORCE": "#1b8a5a"}


def run(job):
    """Final score, and (step, score) for every game played while training."""
    name, seed = job
    if name == "PPO":
        actor, scores = ppo.train(seed=seed)
        return ppo.evaluate(actor), scores
    if name == "DQN":
        net, scores = dqn.train(seed=seed)
        return dqn.evaluate(net), scores
    policy, scores = reinforce.train(seed=seed)
    return reinforce.evaluate(policy, greedy=True), list(zip(np.cumsum(scores), scores))


if __name__ == "__main__":
    jobs = [(name, seed) for name in COLORS for seed in SEEDS]
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(run, jobs))
    x = np.arange(WINDOW, LIMIT + 1, WINDOW)
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    fig.subplots_adjust(left=0.08, right=0.86, top=0.80, bottom=0.12)
    for n, (name, color) in enumerate(COLORS.items()):
        mine = results[n * len(SEEDS):(n + 1) * len(SEEDS)]
        curves = np.array([[np.mean([y for t, y in scores if b - WINDOW < t <= b]) for b in x]
                           for _, scores in mine])
        print(f"{name}: final {[round(float(f)) for f, _ in mine]}, by step {curves.mean(0).round().astype(int)}")
        for c in curves:
            ax.plot(x / 1000, c, color=color, alpha=0.25, lw=1.2)
        ax.plot(x / 1000, curves.mean(0), color=color, lw=3, label=name)
        ax.text(101, curves.mean(0)[-1], name, color=INK, fontsize=12, va="center")
    ax.axhline(500, color=MUTED, lw=1, ls="--")
    ax.text(10.5, 507, "maximum: 500", color=MUTED, fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93), frameon=False, fontsize=11)
    ax.set(xlim=(10, 100), ylim=(0, 540))
    ax.set_xlabel("game steps played (thousands)", fontsize=12)
    ax.set_ylabel("score: steps the pole stayed up", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    fig.text(0.08, 0.92, "Same game, same number of steps: PPO learns fastest", fontsize=19, weight="bold", color=INK)
    fig.text(0.08, 0.865, "Thick line = average of 5 runs. Thin lines = each run (a different random seed).",
             fontsize=12, color=MUTED)
    fig.savefig(HERE / "3_three_agents.png", dpi=140)
