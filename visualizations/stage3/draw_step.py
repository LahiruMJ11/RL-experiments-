"""One real HalfCheetah step, before and after a PPO update.  Run:  python draw_step.py"""
import copy
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage3"))
import ppo

T, GAME = 150, 3                                    # which step of the batch, in which of the 8 games
JOINTS = ["back thigh", "back shin", "back foot", "front thigh", "front shin", "front foot"]
BLUE, ORANGE, INK, MUTED = "#257de0", "#c2571a", "#191919", "#666666"
cap, real_update = {}, ppo.update


def spy(actor, critic, optimizer, d, rng, g):
    cap.update(before=copy.deepcopy(actor), d={k: v.clone() for k, v in d.items()})
    real_update(actor, critic, optimizer, d, rng, g)
    cap["after"] = copy.deepcopy(actor)


ppo.update = spy
ppo.train(steps=100_352, seed=0, game="HalfCheetah")
d = cap["d"]
s, a = d["s"][T, GAME][None], d["a"][T, GAME]
with torch.no_grad():
    m0, m1 = (cap[k](s)[0].numpy() for k in ("before", "after"))
    s0, s1 = (cap[k].log_std.exp().numpy() for k in ("before", "after"))
a = a.numpy()


def log_height(x, mean, std):
    return -0.5 * ((x - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)


old, new = log_height(a, m0, s0), log_height(a, m1, s1)
assert abs(old.sum() - float(d["log_prob"][T, GAME])) < 1e-3       # same number PPO stored
print("joint         mean  spread   drew    sent |  log p old   new | new mean")
for j, name in enumerate(JOINTS):
    print(f"{name:12} {m0[j]:+.3f}  {s0[j]:.3f}  {a[j]:+.3f}  {np.clip(a[j], -1, 1):+.3f} |  {old[j]:+.3f}  {new[j]:+.3f} | {m1[j]:+.3f}")
print(f"sum {old.sum():.3f} -> {new.sum():.3f}, ratio {np.exp(new.sum() - old.sum()):.3f}")

fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
fig.subplots_adjust(left=0.04, right=0.98, top=0.785, bottom=0.08, hspace=0.42, wspace=0.10)
fig.text(0.04, 0.94, "One HalfCheetah step: a bell curve for every joint", fontsize=20, weight="bold", color=INK)
fig.text(0.04, 0.895, "Blue = the policy that played. Orange dashed = the same state after one PPO update. "
         "Black line = the push that was drawn.", fontsize=13, color=MUTED)
x = np.linspace(-2, 2, 400)
for j, ax in enumerate(axes.flat):
    y0, y1 = np.exp(log_height(x, m0[j], s0[j])), np.exp(log_height(x, m1[j], s1[j]))
    ax.axvspan(-2, -1, color="#f0f0f0")
    ax.axvspan(1, 2, color="#f0f0f0")
    ax.fill_between(x, y0, color=BLUE, alpha=0.15)
    ax.plot(x, y0, color=BLUE, lw=2.5, label="before the update")
    ax.plot(x, y1, color=ORANGE, lw=2, ls="--", label="after the update")
    ax.axvline(a[j], color=INK, lw=2, label="drawn push")
    ax.set_title(f"{JOINTS[j]}:  mean {m0[j]:+.2f},  drew {a[j]:+.2f}", fontsize=13, color=INK)
    ax.set(xlim=(-2, 2), ylim=(0, 1.65), yticks=[])
    ax.spines[["top", "right", "left"]].set_visible(False)
axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0, 1.29), ncol=3, frameon=False, fontsize=12)
fig.text(0.04, 0.02, "Horizontal axis: push. The grey zones are beyond the robot's limit, so a push drawn there is cut to -1 or +1.",
         fontsize=12, color=MUTED)
fig.savefig(HERE / "10_one_halfcheetah_step.png", dpi=130)
