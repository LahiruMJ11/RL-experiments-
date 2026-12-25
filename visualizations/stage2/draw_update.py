"""Draws one real DQN update (seed 0, step 3300).  Run:  python draw_update.py"""
import copy
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage2"))
import dqn

STEP, ROWS = 3300, 4
INK, MUTED, BLUE, RED, GREEN = "#191919", "#666666", "#257de0", "#dc3c3d", "#1b7f4b"
cap, real_update = {}, dqn.update


def spy(net, frozen, optimizer, batch):
    """The normal update, keeping a copy of the networks around it."""
    cap.update(before=copy.deepcopy(net), frozen=copy.deepcopy(frozen), batch=batch, after=net)
    real_update(net, frozen, optimizer, batch)


dqn.update = spy
dqn.train(steps=STEP)
s, a, r, s2, term = cap["batch"]
with torch.no_grad():
    q0, q1, qf = (cap[k](x).numpy() for k, x in (("before", s), ("after", s), ("frozen", s2)))
s, a, r, term = (x.numpy() for x in (s, a, r, term))
k = np.arange(len(a))
target = r + dqn.GAMMA * qf.max(1) * (1 - term)
old, new = q0[k, a], q1[k, a]
err = target - old
right_way = int(((new - old) * err > 0).sum())
print("loss before", (err ** 2).mean(), "after", ((target - new) ** 2).mean(), "right way", right_way)

fig = plt.figure(figsize=(19, 12.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 38), ylim=(0, 24.8))
ax.axis("off")


def text(x, y, t, size=13, color=INK, ha="center", **kw):
    ax.text(x, y, t, fontsize=size, color=color, ha=ha, va="center", **kw)


text(1, 23.7, "One real DQN update", 23, ha="left", weight="bold")
text(1, 22.8, f"Training step {STEP}. The batch holds 64 random memories; these are the first {ROWS}. "
     "Outlined = the number that is used.", 14, MUTED, ha="left")
for x, head, sub in [(3.3, "state s", "pole and cart"), (8.0, "memory", "move, reward"),
                     (13.4, "main network", "Q(s): left, right"), (19.4, "frozen network", "Q(s_next): left, right"),
                     (25.0, "target", "r + 0.99 × best"), (29.4, "error", "target − old"),
                     (34.3, "after the update", "old  →  new")]:
    text(x, 21.3, head, 15, weight="bold")
    text(x, 20.6, sub, 11.5, MUTED)


def pair(cx, y, q, used, dim=False):
    for j in range(2):
        x = cx - 2.1 + j * 2.1
        ax.add_patch(plt.Rectangle((x + .05, y - .6), 2, 1.2, facecolor="#f3f3f3" if dim else "#dceafc"))
        text(x + 1.05, y, f"{q[j]:.3f}", 13, MUTED if dim else INK, weight="bold" if j == used else "normal")
    if used is not None:
        ax.add_patch(plt.Rectangle((cx - 2.1 + used * 2.1 + .05, y - .6), 2, 1.2, fill=False, ec=INK, lw=2.2))


for i in range(ROWS):
    y = 18.4 - i * 3.0
    if i % 2 == 0:
        ax.add_patch(plt.Rectangle((0.6, y - 1.45), 36.8, 2.9, facecolor="#fafafa", zorder=0))
    ang = s[i, 2]
    ax.plot([1.6, 5.0], [y - .95] * 2, color="#c4c4c4", lw=2)
    ax.add_patch(plt.Rectangle((2.7, y - .9), 1.2, .45, facecolor=INK))
    ax.plot([3.3, 3.3 + 1.75 * np.sin(ang)], [y - .45, y - .45 + 1.75 * np.cos(ang)], color="#c98a4b", lw=7,
            solid_capstyle="round")
    text(1.2, y + .7, str(i + 1), 15, weight="bold")
    text(8.0, y + .35, "→ right" if a[i] else "← left", 14)
    text(8.0, y - .4, "r = 1, pole FELL" if term[i] else "r = 1", 12.5, RED if term[i] else MUTED)
    pair(13.4, y, q0[i], a[i])
    pair(19.4, y, qf[i], None if term[i] else int(qf[i].argmax()), dim=bool(term[i]))
    if term[i]:
        text(19.4, y - 1.0, "not used: no future", 11, RED)
    text(25.0, y, f"{target[i]:.3f}", 16, weight="bold")
    text(29.4, y, f"{err[i]:+.3f}".replace("-", "−"), 16, weight="bold")
    good = (new[i] - old[i]) * err[i] > 0
    text(34.3, y + .3, f"{old[i]:.3f}  →  {new[i]:.3f}", 14, weight="bold")
    text(34.3, y - .45, "towards the target" if good else "away from the target", 12, GREEN if good else RED)

ax.plot([1, 37], [7.4, 7.4], color="#c4c4c4", lw=1)
loss0, loss1 = (err ** 2).mean(), ((target - new) ** 2).mean()
text(1, 6.5, "Row 1:", 14, ha="left", weight="bold")
text(4, 6.5, f"target = 1 + 0.99 × {qf[0].max():.3f} = {target[0]:.3f}      "
     f"error = {target[0]:.3f} − {old[0]:.3f} = {err[0]:.3f}".replace("= -", "= −"), 14, ha="left")
f = int(np.flatnonzero(term[:ROWS])[0])
text(1, 5.5, f"Row {f + 1}:", 14, ha="left", weight="bold")
text(4, 5.5, f"target = 1 (the pole fell)      error = 1 − {old[f]:.3f} = {err[f]:.3f}".replace("= -", "= −"), 14, ha="left")
text(1, 4.1, "All 64:", 14, ha="left", weight="bold")
text(4, 4.1, f"loss = average of error²  =  {loss0:.4f}  before the update,  {loss1:.4f}  after it", 14, ha="left")
text(1, 2.7, f"One update changes all the shared weights at once. Only {right_way} of the 64 answers moved towards their "
     "own target,\nbut the loss, which counts big errors most, still went down.", 14, MUTED, ha="left", linespacing=1.6)
fig.savefig(HERE / "2_one_dqn_update.png", dpi=130)
