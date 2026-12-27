"""One GIF per change: the whole A -> B -> A story of one agent, beside a fresh agent in B.

Run:  python make_gifs.py     (retrains one seed the first time, about 6 minutes)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
STAGE4 = HERE.parents[1] / "stage4"
sys.path.insert(0, str(STAGE4))
from changes import make_env, ppo, score
from step2_a_b_a import SEEDS, Agent, after_a, learn_a

# (game, change, seed, file name)
STORIES = [("HalfCheetah", "joints 2x weaker", 10, "3_halfcheetah_weaker_joints"),
           ("HalfCheetah", "reward for running backwards", 10, "4_halfcheetah_backwards"),
           ("HalfCheetah", "state numbers reordered", 10, "5_halfcheetah_reordered"),
           ("CartPole", "buttons swapped", 11, "6_cartpole_buttons_swapped"),
           ("CartPole", "state numbers reordered", 10, "7_cartpole_reordered")]
SNAPS = STAGE4 / "snapshots"
INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#c2571a"
font = {n: ImageFont.load_default(size=n) for n in (15, 17, 22)}


def weights(agent):
    return {k: v.clone() for k, v in agent.actor.state_dict().items()}


def branch(job):
    """Continue from the end of A (trained) or start new (fresh); keep the weights at each point."""
    kind, change, seed, (agent, _, dice) = job
    if kind == "fresh":
        agent = Agent(agent.game, seed)
        out = {"fresh start": weights(agent)}
        agent.learn(change, [])
        return {**out, "fresh end": weights(agent)}
    import copy
    agent = copy.deepcopy(agent)
    torch.set_rng_state(dice)
    out = {"A end": weights(agent)}
    agent.learn(change, [])
    out["B end"] = weights(agent)
    agent.learn("normal", [])
    return {**out, "A again end": weights(agent)}


def train_snapshots():
    todo = [s for s in STORIES if not (SNAPS / f"{s[3]}.pt").exists()]
    if not todo:
        return
    SNAPS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(12) as pool:
        starts = sorted({(g, seed) for g, _, seed, _ in todo})
        A = dict(zip(starts, pool.map(learn_a, starts)))
        jobs = [(kind, c, seed, A[g, seed]) for g, c, seed, _ in todo for kind in ("trained", "fresh")]
        parts = list(pool.map(branch, jobs))
    for i, story in enumerate(todo):
        torch.save({**parts[2 * i], **parts[2 * i + 1]}, SNAPS / f"{story[3]}.pt")


def clip(actor, game, change, n_frames=32):
    """A short film of the agent, with the distance (robot) or the fall count (pole)."""
    extra = {"camera_name": "track"} if game == "HalfCheetah" else {}
    env = make_env(game, change, render_mode="rgb_array", **extra)
    every, frames, falls, t = (2 if game == "HalfCheetah" else 4), [], 0, 0
    s, _ = env.reset(seed=10_000)
    while len(frames) < n_frames:
        if t % every == 0:
            note = f"distance {env.unwrapped.data.qpos[0]:+.1f} m" if game == "HalfCheetah" else f"falls: {falls}"
            frames.append((Image.fromarray(env.render()).resize((400, 400 if game == "HalfCheetah" else 267)), note))
        s, _, terminated, truncated, _ = env.step(ppo.best_move(actor, s))
        t += 1
        if terminated or truncated:
            falls += terminated
            s, _ = env.reset()
    env.close()
    return frames


def chart(game, change, r):
    """The score curves of this seed; returns the picture and a function from step to x pixel."""
    x = np.array(r["phases"][0]["step"]) / 1000
    L = x[-1]
    fig, ax = plt.subplots(figsize=(9, 2.1), dpi=100)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.2)
    ax.axvspan(L, 2 * L, color="#f1f1f1")
    for i, c in enumerate(["normal", change, "normal"]):
        ax.plot(x + i * L, r["phases"][i][c], color=BLUE, lw=2.5)
        ax.text((i + 0.5) * L, 1.02, ["A: normal game", f"B: {change}", "A again"][i], ha="center",
                transform=ax.get_xaxis_transform(), fontsize=10.5, color=INK)
    ax.plot(x + L, r["fresh"][change], color=ORANGE, lw=2.5)
    ax.set_xlim(0, 3 * L)
    ax.set_ylabel("score", fontsize=9)
    ax.set_xlabel("training steps (thousands)", fontsize=9, labelpad=1)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    px = lambda step: float(ax.transData.transform((step, 0))[0])
    marks = [px(v * L) for v in (1, 1, 2, 2, 3)]
    box = ax.get_window_extent()
    plt.close(fig)
    return img, marks, (img.height - box.y1, img.height - box.y0)


def make_gif(story):
    game, change, seed, name = story
    snaps = torch.load(SNAPS / f"{name}.pt")
    runs = json.loads((STAGE4 / f"step2_results_{game.lower()}.json").read_text())[change]
    r = runs[seed - SEEDS[0]]

    def actor(key):
        a = ppo.make_networks(game)[0]
        a.load_state_dict(snaps[key])
        return a

    # the retrained agents must be the same ones as in the experiment
    n = 5 if game == "CartPole" else 3
    for key, c, expected in [("A end", "normal", r["phases"][0]["normal"][-1]), ("B end", change, r["phases"][1][change][-1]),
                             ("A again end", "normal", r["phases"][2]["normal"][-1]), ("fresh end", change, r["fresh"][change][-1])]:
        assert abs(score(actor(key), game, c, n) - expected) < 1e-6 * max(1, abs(expected)), (name, key)

    B, A2 = r["phases"][1][change], r["phases"][2]["normal"]
    scenes = [("1. A: after learning", "A end", "normal", r["phases"][0]["normal"][-1], None, None),
              ("2. B: the game has just changed", "A end", change, B[0], "fresh start", r["fresh"][change][0]),
              ("3. B: after learning B", "B end", change, B[-1], "fresh end", r["fresh"][change][-1]),
              ("4. A again: right after B", "B end", "normal", A2[0], None, None),
              ("5. A again: after relearning", "A again end", "normal", A2[-1], None, None)]
    graph, marks, (y0, y1) = chart(game, change, r)
    h = 400 if game == "HalfCheetah" else 267
    images = []
    for k, (title, key, c, points, fresh_key, fresh_points) in enumerate(scenes):
        left = clip(actor(key), game, c)
        right = clip(actor(fresh_key), game, c) if fresh_key else [None] * len(left)
        for a, b in zip(left, right):
            img = Image.new("RGB", (900, h + 100 + graph.height), "white")
            pen = ImageDraw.Draw(img)
            pen.text((20, 8), title, fill=INK, font=font[22])
            for x, side, who, color, p in [(25, a, "trained agent", BLUE, points), (475, b, "fresh agent", ORANGE, fresh_points)]:
                if side is None:
                    pen.rectangle([x, 72, x + 400, 72 + h], fill="#f7f7f7")
                    pen.text((x + 200, 72 + h / 2), "the fresh agent only plays B", fill=MUTED, font=font[17], anchor="mm")
                    continue
                img.paste(side[0], (x, 72))
                pen.rectangle([x, 47, x + 12, 59], fill=color)
                pen.text((x + 20, 43), f"{who}: score {p:.0f}", fill=INK, font=font[17])
                pen.text((x + 400, 45), side[1], fill=MUTED, font=font[15], anchor="ra")
            top = h + 92
            img.paste(graph, (0, top))
            m = marks[k]
            pen.line([(m, top + y0), (m, top + y1)], fill=INK, width=3)
            images.append(img)
    palette = images[len(images) // 3].quantize(96)
    images = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in images]
    path = HERE / f"{name}.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=100, loop=0)
    return f"saved {path.name}  {path.stat().st_size / 1e6:.1f} MB"


if __name__ == "__main__":
    train_snapshots()
    with ProcessPoolExecutor(5) as pool:
        for line in pool.map(make_gif, STORIES):
            print(line)
