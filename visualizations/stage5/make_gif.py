"""GIF: the same game changes for a plain agent and for one that repairs itself.

Run:  python make_gif.py     (retrains one seed the first time, about 5 minutes)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1] / "stage5"
sys.path.insert(0, str(STAGE5))
import step1_reset_parts                                    # puts stage4 on the path
import step4_many_changes as step4
import step5_detect_and_act as step5
from changes import make_env, ppo, score

SEED = 12                                                   # the run closest to the average of the five
SNAPS = STAGE5 / "snapshots_gif.pt"
NAMES = {"plain": "plain PPO", "repair": "PPO that repairs itself"}
INK, MUTED, COLORS = "#191919", "#666666", {"plain": "#257de0", "repair": "#c4388a"}
font = {n: ImageFont.load_default(size=n) for n in (15, 18, 24)}


def train(kind):
    """Live the whole life again and keep the actor at the end of every phase."""
    actors, learn = [], step4.learn

    def learn_and_keep(agent, game):
        curve = learn(agent, game)
        actors.append({k: v.clone() for k, v in agent.actor.state_dict().items()})
        return curve

    step4.learn = learn_and_keep
    if kind == "plain":
        step4.run(("plain", 0, SEED, 6))
    else:
        step5.run(("detect", True, True, SEED))
    return actors


def clip(job):
    weights, game, frames = job
    actor = ppo.make_networks(step4.GAME)[0]
    actor.load_state_dict(weights)
    points = score(actor, step4.GAME, game, 3)
    env = make_env(step4.GAME, game, render_mode="rgb_array", camera_name="track", width=400, height=400)
    s, _ = env.reset(seed=10_000)
    film = []
    for t in range(2 * frames):
        if t % 2 == 0:                                      # 0.1 seconds per picture: real speed
            film.append((Image.fromarray(env.render()).crop((0, 90, 400, 370)), env.unwrapped.data.qpos[0]))
        s, *_ = env.step(ppo.best_move(actor, s))
    env.close()
    return points, film


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        if not SNAPS.exists():
            torch.save(dict(zip(NAMES, pool.map(train, NAMES))), SNAPS)
        snaps = torch.load(SNAPS)
        jobs = [(k, p) for k in NAMES for p in range(6)]
        clips = dict(zip(jobs, pool.map(clip, [(snaps[k][p], step4.PHASES[p], 24) for k, p in jobs])))

    saved = {"plain": json.loads((STAGE5 / "step4_results.json").read_text())["lives"]["plain"],
             "repair": json.loads((STAGE5 / "step5_results.json").read_text())["detect + explore"]["lives"]}
    for (k, p), (points, _) in clips.items():               # the same agents as in the experiment
        expected = saved[k][SEED - step4.SEEDS[0]][p][step4.PHASES[p]][-1]
        assert abs(points - expected) < 1e-6 * max(1, abs(expected)), (k, p, points, expected)

    images = []
    for p in range(6):
        for t in range(24):
            img = Image.new("RGB", (840, 400), "white")
            pen = ImageDraw.Draw(img)
            pen.text((15, 8), f"Task {p + 1} of 6: run {['forward', 'backward'][p % 2]}", fill=INK, font=font[24])
            for i, k in enumerate(NAMES):
                x, (points, film) = 15 + 415 * i, clips[k, p]
                pen.rectangle([x, 56, x + 13, 69], fill=COLORS[k])
                pen.text((x + 21, 51), f"{NAMES[k]}: score {points:.0f}", fill=INK, font=font[18])
                img.paste(film[t][0], (x, 82))
                pen.text((x, 370), f"distance {film[t][1]:+.1f} m", fill=MUTED, font=font[15])
            images.append(img)
    few = images[30].quantize(94).getpalette()[:94 * 3]      # 94 colors of the film + the two label colors
    palette = Image.new("P", (1, 1))
    palette.putpalette(few + [int(c[i:i + 2], 16) for c in COLORS.values() for i in (1, 3, 5)])
    images = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in images]
    path = HERE / "9_before_and_after.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=100, loop=0)
    print(f"saved {path.name}  {path.stat().st_size / 1e6:.1f} MB", {j: round(c[0]) for j, c in clips.items()})
