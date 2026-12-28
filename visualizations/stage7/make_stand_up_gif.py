"""GIF: the robot starts on its back. One network that learned everything, beside two separate skills.

Run after stage7/step5_stand_up.py:  python make_stand_up_gif.py
"""
import json
import sys
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
STAGE7 = HERE.parents[1] / "stage7"
sys.path.insert(0, str(STAGE7))
from step5_stand_up import SEEDS, actor, lie_down, ppo

HOW, FRAMES = "sin + cos", 80
W = torch.load(STAGE7 / "step5_skills.pt")
scores = [r[2] for r in json.loads((STAGE7 / "step5_results.json").read_text())["two skills, sin + cos"]]
SEED = SEEDS[int(np.argmin(np.abs(np.array(scores) - np.mean(scores))))]    # the run closest to the average
font = {n: ImageFont.load_default(size=n) for n in (15, 18, 22)}


def film(runner, helper):
    env = gym.make(ppo.GAMES[HOW]["id"], render_mode="rgb_array", camera_name="track", width=400, height=400)
    env.reset(seed=10_000)
    s, helping, out = lie_down(env), False, []
    for t in range(2 * FRAMES):
        tilt = np.cos(env.unwrapped.data.qpos[2])
        helping = helper is not None and (tilt < 0 or (helping and tilt < 0.8))
        if t % 2 == 0:                                      # 0.1 seconds per picture: real speed
            skill = "" if helper is None else "stand-up skill" if helping else "running skill"
            out.append((Image.fromarray(env.render()).crop((0, 60, 400, 370)), skill, env.unwrapped.data.qpos[0]))
        s, *_ = env.step(ppo.best_move(helper if helping else runner, s))
    return out


if __name__ == "__main__":
    left = film(actor(HOW, W[HOW, "both", SEED]), None)
    right = film(actor(HOW, W[HOW, "run", SEED]), actor(HOW, W[HOW, "stand up", SEED]))
    images = []
    for t, pair in enumerate(zip(left, right)):
        img = Image.new("RGB", (845, 420), "white")
        pen = ImageDraw.Draw(img)
        pen.text((15, 8), f"The robot starts on its back        {t / 10:.1f} seconds", fill="#191919", font=font[22])
        for i, (name, (picture, skill, x)) in enumerate(zip(("one network for everything", "two skills"), pair)):
            left_edge = 15 + 415 * i
            pen.text((left_edge, 46), name + (f": {skill}" if skill else ""), fill="#191919", font=font[18])
            img.paste(picture, (left_edge, 74))
            pen.text((left_edge, 392), f"distance {x:+.1f} m", fill="#666666", font=font[15])
        images.append(img)
    palette = images[40].quantize(96)
    images = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in images]
    path = HERE / "3_stand_up.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=100, loop=0)
    print(f"saved {path.name}  {path.stat().st_size / 1e6:.1f} MB, seed {SEED}")
