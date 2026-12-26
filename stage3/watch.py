"""Watch an agent play: untrained first, then trained.

python watch.py ppo                      PPO on CartPole, in a window
python watch.py ppo LunarLander          PPO on another game: Acrobot, Pendulum,
                                         Hopper or HalfCheetah
python watch.py reinforce                REINFORCE on CartPole
python watch.py ppo LunarLander --gif    saves both side by side, with the moves it chooses
"""
import sys
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
import ppo
import reinforce

HERE = Path(__file__).resolve().parent
GIFS = {("reinforce", "CartPole"): "2_reinforce_before_and_after.gif",
        ("ppo", "CartPole"): "4_ppo_before_and_after.gif",
        ("ppo", "Acrobot"): "5_ppo_acrobot.gif",
        ("ppo", "LunarLander"): "6_ppo_lunarlander.gif",
        ("ppo", "Pendulum"): "7_ppo_pendulum.gif",
        ("ppo", "Hopper"): "8_ppo_hopper.gif",
        ("ppo", "HalfCheetah"): "9_ppo_halfcheetah.gif"}
MOVES = {"CartPole": ["left", "right"],
         "Acrobot": ["turn one way", "nothing", "turn other way"],
         "LunarLander": ["nothing", "left engine", "main engine", "right engine"],
         "Pendulum": ["push"],
         "Hopper": ["thigh", "leg", "foot"],
         "HalfCheetah": ["back thigh", "back shin", "back foot", "front thigh", "front shin", "front foot"]}
# GIF: (steps to record, keep every n-th picture, milliseconds per picture)
TIMING = {"CartPole": (500, 2, 40), "Acrobot": (900, 4, 40), "LunarLander": (900, 4, 40),
          "Pendulum": (400, 2, 100), "Hopper": (800, 8, 60), "HalfCheetah": (160, 2, 100)}


def make_untrained(name, game):
    return reinforce.make_policy(4, 2) if name == "reinforce" else ppo.make_networks(game)[0]


def load_trained(name, game):
    """Use the saved weights; train and save them the first time."""
    policy, weights = make_untrained(name, game), HERE / f"{game.lower()}_{name}.pt"
    if not weights.exists():
        print("training once, up to two minutes...")
        trained = reinforce.train()[0] if name == "reinforce" else ppo.train(game=game)[0]
        torch.save(trained.state_dict(), weights)
    policy.load_state_dict(torch.load(weights))
    return policy


def make_env(game, render_mode, max_steps=None):
    extra = {}
    if game in ("Hopper", "HalfCheetah"):                       # the camera follows the robot
        if render_mode == "human":
            extra["default_camera_config"] = dict(type=1, trackbodyid=1, distance=4.0, elevation=-15.0)
        else:
            extra["camera_name"] = "track"
    return gym.make(ppo.GAMES[game]["id"], render_mode=render_mode, max_episode_steps=max_steps, **extra)


def watch(policy, game, episodes, max_steps=None):
    env = make_env(game, "human", max_steps)
    for ep in range(episodes):
        s, done, score, steps = env.reset(seed=ep)[0], False, 0.0, 0
        while not done:
            s, r, terminated, truncated, _ = env.step(ppo.best_move(policy, s))
            score, steps, done = score + r, steps + 1, terminated or truncated
        print(f"  episode {ep + 1}: score {score:.0f} in {steps} steps")
    env.close()


def record(policy, game="CartPole", n_frames=500):
    """Pictures of the game, with the numbers behind each move."""
    env, out, ep = make_env(game, "rgb_array"), [], 0
    while len(out) < n_frames:
        s, done = env.reset(seed=ep)[0], False
        while not done and len(out) < n_frames:
            with torch.no_grad():
                numbers = policy(torch.as_tensor(s, dtype=torch.float32))
            if isinstance(policy, ppo.ContinuousActor):
                numbers = numbers.clamp(-1, 1).numpy()              # push of every joint, -1..1
            else:
                numbers = torch.softmax(numbers, dim=0).numpy()     # probability of every button
            out.append((env.render(), numbers))
            s, _, terminated, truncated, _ = env.step(ppo.best_move(policy, s))
            done = terminated or truncated
        ep += 1
    env.close()
    return out


def save_gif(name, game, untrained, trained):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=24)
    n_frames, every, ms = TIMING[game]
    continuous = isinstance(trained, ppo.ContinuousActor)
    both = [record(p, game, n_frames) for p in (untrained, trained)]
    h, w = both[0][0][0].shape[:2]
    bar = 200 if game != "CartPole" else 120                    # where the bars start
    images = []
    for pair in list(zip(*both))[::every]:
        img = Image.new("RGB", (1200, h + 42 + 38 * len(MOVES[game])), "white")
        pen = ImageDraw.Draw(img)
        for i, (frame, numbers) in enumerate(pair):
            x = i * 600
            img.paste(Image.fromarray(frame), (x + (600 - w) // 2, 34))
            pen.text((x + 20, 3), ["untrained", f"trained with {name.upper()}"][i], fill="black", font=font)
            for j, word in enumerate(MOVES[game]):
                y = h + 40 + j * 38
                pen.text((x + 20, y), word, fill="black", font=font)
                pen.rectangle([x + bar, y + 3, x + 500, y + 27], fill="#ececec")
                v, zero = float(numbers[j]), x + bar
                full = 500 - bar
                if continuous:                                      # zero sits in the middle
                    zero, full = x + (bar + 500) / 2, full / 2
                pen.rectangle([min(zero, zero + full * v), y + 3, max(zero, zero + full * v), y + 27], fill="#257de0")
                pen.text((x + 515, y), f"{v:+.2f}" if continuous else f"{v:.0%}", fill="black", font=font)
        pen.line([(600, 0), (600, img.height)], fill="#c4c4c4", width=2)
        images.append(img.resize((900, img.height * 3 // 4)).quantize(64, dither=Image.Dither.NONE))
    path = HERE.parent / "visualizations" / "stage3" / GIFS[name, game]
    images[0].save(path, save_all=True, append_images=images[1:], duration=ms, loop=0)
    print("saved", path)
    if game != "CartPole":                                      # right half only, for the README
        half = [im.crop((452, 0, 900, im.height)) for im in images]
        path = path.parent / "trained" / f"{game.lower()}.gif"
        path.parent.mkdir(exist_ok=True)
        half[0].save(path, save_all=True, append_images=half[1:], duration=ms, loop=0)
        print("saved", path)


if __name__ == "__main__":
    words = [x for x in sys.argv[1:] if x != "--gif"] + ["CartPole"]
    name, game = words[0], words[1] if len(words) > 1 else ""
    if (name, game) not in GIFS:
        sys.exit("choose one of:\n" + "\n".join(f"  python watch.py {n} {g}" for n, g in GIFS))
    torch.manual_seed(0)
    untrained, trained = make_untrained(name, game), load_trained(name, game)
    if "--gif" in sys.argv:
        save_gif(name, game, untrained, trained)
    else:
        print("untrained:")
        watch(untrained, game, 2, max_steps=100)      # long enough to see it fail
        print("trained:")
        watch(trained, game, 3, max_steps=300 if game == "HalfCheetah" else None)
