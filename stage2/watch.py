"""Watch the agent balance the pole.

python watch.py         opens a window: untrained agent first, then the trained one
python watch.py --gif   saves both side by side in visualizations/stage2/
"""
import sys
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from dqn import epsilon_greedy, make_network, train

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "cartpole_dqn.pt"


def load_trained():
    """Use the saved weights; train and save them the first time."""
    net = make_network(4, 2)
    if not WEIGHTS.exists():
        print("training once, about 25 seconds...")
        torch.save(train()[0].state_dict(), WEIGHTS)
    net.load_state_dict(torch.load(WEIGHTS))
    return net


def play(net, episodes, render_mode, max_frames=None):
    """Play without exploration. Returns the frames when render_mode is rgb_array."""
    env = gym.make("CartPole-v1", render_mode=render_mode)     # this line turns drawing on
    rng, frames = np.random.default_rng(0), []
    for ep in range(episodes):
        s, done, total = env.reset(seed=ep)[0], False, 0
        while not done:
            if render_mode == "rgb_array":
                frames.append(env.render())
                if len(frames) == max_frames:
                    env.close()
                    return frames
            s, r, terminated, truncated, _ = env.step(epsilon_greedy(net, s, 0.0, rng))
            total, done = total + r, terminated or truncated
        print(f"  episode {ep + 1}: {total:.0f} steps")
    env.close()
    return frames


def save_gif(untrained, trained):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=26)
    sides = [play(net, 100, "rgb_array", max_frames=500) for net in (untrained, trained)]
    images = []
    for left, right in list(zip(*sides))[::2]:                 # every 2nd frame at 25 fps
        img = Image.fromarray(np.hstack([left, right]))
        pen = ImageDraw.Draw(img)
        pen.line([(600, 0), (600, 400)], fill="#c4c4c4", width=2)
        pen.text((20, 15), "untrained (keeps restarting)", fill="black", font=font)
        pen.text((620, 15), "trained", fill="black", font=font)
        images.append(img.resize((900, 300)))
    path = HERE.parent / "visualizations" / "stage2" / "3_before_and_after.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=40, loop=0)
    print("saved", path)


if __name__ == "__main__":
    torch.manual_seed(0)
    untrained, trained = make_network(4, 2), load_trained()
    if "--gif" in sys.argv:
        save_gif(untrained, trained)
    else:
        print("untrained:")
        play(untrained, 5, "human")
        print("trained:")
        play(trained, 2, "human")
