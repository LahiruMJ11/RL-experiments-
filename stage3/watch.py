"""Watch the REINFORCE agent balance the pole.

python watch.py         opens a window: untrained agent first, then the trained one
python watch.py --gif   saves both side by side, with the action probabilities
"""
import sys
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from reinforce import choose_action, make_policy, play_episode, train

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "cartpole_reinforce.pt"


def load_trained():
    """Use the saved weights; train and save them the first time."""
    policy = make_policy(4, 2)
    if not WEIGHTS.exists():
        print("training once, less than a minute...")
        torch.save(train()[0].state_dict(), WEIGHTS)
    policy.load_state_dict(torch.load(WEIGHTS))
    return policy


def watch(policy, episodes):
    env, rng = gym.make("CartPole-v1", render_mode="human"), np.random.default_rng(0)
    for ep in range(episodes):
        rewards = play_episode(env, policy, rng, greedy=True, seed=ep)[2]
        print(f"  episode {ep + 1}: {sum(rewards):.0f} steps")
    env.close()


def record(policy, n_frames=500):
    """Pictures of the game, with P(left) and P(right) at each one."""
    env, rng, out, ep = gym.make("CartPole-v1", render_mode="rgb_array"), np.random.default_rng(0), [], 0
    while len(out) < n_frames:
        s, done = env.reset(seed=ep)[0], False
        while not done and len(out) < n_frames:
            with torch.no_grad():
                probs = torch.softmax(policy(torch.from_numpy(s)), dim=0).numpy()
            out.append((env.render(), probs))
            s, _, terminated, truncated, _ = env.step(choose_action(policy, s, rng, greedy=True))
            done = terminated or truncated
        ep += 1
    env.close()
    return out


def save_gif(untrained, trained):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=24)
    images = []
    for pair in list(zip(record(untrained), record(trained)))[::2]:     # every 2nd frame, 25 fps
        img = Image.new("RGB", (1200, 480), "white")
        pen = ImageDraw.Draw(img)
        for i, (frame, probs) in enumerate(pair):
            x = i * 600
            img.paste(Image.fromarray(frame), (x, 0))
            pen.text((x + 20, 15), ["untrained (keeps restarting)", "trained with REINFORCE"][i], fill="black", font=font)
            for j, word in enumerate(["left", "right"]):
                y = 395 + j * 38
                pen.text((x + 40, y), word, fill="black", font=font)
                pen.rectangle([x + 120, y + 3, x + 480, y + 27], fill="#ececec")
                pen.rectangle([x + 120, y + 3, x + 120 + 360 * float(probs[j]), y + 27], fill="#257de0")
                pen.text((x + 495, y), f"{probs[j]:.0%}", fill="black", font=font)
        pen.line([(600, 0), (600, 480)], fill="#c4c4c4", width=2)
        images.append(img.resize((900, 360)))
    path = HERE.parent / "visualizations" / "stage3" / "2_reinforce_before_and_after.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=40, loop=0)
    print("saved", path)


if __name__ == "__main__":
    torch.manual_seed(0)
    untrained, trained = make_policy(4, 2), load_trained()
    if "--gif" in sys.argv:
        save_gif(untrained, trained)
    else:
        print("untrained:")
        watch(untrained, 5)
        print("trained:")
        watch(trained, 2)
