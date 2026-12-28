"""GIF of the final exam with fallen robots helped up in training: what can each agent do 50,000 steps after an old task comes back?

Run:  python make_gif.py [seed]     (lives one seed again the first time, about 7 minutes)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
STAGE7 = HERE.parents[1] / "stage7"
sys.path.insert(0, str(STAGE7))
import step2_exam_helped_up as helped
import step4_final_exam as exam
import step2_a_b_a
from changes import make_env, ppo, score

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 58        # the default is the run closest to the average
SNAPS = STAGE7 / "snapshots_gif.pt"
NAMES = {"plain": "plain PPO", "no memory": "no memory", "complete": "complete agent"}
TASKS = {4: "run backward", 5: "run forward", 6: "forward, state numbers reordered", 7: "forward, weaker joints"}
INK, MUTED = "#191919", "#666666"
COLORS = {"plain": "#666666", "no memory": "#c2571a", "complete": "#257de0"}
FRAMES, W = 30, 300
font = {n: ImageFont.load_default(size=n) for n in (14, 17, 22)}


def live(kind):
    """Live the whole exam again and keep the actor at every test."""
    actors, test = [], step2_a_b_a.score

    def test_and_keep(actor, *args, **kw):
        actors.append({k: v.clone() for k, v in actor.state_dict().items()})
        return test(actor, *args, **kw)

    step2_a_b_a.score = test_and_keep
    helped.run((kind, SEED, 0))
    return {p: actors[11 * p + 1] for p in TASKS}           # 11 tests per task; the second is after 50,000 steps


def clip(job):
    weights, game = job
    actor = ppo.make_networks(exam.GAME)[0]
    actor.load_state_dict(weights)
    points = score(actor, exam.GAME, game, 3)
    env = make_env(exam.GAME, game, render_mode="rgb_array", camera_name="track", width=400, height=400)
    s, _ = env.reset(seed=10_000)
    film = []
    for t in range(2 * FRAMES):
        if t % 2 == 0:                                      # 0.1 seconds per picture: real speed
            film.append((Image.fromarray(env.render()).crop((0, 90, 400, 370)).resize((W, 210)), env.unwrapped.data.qpos[0]))
        s, *_ = env.step(ppo.best_move(actor, s))
    env.close()
    return points, film


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        if not SNAPS.exists():
            torch.save(dict(zip(NAMES, pool.map(live, NAMES))), SNAPS)
        snaps = torch.load(SNAPS)
        jobs = [(k, p) for k in NAMES for p in TASKS]
        clips = dict(zip(jobs, pool.map(clip, [(snaps[k][p], exam.PHASES[p]) for k, p in jobs])))
    saved = json.loads((STAGE7 / "step2_results.json").read_text())
    for (k, p), (points, _) in clips.items():               # the same agents as in the exam
        expected = saved[k]["lives"][SEED - helped.SEEDS[0]][p][exam.PHASES[p]][1]
        assert abs(points - expected) < 1e-6 * max(1, abs(expected)), (k, p, points, expected)

    images = []
    for p, task in TASKS.items():
        for t in range(FRAMES):
            img = Image.new("RGB", (3 * W + 60, 325), "white")
            pen = ImageDraw.Draw(img)
            pen.text((15, 8), f"An old task returns: {task}", fill=INK, font=font[22])
            pen.text((15, 38), "50,000 training steps after the change", fill=MUTED, font=font[14])
            for i, k in enumerate(NAMES):
                x, (points, film) = 15 + (W + 15) * i, clips[k, p]
                pen.rectangle([x, 66, x + 12, 78], fill=COLORS[k])
                pen.text((x + 19, 61), f"{NAMES[k]}: score {points:.0f}", fill=INK, font=font[17])
                img.paste(film[t][0], (x, 88))
                pen.text((x, 302), f"distance {film[t][1]:+.1f} m", fill=MUTED, font=font[14])
            images.append(img)
    few = images[FRAMES].quantize(93).getpalette()[:93 * 3]  # 93 colors of the film + the three label colors
    palette = Image.new("P", (1, 1))
    palette.putpalette(few + [int(c[i:i + 2], 16) for c in COLORS.values() for i in (1, 3, 5)])
    images = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in images]
    path = HERE / "2_final_exam.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=100, loop=0)
    print(f"saved {path.name}  {path.stat().st_size / 1e6:.1f} MB", {j: round(c[0]) for j, c in clips.items()})
