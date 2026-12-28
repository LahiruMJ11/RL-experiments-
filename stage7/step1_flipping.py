"""Stage 7, step 1: the robot often lies on its back. How much does it cost, and can we prevent it?

New agents learn one task for 500,000 steps in three versions of the TRAINING game:
  as it is        nothing changes
  helped up       after 1 second upside down the episode ends, and the robot starts again on its feet
  no pay          while it is upside down, moving earns nothing, so it has a reason to stand up
Every agent is TESTED in the original game, without any help. Practice seeds 0-9.
Run:  python step1_flipping.py     (about 5 minutes)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage4"))
import step2_a_b_a
from changes import make_env, ppo

GAME, TASKS = "HalfCheetah", ["normal", "state numbers reordered"]
VERSIONS, SEEDS = ["as it is", "helped up", "no pay"], range(10)
ppo.GAMES[GAME]["steps"] = 500_000
step2_a_b_a.TESTS = 5
WAIT = 20                                                   # 20 steps = 1 second


def upside_down(env):
    """The real body angle from the simulator, like a tilt sensor. 0 = on its feet, pi = on its back."""
    return np.cos(env.unwrapped.data.qpos[2]) < 0


class Flip(gym.Wrapper):
    def __init__(self, env, version):
        super().__init__(env)
        self.version, self.count = version, 0

    def reset(self, **kw):
        self.count = 0
        return self.env.reset(**kw)

    def step(self, a):
        s, r, terminated, truncated, info = self.env.step(a)
        self.count = self.count + 1 if upside_down(self) else 0
        if self.version == "helped up" and self.count >= WAIT:
            terminated = True
        if self.version == "no pay" and self.count:
            r = min(r, 0.0)
        return s, r, terminated, truncated, info


def examine(actor, task, start_flipped=False, episodes=5):
    """Score, share of time upside down, and (if it starts on its back) how often it is on its feet at the end."""
    env, scores, down, up_at_end = make_env(GAME, task), [], [], []
    for ep in range(episodes):
        s, _ = env.reset(seed=10_000 + ep)
        if start_flipped:
            u = env.unwrapped
            q = u.data.qpos.copy()
            q[2] = np.pi
            u.set_state(q, u.data.qvel * 0)
            s = env.see(u._get_obs())
        total, d = 0.0, []
        for _ in range(1000):
            s, r, *_ = env.step(ppo.best_move(actor, s))
            total += r
            d.append(bool(upside_down(env)))
        scores.append(total), down.append(np.mean(d)), up_at_end.append(np.mean(d[-100:]) < 0.5)
    return float(np.mean(scores)), float(np.mean(down)), float(np.mean(up_at_end))


def run(job):
    version, task, seed = job
    step2_a_b_a.make_env = lambda game, change: Flip(make_env(game, change), version)     # only the training games
    agent = step2_a_b_a.Agent(GAME, seed)
    curve = agent.learn(task, [task])
    score, down, _ = examine(agent.actor, task)
    return {"curve": curve[task], "score": score, "down": down, "gets up": examine(agent.actor, task, True)[2]}


if __name__ == "__main__":
    jobs = [(v, t, s) for s in SEEDS for t in TASKS for v in VERSIONS]
    with ProcessPoolExecutor(13) as pool:
        out = list(pool.map(run, jobs))
    (HERE / "step1_results.json").write_text(json.dumps([dict(version=v, task=t, seed=s, **r) for (v, t, s), r in zip(jobs, out)]))
    for t in TASKS:
        print("\n" + t)
        for v in VERSIONS:
            r = [o for j, o in zip(jobs, out) if j[:2] == (v, t)]
            print(f"  {v:9} score {np.mean([x['score'] for x in r]):5.0f}   upside down {np.mean([x['down'] for x in r]):4.0%}"
                  f"   gets up from its back {np.mean([x['gets up'] for x in r]):4.0%}")
            print("            each score", [round(x["score"]) for x in r], "\n            upside down", [f"{x['down']:.0%}" for x in r])
