"""Stage 7, step 4: a special reward for the body angle.

In training, the robot also earns  size x cos(body angle)  at every step: + on its feet, 0 on its side, - on its back.
Some versions start half of the episodes on the back, so that the robot practises standing up.
Tested in the original game, with the original score. Same tasks, seeds and tests as step 1.
Run after step1_flipping.py:  python step4_angle_reward.py     (about 6 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from step1_flipping import GAME, HERE, SEEDS, TASKS, examine, make_env, step2_a_b_a
from step1b_practise_standing_up import Practise

VERSIONS = {"angle x 1": (1.0, 0.0), "angle x 1, half on back": (1.0, 0.5), "angle x 3, half on back": (3.0, 0.5)}


class AngleReward(Practise):
    def __init__(self, env, seed, size, on_back):
        super().__init__(env, seed)
        self.version, self.size, self.on_back = "as it is", size, on_back

    def reset(self, **kw):
        if self.on_back:
            return super().reset(**kw)                      # half of the starts on the back
        return self.env.reset(**kw)

    def step(self, a):
        s, r, terminated, truncated, info = self.env.step(a)
        return s, r + self.size * np.cos(self.env.unwrapped.data.qpos[2]), terminated, truncated, info


def run(job):
    version, task, seed = job
    numbers = iter(range(1000 * seed, 1000 * seed + 100))
    step2_a_b_a.make_env = lambda game, change: AngleReward(make_env(game, change), next(numbers), *VERSIONS[version])
    agent = step2_a_b_a.Agent(GAME, seed)
    curve = agent.learn(task, [task])
    score, down, _ = examine(agent.actor, task)
    return {"curve": curve[task], "score": score, "down": down, "gets up": examine(agent.actor, task, True)[2]}


if __name__ == "__main__":
    jobs = [(v, t, s) for s in SEEDS for t in TASKS for v in VERSIONS]
    with ProcessPoolExecutor(10) as pool:
        out = list(pool.map(run, jobs))
    (HERE / "step4_results.json").write_text(json.dumps([dict(version=v, task=t, seed=s, **r) for (v, t, s), r in zip(jobs, out)]))
    for t in TASKS:
        for v in VERSIONS:
            r = [o for j, o in zip(jobs, out) if j[:2] == (v, t)]
            print(f"{t:24} {v:24} score {np.mean([x['score'] for x in r]):5.0f}  upside down {np.mean([x['down'] for x in r]):4.0%}  gets up {np.mean([x['gets up'] for x in r]):4.0%}",
                  [round(x["score"]) for x in r], [f"{x['gets up']:.0%}" for x in r])
