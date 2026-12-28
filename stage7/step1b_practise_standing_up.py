"""Stage 7, step 1b: can the robot learn to stand up by itself if it practises?

Half of the training episodes start with the robot on its back, and it earns nothing while it is upside down.
Tested like step 1, in the original game.
Run after step1_flipping.py:  python step1b_practise_standing_up.py     (about 2 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import step1_flipping as step1
from step1_flipping import GAME, HERE, SEEDS, TASKS, Flip, examine, make_env, step2_a_b_a


class Practise(Flip):
    def __init__(self, env, seed):
        super().__init__(env, "no pay")
        self.dice = np.random.default_rng(seed)

    def reset(self, **kw):
        s, info = super().reset(**kw)
        if self.dice.random() < 0.5:
            u = self.env.unwrapped
            q = u.data.qpos.copy()
            q[2] = np.pi
            u.set_state(q, u.data.qvel.copy())
            s = self.env.see(u._get_obs())
        return s, info


def run(job):
    task, seed = job
    numbers = iter(range(1000 * seed, 1000 * seed + 100))
    step2_a_b_a.make_env = lambda game, change: Practise(make_env(game, change), next(numbers))
    agent = step2_a_b_a.Agent(GAME, seed)
    curve = agent.learn(task, [task])
    score, down, _ = examine(agent.actor, task)
    return {"curve": curve[task], "score": score, "down": down, "gets up": examine(agent.actor, task, True)[2]}


if __name__ == "__main__":
    jobs = [(t, s) for s in SEEDS for t in TASKS]
    with ProcessPoolExecutor(13) as pool:
        out = list(pool.map(run, jobs))
    (HERE / "step1b_results.json").write_text(json.dumps([dict(version="practise", task=t, seed=s, **r) for (t, s), r in zip(jobs, out)]))
    for t in TASKS:
        r = [o for j, o in zip(jobs, out) if j[0] == t]
        print(t, "score", [round(x["score"]) for x in r], round(np.mean([x["score"] for x in r])), "\n  upside down", [f"{x['down']:.0%}" for x in r],
              "\n  gets up", [f"{x['gets up']:.0%}" for x in r], f"{np.mean([x['gets up'] for x in r]):.0%}")
