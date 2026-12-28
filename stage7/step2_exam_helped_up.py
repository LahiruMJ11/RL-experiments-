"""Stage 7, step 2: the final exam of stage 6 again, but in training a fallen robot is put back on its feet.

The help is the same for all four agents: after 1 second upside down, the episode ends and the robot starts standing.
The tests use the original game, without help. The rules of the agents are those of the first exam; the seeds are new.
We report the same four measures as before.
Run:  python step2_exam_helped_up.py     (about 25 minutes)
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage6"))
import step4_final_exam as exam
from step4_final_exam import KINDS, PHASES, step4
from step1_flipping import GAME, Flip, examine, make_env, ppo, step2_a_b_a

STEPS = int(os.environ.get("STEPS", 500_000))               # step1_flipping has its own settings: put the exam's back
ppo.GAMES[GAME]["steps"], step2_a_b_a.TESTS = STEPS, 10
SEEDS = range(50, 60)


def run(job):
    step2_a_b_a.make_env = lambda game, change: Flip(make_env(game, change), "helped up")   # only the training games
    down, learn = [], step4.learn

    def learn_and_examine(agent, game):
        curve = learn(agent, game)
        down.append(examine(agent.actor, game)[1])          # share of time upside down at the end of the task
        return curve

    step4.learn = learn_and_examine
    life, events = exam.run(job)
    step4.learn = learn
    return life, events, down


if __name__ == "__main__":
    jobs = [(k, s, 0) for s in SEEDS for k in KINDS] + [("new agent", s, p) for s in SEEDS for p in range(8)]
    with ProcessPoolExecutor(13) as pool:
        out = dict(zip(jobs, pool.map(run, jobs)))
    results = {k: dict(zip(("lives", "events", "down"), zip(*[out[k, s, 0] for s in SEEDS]))) for k in KINDS}
    results["new agent"] = {"lives": [[out["new agent", s, p][0][0] for p in range(8)] for s in SEEDS], "events": [],
                            "down": [[out["new agent", s, p][2][0] for p in range(8)] for s in SEEDS]}
    if STEPS == 500_000:
        (HERE / "step2_results.json").write_text(json.dumps(results))
    for k, r in results.items():
        a = np.array([[l[p][PHASES[p]] for p in range(8)] for l in r["lives"]])
        print(f"{k:10} 50k later {a[:, :, 1].mean(0).round()}\n           end       {a[:, :, -3:].mean((0, 2)).round()}   whole life {a[:, :, 1:].mean():.0f}")
        print(f"           upside down {np.mean(r['down'], 0).round(2)}", a.shape)
