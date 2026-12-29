"""Stage 8, step 2: is there a normalizer that needs no alarm? And is the HalfCheetah result of step 1 real?

Sensors get a wrong scale. New seeds (70-79). Network: keep | shrink | new. Normalizer:
    never reset:  counts all data since the beginning
    reset:        starts again at the change (somebody must notice the change)
    forgetting:   the agent uses it all its life; only about the last 100,000 steps count
Run:  python step2_which_normalizer.py HalfCheetah     (or Hopper, Walker)
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import step1_six_boxes as step1
from step1_six_boxes import AFTER, BEFORE, HERE, NETWORKS, TESTS, WORKERS
from forgetting import Forgetting

SEEDS = range(70, 70 + len(step1.SEEDS))
KINDS = ["never reset", "reset", "forgetting"]
SAME = step1.sensor_change("no change", 0, 0)


def learn_first(job):
    game, forgets, seed = job
    torch.set_num_threads(1)
    agent = step1.new_agent(game, seed)
    if forgets:
        agent[0].net[0].__class__ = Forgetting
    step1.learn(agent, game, SAME, BEFORE, seed, 0)
    return agent, step1.test(agent[0], game, SAME)


def run(job):
    game, network, kind, seed, old = job
    torch.set_num_threads(1)
    agent = step1.make_box(old, game, network, "new" if kind == "reset" else "old", seed)
    if kind == "forgetting":
        agent[0].net[0].__class__ = Forgetting
    change = step1.sensor_change("wrong scale", len(old[0].net[0].mean), seed)
    return step1.learn(agent, game, change, AFTER, seed + 1000, TESTS)


if __name__ == "__main__":
    game, start = sys.argv[1], time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        keys = [(f, s) for s in SEEDS for f in (False, True)]
        first = dict(zip(keys, pool.map(learn_first, [(game, *k) for k in keys])))
        jobs = [(net, kind, s) for s in SEEDS for net in NETWORKS for kind in KINDS]
        out = dict(zip(jobs, pool.map(run, [(game, *k, first[k[1] == "forgetting", k[2]][0]) for k in jobs])))
    results = {"before": {name: [first[f, s][1] for s in SEEDS] for name, f in (("normal", False), ("forgetting", True))},
               "after": {f"{net} network, {kind}": [out[net, kind, s] for s in SEEDS] for net in NETWORKS for kind in KINDS}}
    if BEFORE == 1_000_000 and AFTER == 500_000 and len(SEEDS) == 10:
        (HERE / f"step2_{game}.json").write_text(json.dumps(results))
    print("before:", {k: round(np.mean([x[0] for x in v])) for k, v in results["before"].items()})
    for name, lives in results["after"].items():
        a = np.array(lives)[:, 1:, 0]
        print(f"  {name:30s} whole {a.mean():6.0f}   end {a[:, -3:].mean():6.0f}")
    print(f"{(time.time() - start) / 60:.1f} minutes")
