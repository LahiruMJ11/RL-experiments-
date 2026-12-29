"""Stage 8, step 3: does the best method depend on the normalizer?

Every method learns with normal sensors, then the sensors get a wrong scale. It continues twice: with its old
normalizer and with a new one. The settings are chosen first on other robots (seeds 90, 91), one setting per method,
by the average over both normalizers and all games.
Run:  python step3_published_methods.py tune      then      ... HalfCheetah  (or Hopper, Walker)
"""
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
import step1_six_boxes as step1
from step1_six_boxes import AFTER, BEFORE, HERE, TESTS, WORKERS
from methods import METHODS, SETTINGS

N = len(step1.SEEDS)
SEEDS, TUNE_SEEDS = range(80, 80 + N), range(90, 92)
NORMALIZERS = ["old", "new"]
SAME = step1.sensor_change("no change", 0, 0)
FULL = BEFORE == 1_000_000 and AFTER == 500_000 and N == 10


def learn_first(game, method, setting, seed):
    torch.set_num_threads(1)
    m = METHODS[method](game, seed, setting)
    step1.learn(m.agent(), game, SAME, BEFORE, seed, 0)
    score = step1.test(m.actor, game, SAME)
    m.detach()
    return m, score, m.restarted


def go_on(game, m, normalizer, seed):
    torch.set_num_threads(1)
    m = copy.deepcopy(m)
    if normalizer == "new":
        m.new_normalizer()
    change = step1.sensor_change("wrong scale", len(m.actor.net[0].mean), seed)
    curve = step1.learn(m.agent(), game, change, AFTER, seed + 1000, TESTS)
    return curve, m.restarted


def run_all(jobs):
    """jobs = (game, method, setting, seed). Each robot continues as soon as its first part is finished."""
    before, after = {}, {}
    with ProcessPoolExecutor(WORKERS) as pool:
        second, first = {}, {pool.submit(learn_first, *j): j for j in jobs}
        for f in as_completed(first):
            m, *before[first[f]] = f.result()
            for norm in NORMALIZERS:
                second[pool.submit(go_on, first[f][0], m, norm, first[f][3])] = (*first[f], norm)
        for f in as_completed(second):
            after[second[f]] = f.result()
    return before, after


def whole(result):
    return np.mean([t[0] for t in result[0][1:]])


if __name__ == "__main__":
    what, start = sys.argv[1], time.time()
    if what == "tune":
        games = ["HalfCheetah", "Hopper", "Walker"]
        before, after = run_all([(g, k, s, seed) for g in games for k in METHODS if k != "plain PPO"
                                 for s in SETTINGS[k] for seed in TUNE_SEEDS])
        level = {g: np.mean([whole(r) for j, r in after.items() if j[0] == g]) for g in games}   # games count equally
        best = {"plain PPO": None}
        for k in list(METHODS)[1:]:
            table = [np.mean([whole(r) / level[j[0]] for j, r in after.items() if j[1:3] == (k, s)]) for s in SETTINGS[k]]
            best[k] = SETTINGS[k][int(np.argmax(table))]
            restarts = [np.mean([r[1] for j, r in after.items() if j[1:3] == (k, s)]) for s in SETTINGS[k]]
            print(k, [(s, round(t, 2), f"{x:.0f} restarts") for s, t, x in zip(SETTINGS[k], table, restarts)], "-> best", best[k])
        if FULL:
            (HERE / "step3_settings.json").write_text(json.dumps(best))
    else:
        path = HERE / "step3_settings.json"
        best = json.loads(path.read_text()) if path.exists() else {k: v[0] for k, v in SETTINGS.items()}
        best = {k: tuple(v) if isinstance(v, list) else v for k, v in best.items()}
        before, after = run_all([(what, k, best[k], s) for s in SEEDS for k in METHODS])
        results = {"settings": best,
                   "before": {k: [before[what, k, best[k], s] for s in SEEDS] for k in METHODS},
                   "after": {f"{k}, {n} normalizer": [after[what, k, best[k], s, n] for s in SEEDS]
                             for k in METHODS for n in NORMALIZERS}}
        if FULL:
            (HERE / f"step3_{what}.json").write_text(json.dumps(results))
        for name, r in results["after"].items():
            print(f"  {name:36s} whole {np.mean([whole(x) for x in r]):6.0f}   restarts {np.mean([x[1] for x in r]):6.0f}")
    print(f"{(time.time() - start) / 60:.1f} minutes")
