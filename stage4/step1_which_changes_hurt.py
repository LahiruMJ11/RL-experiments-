"""Stage 4, step 1: test trained agents on changed games, without any learning.

Run:  python step1_which_changes_hurt.py     (about 3 minutes; trains 5 agents per game first)
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from changes import CHANGES, ppo, score

SEEDS = range(5)


def run(job):
    game, seed = job
    torch.manual_seed(seed)
    untrained = score(ppo.make_networks(game)[0], game)
    actor, _ = ppo.train(seed=seed, game=game)
    return game, untrained, {change: score(actor, game, change) for change in CHANGES[game]}


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as pool:
        out = list(pool.map(run, [(g, s) for g in ("HalfCheetah", "CartPole") for s in SEEDS]))
    results = {}
    for game in CHANGES:
        mine = [(u, r) for g, u, r in out if g == game]
        results[game] = {c: [r[c] for _, r in mine] for c in CHANGES[game]}
        results[game]["untrained"] = [u for u, _ in mine]
        print(f"\n{game}, untrained: {np.mean(results[game]['untrained']):.0f}")
        for c, (kind, _) in CHANGES[game].items():
            x = results[game][c]
            print(f"  {kind:13} {c:30} mean {np.mean(x):6.0f}   each {[round(v) for v in x]}")
    path = Path(__file__).resolve().parent / "step1_results.json"
    path.write_text(json.dumps(results, indent=1))
