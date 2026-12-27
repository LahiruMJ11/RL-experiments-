"""Stage 5, step 3c: how much must the old actor shrink before it can learn B?

When B starts, every weight of the actor is multiplied by one factor.
Run after step3b_size_or_skill.py:  python step3c_how_much_shrink.py     (about 6 minutes)
"""
import copy
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from step1_reset_parts import CHANGES, GAME, HERE, SEEDS, learn_a

FACTORS = [0.8, 0.6, 0.4]


def shrink(agent, factor):
    with torch.no_grad():
        for w in agent.actor.net.parameters():
            w *= factor
            agent.optimizer.state.pop(w, None)              # Adam's history belongs to the old weights


def run(job):
    factor, change, (agent, _, dice) = job
    agent = copy.deepcopy(agent)
    shrink(agent, factor)
    torch.set_rng_state(dice)
    return agent.learn(change, ["normal", change])


if __name__ == "__main__":
    seeds = SEEDS[:5]
    with ProcessPoolExecutor(12) as pool:
        A = dict(zip(seeds, pool.map(learn_a, [(GAME, s) for s in seeds])))
        jobs = [(f, c, s) for f in FACTORS for c in CHANGES for s in seeds]
        out = dict(zip(jobs, pool.map(run, [(f, c, A[s]) for f, c, s in jobs])))
    stage4 = json.loads((HERE.parent / "stage4" / "step2_results_halfcheetah.json").read_text())
    for i, s in enumerate(seeds):                           # the same trained agents as before
        assert A[s][1]["normal"] == stage4[CHANGES[0]][i]["phases"][0]["normal"]
    before = json.loads((HERE / "step1_results.json").read_text())
    results = {}
    for c in CHANGES:
        results[c] = {"1 (unchanged)": [r["phases"][1] for r in stage4[c]],
                      **{str(f): [out[f, c, s] for s in seeds] for f in FACTORS}, "new actor": before[c]["actor"]}
        print(f"\n{c}")
        for name, runs in results[c].items():
            end = [np.mean(r[c][-5:]) for r in runs]
            old = "" if name == "new actor" else f"   A at start {np.mean([r['normal'][0] for r in runs]):5.0f}, at end {np.mean([r['normal'][-1] for r in runs]):6.0f}"
            print(f"  {name:14} whole B {np.mean([np.mean(r[c]) for r in runs]):6.0f}   end of B {np.mean(end):6.0f}   each {[round(v) for v in end]}{old}")
            print("      curve", np.mean([r[c] for r in runs], 0).round().astype(int)[::3])
    (HERE / "step3c_results.json").write_text(json.dumps(results))
