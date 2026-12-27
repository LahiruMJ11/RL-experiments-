"""Stage 5, step 3b: is the old actor held back by the size of its weights, or by its old skill?

shuffled = the old weights in a random order: still as large, but the skill is gone
shrunk   = the old weights made as small as new ones: the pattern of the skill is still there
Run after step1_reset_parts.py:  python step3b_size_or_skill.py     (about 5 minutes)
"""
import copy
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from step1_reset_parts import CHANGES, GAME, HERE, SEEDS, Agent, learn_a


def change_actor(agent, how):
    new = Agent(agent.game, agent.seed)
    order = torch.Generator().manual_seed(agent.seed)
    with torch.no_grad():
        for old, fresh in zip(agent.actor.net, new.actor.net):
            if not isinstance(old, torch.nn.Linear):
                continue
            if how == "shuffled":
                for w in (old.weight, old.bias):
                    w.copy_(w.flatten()[torch.randperm(w.numel(), generator=order)].view_as(w))
            else:
                factor = fresh.weight.pow(2).mean().sqrt() / old.weight.pow(2).mean().sqrt()
                old.weight *= factor
                old.bias *= factor
            for w in (old.weight, old.bias):
                agent.optimizer.state.pop(w, None)          # Adam's history belongs to the old weights


def run(job):
    how, change, (agent, _, dice) = job
    agent = copy.deepcopy(agent)
    change_actor(agent, how)
    torch.set_rng_state(dice)
    return agent.learn(change, [change])


if __name__ == "__main__":
    seeds = SEEDS[:5]
    with ProcessPoolExecutor(12) as pool:
        A = dict(zip(seeds, pool.map(learn_a, [(GAME, s) for s in seeds])))
        jobs = [(how, c, s) for how in ("shuffled", "shrunk") for c in CHANGES for s in seeds]
        out = dict(zip(jobs, pool.map(run, [(h, c, A[s]) for h, c, s in jobs])))
    stage4 = json.loads((HERE.parent / "stage4" / "step2_results_halfcheetah.json").read_text())
    for i, s in enumerate(seeds):                           # the same trained agents as before
        assert A[s][1]["normal"] == stage4[CHANGES[0]][i]["phases"][0]["normal"]
    before = json.loads((HERE / "step1_results.json").read_text())
    results = {}
    for c in CHANGES:
        results[c] = {"old actor (large, skill)": before[c]["nothing"], "new actor (small, no skill)": before[c]["actor"],
                      "shuffled (large, no skill)": [out["shuffled", c, s] for s in seeds],
                      "shrunk (small, skill)": [out["shrunk", c, s] for s in seeds]}
        print(f"\n{c}")
        for name, runs in results[c].items():
            end = [np.mean(r[c][-5:]) for r in runs]
            print(f"  {name:28} start {np.mean([r[c][0] for r in runs]):6.0f}   end of B {np.mean(end):6.0f}   each {[round(v) for v in end]}")
    (HERE / "step3b_results.json").write_text(json.dumps(results))
