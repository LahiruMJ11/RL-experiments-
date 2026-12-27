"""Stage 5, step 1: which part of the agent stops it from learning B?

After learning A, some parts are replaced by new ones, and the agent then learns B.
Run after stage4/step2_a_b_a.py HalfCheetah:  python step1_reset_parts.py     (about 10 minutes)
"""
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage4"))
from step2_a_b_a import SEEDS, Agent, learn_a

GAME = "HalfCheetah"
CHANGES = ["reward for running backwards", "state numbers reordered"]
TESTS = [("optimizer",), ("normalizer",), ("critic",), ("actor",), ("actor", "spread"), ("actor", "critic", "spread")]


def renew(agent, parts):
    """Replace parts of a trained agent by those of a new agent."""
    new = Agent(agent.game, agent.seed)                     # what the fresh agent starts with
    pairs = []
    if "actor" in parts:
        pairs += zip(agent.actor.net.parameters(), new.actor.net.parameters())
    if "spread" in parts:
        pairs += [(agent.actor.log_std, new.actor.log_std)]
    if "critic" in parts:
        pairs += zip(agent.critic.parameters(), new.critic.parameters())
    with torch.no_grad():
        for old, fresh in pairs:
            old.copy_(fresh)
            agent.optimizer.state.pop(old, None)            # its history belongs to the old weights
    if "optimizer" in parts:
        agent.optimizer.state.clear()
    if "normalizer" in parts:
        norm = agent.actor.net[0]
        assert norm is agent.critic[0]                      # both networks share it
        norm.mean, norm.var, norm.count = torch.zeros_like(norm.mean), torch.ones_like(norm.var), torch.tensor(0.0)


def run(job):
    parts, change, (agent, _, dice) = job
    agent = copy.deepcopy(agent)
    renew(agent, parts)
    torch.set_rng_state(dice)
    return agent.learn(change, [change])


if __name__ == "__main__":
    seeds = SEEDS[:5]
    with ProcessPoolExecutor(12) as pool:
        A = dict(zip(seeds, pool.map(learn_a, [(GAME, s) for s in seeds])))
        jobs = [(parts, c, s) for parts in TESTS for c in CHANGES for s in seeds]
        out = dict(zip(jobs, pool.map(run, [(p, c, A[s]) for p, c, s in jobs])))
    old = json.loads((HERE.parent / "stage4" / "step2_results_halfcheetah.json").read_text())
    for i, s in enumerate(seeds):                           # the same trained agents as in stage 4
        assert A[s][1]["normal"] == old[CHANGES[0]][i]["phases"][0]["normal"]
    results = {}
    for c in CHANGES:
        results[c] = {"nothing": [r["phases"][1] for r in old[c]], "spread": [r["uncertain"] for r in old[c]]}
        results[c].update({" + ".join(p): [out[p, c, s] for s in seeds] for p in TESTS})
        results[c]["everything (fresh)"] = [r["fresh"] for r in old[c]]
        print(f"\n{c}")
        for name, runs in results[c].items():
            end = [np.mean(r[c][-5:]) for r in runs]
            print(f"  new: {name:26} end of B {np.mean(end):6.0f}   each {[round(v) for v in end]}")
    (HERE / "step1_results.json").write_text(json.dumps(results))
