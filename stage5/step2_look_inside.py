"""Stage 5, step 2: measure the inside of the actor and the critic while the agent learns A and then B.

Run after step1_reset_parts.py:  python step2_look_inside.py     (about 8 minutes)
"""
import copy
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from step1_reset_parts import CHANGES, GAME, HERE, SEEDS, Agent, renew
from changes import ppo, score
from measures import measure

STEPS = int(os.environ.get("STEPS", ppo.GAMES[GAME]["steps"]))
ppo.GAMES[GAME]["steps"] = STEPS
POINTS = 25
real_collect = ppo.collect


def learn(agent, change):
    """One phase of learning, with measurements on the states that the agent itself visits."""
    g = agent.g
    batches = g["steps"] // (g["n_envs"] * g["chunk"])
    when = set(np.linspace(0, batches - 1, POINTS).round().astype(int))
    log, seen = {"step": [], "actor": [], "critic": []}, [0]

    def collect(*args):
        result = real_collect(*args)
        if seen[0] in when:
            states = result[0]["s"].flatten(0, 1)
            log["step"].append(seen[0] * g["n_envs"] * g["chunk"])
            log["actor"].append(measure(agent.actor.net, states))
            log["critic"].append(measure(agent.critic, states))
            log["states"] = states
        seen[0] += 1
        return result

    ppo.collect = collect
    agent.learn(change, [])
    ppo.collect = real_collect
    log["score"] = score(agent.actor, GAME, change, episodes=3)
    return log


def learn_a(seed):
    agent = Agent(GAME, seed)
    log = learn(agent, "normal")
    return agent, log, torch.get_rng_state()


def learn_b(job):
    kind, change, seed, (agent, _, dice) = job
    if kind == "fresh":
        agent = Agent(GAME, seed)
    else:
        agent = copy.deepcopy(agent)
        if kind == "new actor":
            renew(agent, ("actor",))
        torch.set_rng_state(dice)
    log = learn(agent, change)
    return log, agent


if __name__ == "__main__":
    seeds = SEEDS[:5]
    kinds = ["trained", "new actor", "fresh"]
    with ProcessPoolExecutor(12) as pool:
        A = dict(zip(seeds, pool.map(learn_a, seeds)))
        jobs = [(k, c, s) for k in kinds for c in CHANGES for s in seeds]
        B = dict(zip(jobs, pool.map(learn_b, [(*j, A[j[2]]) for j in jobs])))

    if STEPS == 1_000_000:                                  # the same agents as in step 1?
        old = json.loads((HERE / "step1_results.json").read_text())
        names = {"trained": "nothing", "new actor": "actor", "fresh": "everything (fresh)"}
        for (k, c, s), (log, _) in B.items():
            before = old[c][names[k]][s - seeds[0]][c][-1]
            assert abs(log["score"] - before) < 1e-6 * max(1, abs(before)), (k, c, s)
        print("all 30 agents are identical to those of step 1")

    # a fair comparison: different networks, but exactly the same states
    same = {}
    for c in CHANGES:
        pool_of_states = torch.cat([B[k, c, s][0]["states"][::8] for k in kinds for s in seeds])
        same[c] = {k: {n: [measure(B[k, c, s][1].actor.net if n == "actor" else B[k, c, s][1].critic, pool_of_states)
                           for s in seeds] for n in ("actor", "critic")} for k in kinds}
    keep = lambda log: {k: v for k, v in log.items() if k != "states"}
    out = {"A": [keep(A[s][1]) for s in seeds], "same states, end of B": same,
           "B": {c: {k: [keep(B[k, c, s][0]) for s in seeds] for k in kinds} for c in CHANGES}}
    if STEPS == 1_000_000:
        (HERE / "step2_results.json").write_text(json.dumps(out))

    keys = ["stuck", "dormant", "saturated", "rank", "weight size"]
    def row(name, ms):
        print(f"  {name:28}" + "".join(f"{np.mean([m[k] for m in ms]):10.2f}" for k in keys)
              + "    stuck, each seed " + str([round(m["stuck"]) for m in ms]))
    for net in ("actor", "critic"):
        print(f"\n{net:30}" + "".join(f"{k:>10}" for k in keys))
        row("start of A (new)", [l[net][0] for l in out["A"]])
        row("end of A", [l[net][-1] for l in out["A"]])
        for c in CHANGES:
            print(" ", c)
            for k in kinds:
                row(f"{k}: start of B", [l[net][0] for l in out["B"][c][k]])
                row(f"{k}: end of B", [l[net][-1] for l in out["B"][c][k]])
                row(f"{k}: end, same states", same[c][k][net])
