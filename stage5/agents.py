"""Train the agents of stage 5 once and save them, so that later tests can load them.

Run:  python agents.py     (about 5 minutes)
"""
from concurrent.futures import ProcessPoolExecutor
import torch
from step1_reset_parts import CHANGES, HERE, SEEDS
from step2_look_inside import learn_a, learn_b

FILE = HERE / "agents.pt"


def weights(agent):
    return {"actor": agent.actor.state_dict(), "critic": agent.critic.state_dict()}


if __name__ == "__main__":
    seeds = SEEDS[:5]
    with ProcessPoolExecutor(12) as pool:
        A = dict(zip(seeds, pool.map(learn_a, seeds)))
        jobs = [(k, c, s) for k in ("trained", "fresh") for c in CHANGES for s in seeds]
        B = dict(zip(jobs, pool.map(learn_b, [(*j, A[j[2]]) for j in jobs])))
    out = {("end of A", s): {**weights(A[s][0]), "score": A[s][1]["score"]} for s in seeds}
    out.update({j: {**weights(agent), "score": log["score"]} for j, (log, agent) in B.items()})
    torch.save(out, FILE)
    print("saved", FILE, len(out), "agents")
