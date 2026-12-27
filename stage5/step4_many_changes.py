"""Stage 5, step 4: the game changes five times, and nobody tells the agent.

forward -> backward -> forward -> backward -> forward -> backward, 500,000 steps each.
Run:  python step4_many_changes.py     (about 20 minutes: first chooses the strength of the constant shrink)
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from step1_reset_parts import GAME, HERE, Agent
from step3c_how_much_shrink import shrink
from changes import ppo
import step2_a_b_a
from measures import neuron_outputs, saturated, weight_size

STEPS = int(os.environ.get("STEPS", 500_000))
ppo.GAMES[GAME]["steps"] = STEPS
step2_a_b_a.TESTS = 10                                      # tests per phase
GAMES = ["normal", "reward for running backwards"]
PHASES = [GAMES[i % 2] for i in range(6)]
SEEDS, TUNE_SEEDS = range(10, 15), range(3)                 # the strength is chosen on other seeds
STRENGTHS = [0.01, 0.03, 0.1, 0.3, 1.0]
real_collect = ppo.collect


def constant_shrink(agent, strength):
    """Weight decay: at every update, each actor weight also loses a tiny part (learning rate x strength) of itself."""
    actor = list(agent.actor.net.parameters())
    rest = [agent.actor.log_std, *agent.critic.parameters()]
    agent.optimizer = torch.optim.AdamW([{"params": actor, "weight_decay": strength},
                                         {"params": rest, "weight_decay": 0.0}], lr=agent.g["lr"])


def learn(agent, game):
    """One phase. The possible warning signals are written down after every batch of 2048 steps."""
    signals = {k: [] for k in ("reward", "critic error", "weight size", "saturated", "spread")}

    def collect(*args):
        result = real_collect(*args)
        d, g = result[0], agent.g
        error = d["r"] * g["reward_scale"] + g["gamma"] * d["next_value"] * (1 - d["terminated"]) - d["value"]
        signals["reward"].append(float(d["r"].mean()))
        signals["critic error"].append(float(error.abs().mean()))
        signals["weight size"].append(weight_size(agent.actor.net))
        signals["saturated"].append(saturated(torch.cat(neuron_outputs(agent.actor.net, d["s"].flatten(0, 1)), 1)))
        signals["spread"].append(float(agent.actor.log_std.exp().mean()))
        return result

    ppo.collect = collect
    curve = agent.learn(game, GAMES)
    ppo.collect = real_collect
    del curve["randomness"]
    return {**curve, **signals}


def run(job):
    kind, strength, seed, phases = job
    if kind == "new":                                       # a new agent for one phase only
        return [learn(Agent(GAME, seed + 1000 * phases), PHASES[phases])]
    agent, out = Agent(GAME, seed), []
    if kind == "constant":
        constant_shrink(agent, strength)
    for p in range(phases):
        if kind == "timed" and p > 0:
            shrink(agent, 0.4)
        out.append(learn(agent, PHASES[p]))
    return out


def average(life):
    """Average score on the game of the moment, over all phases."""
    return np.mean([np.mean(phase[PHASES[p]]) for p, phase in enumerate(life)])


if __name__ == "__main__":
    save = STEPS == 500_000
    with ProcessPoolExecutor(12) as pool:
        jobs = [("constant", w, s, 4) for w in STRENGTHS for s in TUNE_SEEDS]
        tuned = dict(zip(jobs, pool.map(run, jobs)))
        points = {w: [average(tuned["constant", w, s, 4]) for s in TUNE_SEEDS] for w in STRENGTHS}
        for w, v in points.items():
            print(f"strength {w:5}: average score over 4 phases {np.mean(v):6.0f}   each {np.round(v)}", flush=True)
        best = max(points, key=lambda w: np.mean(points[w]))
        print("chosen strength:", best, flush=True)

        jobs = [(k, best if k == "constant" else 0, s, 6) for k in ("plain", "constant", "timed") for s in SEEDS]
        jobs += [("new", 0, s, p) for p in range(6) for s in SEEDS]
        out = dict(zip(jobs, pool.map(run, jobs)))
    lives = {k: [out[k, best if k == "constant" else 0, s, 6] for s in SEEDS] for k in ("plain", "constant", "timed")}
    lives["new"] = [[out["new", 0, s, p][0] for p in range(6)] for s in SEEDS]
    if save:
        (HERE / "step4_results.json").write_text(json.dumps({"tuning": points, "strength": best, "lives": lives}))
    for k, runs in lives.items():
        print(f"\n{k:9} average over the whole life {np.mean([average(r) for r in runs]):6.0f}   each {[round(average(r)) for r in runs]}")
        now = [[np.mean(r[p][PHASES[p]][-3:]) for r in runs] for p in range(6)]
        print("   end of each phase      ", np.round(np.mean(now, 1)).astype(int))
        for key in ("critic error", "weight size", "saturated", "spread"):
            print(f"   {key:12} last batch ", np.round([np.mean([r[p][key][-1] for r in runs]) for p in range(6)], 3))
