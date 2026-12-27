"""Stage 5, step 5: a first, very simple controller.

It watches only the agent's own reward. When the reward suddenly falls, it shrinks the actor.
Run after step4_many_changes.py:  python step5_detect_and_act.py     (about 10 minutes)
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import step4_many_changes as step4
from step4_many_changes import GAME, HERE, PHASES, SEEDS, Agent, average, ppo, shrink

BEFORE, LIMIT, SMALLEST = 20, 6.0, 0.1
FACTOR, NEW_SPREAD = 0.4, -0.5                              # -0.5 is the log_std a new agent starts with


class Detector:
    """Alarm when the reward is far below the last 20 batches: more than 6 times their usual variation."""

    def __init__(self):
        self.rewards = []

    def alarm(self, reward):
        last = self.rewards[-BEFORE:]
        self.rewards.append(reward)
        if len(last) == BEFORE and reward < np.mean(last) - LIMIT * max(np.std(last), SMALLEST):
            self.rewards = []                               # start watching again from zero
            return True
        return False


def act(agent, explore):
    shrink(agent, FACTOR)
    if explore:
        with torch.no_grad():
            agent.actor.log_std.fill_(NEW_SPREAD)
        agent.optimizer.state.pop(agent.actor.log_std, None)


def run(job):
    """One life of six phases. A detecting agent is never told that a new phase starts."""
    kind, explore, changes, seed = job
    agent, detector, alarms, state = Agent(GAME, seed), Detector(), [], {"batch": 0, "act now": False}
    play = ppo.collect

    def watched_play(*args):
        if state["act now"]:                                # act before the next batch is played
            act(agent, explore)
            state["act now"] = False
        result = play(*args)
        if kind == "detect" and detector.alarm(float(result[0]["r"].mean())):
            state["act now"] = True
            alarms.append(state["batch"])
        state["batch"] += 1
        return result

    step4.real_collect = watched_play
    life = []
    for p in range(6):
        if kind == "timed" and p > 0:
            act(agent, explore)
        life.append(step4.learn(agent, PHASES[p] if changes else "normal"))
    step4.real_collect = ppo.collect = play
    return life, alarms


if __name__ == "__main__":
    jobs = [("timed", True, True, s) for s in SEEDS]
    jobs += [("detect", e, True, s) for e in (False, True) for s in SEEDS]
    jobs += [("detect", True, False, s) for s in SEEDS]
    with ProcessPoolExecutor(12) as pool:
        out = dict(zip(jobs, pool.map(run, jobs)))
    names = {("timed", True, True): "timed + explore", ("detect", False, True): "detect",
             ("detect", True, True): "detect + explore", ("detect", True, False): "no change at all"}
    results = {n: {"lives": [out[*k, s][0] for s in SEEDS], "alarms": [out[*k, s][1] for s in SEEDS]} for k, n in names.items()}
    if step4.STEPS == 500_000:
        (HERE / "step5_results.json").write_text(json.dumps(results))
    per_phase = step4.STEPS // 2048
    print("batches per phase:", per_phase)
    for n, r in results.items():
        games = PHASES if n != "no change at all" else ["normal"] * 6
        whole = [np.mean([np.mean(life[p][games[p]]) for p in range(6)]) for life in r["lives"]]
        ends = np.array([[np.mean(life[p][games[p]][-3:]) for p in range(6)] for life in r["lives"]])
        print(f"\n{n:17} whole life {np.mean(whole):6.0f}   each {np.round(whole).astype(int)}")
        print("   end of each phase", ends.mean(0).round().astype(int))
        print("   spread at the end of each phase", np.round([np.mean([l[p]["spread"][-1] for l in r["lives"]]) for p in range(6)], 3))
        for s, a in zip(SEEDS, r["alarms"]):
            if n.startswith(("detect", "no")):
                print(f"   seed {s}: alarms (phase, batches after its start)", [(b // per_phase + 1, b % per_phase) for b in a])
