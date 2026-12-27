"""Stage 6, step 1b: the memory with its two mistakes fixed, tested on new seeds.

1. A second alarm: the usual reward is completely gone (below zero), even if the reward was bumpy before.
2. A saved copy fits if it earns a positive reward. The best version of every skill is kept.
Run:  python step1b_fixed_memory.py     (about 10 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from step1_memory import GAME, HERE, PHASES, Agent, Memory, ppo, step4
from step5_detect_and_act import BEFORE, LIMIT, SMALLEST, act

SEEDS = range(20, 30)                                       # never used before
BUMPS = 3.0                                                 # the second alarm needs a fall of 3 times the usual variation


class Detector:
    def __init__(self):
        self.rewards = []

    def alarm(self, reward):
        last = self.rewards[-BEFORE:]
        self.rewards.append(reward)
        if len(last) < BEFORE:
            return False
        usual, variation = np.mean(last), max(np.std(last), SMALLEST)
        sudden = reward < usual - LIMIT * variation
        all_gone = reward < usual - abs(usual) and reward < usual - BUMPS * variation
        if sudden or all_gone:
            self.rewards = []
            return True
        return False


class FixedMemory(Memory):
    def __init__(self, agent):
        super().__init__(agent, keep="best")
        self.detector = Detector()

    def fitting(self):
        return [i for i in range(len(self.skills)) if self.earned[i] > 0]


class NoMemory:
    """The agent of stage 5 with the new detector: always shrink + explore."""

    def __init__(self, agent):
        self.agent, self.detector, self.act_now = agent, Detector(), False
        self.batch, self.events = 0, []

    def before_batch(self):
        if self.act_now:
            act(self.agent, explore=True)
            self.act_now = False

    def after_batch(self, reward):
        if self.detector.alarm(reward):
            self.act_now = True
            self.events.append({"batch": self.batch, "decision": "new"})
        self.batch += 1


KINDS = {"memory": FixedMemory, "no memory": NoMemory}


def run(job):
    kind, seed = job
    agent = Agent(GAME, seed)
    helper, play = KINDS[kind](agent), ppo.collect

    def watched_play(*args):
        helper.before_batch()
        result = play(*args)
        helper.after_batch(float(result[0]["r"].mean()))
        return result

    step4.real_collect = watched_play
    life = [step4.learn(agent, game) for game in PHASES]
    step4.real_collect = ppo.collect = play
    return life, helper.events


if __name__ == "__main__":
    jobs = [(k, s) for s in SEEDS for k in KINDS]
    with ProcessPoolExecutor(13) as pool:
        out = dict(zip(jobs, pool.map(run, jobs)))
    results = {k: {"lives": [out[k, s][0] for s in SEEDS], "events": [out[k, s][1] for s in SEEDS]} for k in KINDS}
    if step4.STEPS == 500_000:
        (HERE / "step1b_results.json").write_text(json.dumps(results))
    per_phase = step4.STEPS // 2048
    for k, r in results.items():
        a = np.array([[l[p][PHASES[p]] for p in range(6)] for l in r["lives"]])
        print(f"\n{k}\n  50,000 steps after the start of each task {a[:, :, 1].mean(0).round()}")
        print(f"  end of each task {a[:, :, -3:].mean((0, 2)).round()}")
        life = a[:, :, 1:].mean((1, 2))
        print(f"  whole life without the moment of change {life.mean():.0f}   each {life.round().astype(int)}")
        for s, events in zip(SEEDS, r["events"]):
            print("  seed", s, [(e["batch"] // per_phase + 1, e["batch"] % per_phase, e["decision"], np.round(e.get("earned", []), 1).tolist()) for e in events])
