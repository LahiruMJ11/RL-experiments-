"""Stage 6, step 1: a memory against forgetting.

When the reward suddenly falls, the agent saves its skill and tries its saved skills, one batch each.
If one still works, the old task is back: continue with it. If none works: shrink + explore, as in stage 5.
Run:  python step1_memory.py     (about 5 minutes; needs the results of stage 5, steps 4 and 5)
"""
import copy
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parent / "stage5"
sys.path.insert(0, str(STAGE5))
import step4_many_changes as step4
from step4_many_changes import GAME, PHASES, SEEDS, Agent, ppo
from step5_detect_and_act import BEFORE, Detector, act

FITS = 0.25                                                 # a copy fits if it earns a quarter of its usual reward


def take(agent):
    """Everything that belongs to the skill: actor (with normalizer and spread), critic and optimizer."""
    return copy.deepcopy([x.state_dict() for x in (agent.actor, agent.critic, agent.optimizer)])


def put(agent, skill):
    for part, saved in zip((agent.actor, agent.critic, agent.optimizer), copy.deepcopy(skill)):
        part.load_state_dict(saved)


class Memory:
    """keep = "newest": a skill used again replaces its old copy. keep = "best": only if it earns more."""

    def __init__(self, agent, keep):
        self.agent, self.keep = agent, keep
        self.skills = []                                    # each: the saved networks and their usual reward
        self.now = None                                     # number of the skill in use (None = a new one)
        self.detector, self.trying, self.earned = Detector(), None, []
        self.batch, self.events = 0, []

    def save(self, usual):
        new = {"skill": take(self.agent), "usual": usual}
        if self.now is None:
            self.now = len(self.skills)
            self.skills.append(new)
        elif self.keep == "newest" or usual > self.skills[self.now]["usual"]:
            self.skills[self.now] = new

    def fitting(self):
        return [i for i, s in enumerate(self.skills) if self.earned[i] >= FITS * abs(s["usual"])]

    def before_batch(self):
        """While trying, load the next copy; after the last one, decide."""
        if self.trying is None:
            return
        if self.trying < len(self.skills):
            put(self.agent, self.skills[self.trying]["skill"])
            return
        fits = self.fitting()
        if fits:
            self.now = max(fits, key=lambda i: self.earned[i])
            put(self.agent, self.skills[self.now]["skill"])
        else:
            put(self.agent, self.before_change)
            act(self.agent, explore=True)
            self.now = None
        self.events.append({"batch": self.alarm_at, "earned": self.earned, "usual": [s["usual"] for s in self.skills],
                            "decision": "new" if self.now is None else self.now})
        self.trying, self.earned = None, []

    def after_batch(self, reward):
        """Called before the agent learns from the batch, so a saved skill has not touched the new task."""
        if self.trying is not None:
            self.earned.append(reward)
            self.trying += 1
        else:
            usual = float(np.mean(self.detector.rewards[-BEFORE:])) if self.detector.rewards else 0.0
            if self.detector.alarm(reward):
                self.save(usual)
                self.before_change = take(self.agent)
                self.trying, self.alarm_at = 0, self.batch
        self.batch += 1


def run(job):
    keep, seed = job
    agent = Agent(GAME, seed)
    memory, play = Memory(agent, keep), ppo.collect

    def watched_play(*args):
        memory.before_batch()
        result = play(*args)
        memory.after_batch(float(result[0]["r"].mean()))
        return result

    step4.real_collect = watched_play
    life = [step4.learn(agent, game) for game in PHASES]
    step4.real_collect = ppo.collect = play
    return life, memory.events


if __name__ == "__main__":
    jobs = [(k, s) for k in ("newest", "best") for s in SEEDS]
    with ProcessPoolExecutor(12) as pool:
        out = dict(zip(jobs, pool.map(run, jobs)))
    results = {k: {"lives": [out[k, s][0] for s in SEEDS], "events": [out[k, s][1] for s in SEEDS]} for k in ("newest", "best")}
    if step4.STEPS == 500_000:
        (HERE / "step1_results.json").write_text(json.dumps(results))
        old = json.loads((STAGE5 / "step5_results.json").read_text())["detect + explore"]["lives"]
        for k in results:                                   # before the first change, nothing may differ
            assert all(a[0]["normal"] == b[0]["normal"] for a, b in zip(results[k]["lives"], old))
        print("task 1 is identical to stage 5: True")
    per_phase = step4.STEPS // 2048
    for k, r in results.items():
        print("\nmemory keeps the", k)
        for s, events in zip(SEEDS, r["events"]):
            print("  seed", s)
            for e in events:
                print(f"    task {e['batch'] // per_phase + 1}, batch {e['batch'] % per_phase:3}: usual {np.round(e['usual'], 1)}"
                      f"  earned {np.round(e['earned'], 1)}  -> {e['decision']}")
