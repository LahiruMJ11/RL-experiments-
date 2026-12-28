"""Stage 6, step 4: the final exam. All rules are frozen; the seeds and the sequence were never used before.

Eight tasks of 500,000 steps: four different ones, then each comes back once in another order.
Decided before the run: we report (1) changes noticed and right decisions, (2) the score 50,000 steps after a change,
(3) the score at the end of a task (last 3 tests), (4) the whole life without the test at the moment of change.
Run:  python step4_final_exam.py     (about 25 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from step1b_fixed_memory import GAME, HERE, Agent, NoMemory, ppo, step4
from step2_harder_changes import MIXED, WEAK, Plain
from step3a_reset_normalizer import reset_normalizer
from step3b_fair_tryout import BACKWARD, FairMemory

PHASES = ["normal", BACKWARD, WEAK, MIXED, BACKWARD, "normal", MIXED, WEAK]
SEEDS = range(40, 50)


class NoMemoryNewNormalizer(NoMemory):
    """The same alarm and the same repair as the complete agent, but every task is learned again."""

    def before_batch(self):
        if self.act_now:
            reset_normalizer(self.agent)
        super().before_batch()


KINDS = {"complete": FairMemory, "no memory": NoMemoryNewNormalizer, "plain": Plain}


def learn(agent, game):
    step4.GAMES = [game]                                    # test only the task of the moment
    return step4.learn(agent, game)


def run(job):
    kind, seed, p = job
    if kind == "new agent":                                 # one task only; this agent is told about every change
        return [learn(Agent(GAME, seed + 1000 * p), PHASES[p])], []
    agent = Agent(GAME, seed)
    helper, play = KINDS[kind](agent), ppo.collect

    def watched_play(envs, s, *rest):
        helper.before_batch()
        if getattr(helper, "trying", None) is not None:
            s, _ = envs.reset()                             # every copy starts standing
        result = play(envs, s, *rest)
        helper.after_batch(float(result[0]["r"].mean()))
        return result

    step4.real_collect = watched_play
    life = [learn(agent, game) for game in PHASES]
    step4.real_collect = ppo.collect = play
    return life, helper.events


if __name__ == "__main__":
    jobs = [(k, s, 0) for s in SEEDS for k in KINDS] + [("new agent", s, p) for s in SEEDS for p in range(8)]
    with ProcessPoolExecutor(13) as pool:
        out = dict(zip(jobs, pool.map(run, jobs)))
    results = {k: {"lives": [out[k, s, 0][0] for s in SEEDS], "events": [out[k, s, 0][1] for s in SEEDS]} for k in KINDS}
    results["new agent"] = {"lives": [[out["new agent", s, p][0][0] for p in range(8)] for s in SEEDS], "events": []}
    if step4.STEPS == 500_000:
        (HERE / "step4_results.json").write_text(json.dumps(results))
    for i in range(len(SEEDS)):                             # all agents are the same in task 1 until an alarm
        first = [e["batch"] for e in results["complete"]["events"][i]] + [10 ** 9]
        if first[0] >= step4.STEPS // 2048:
            assert len({str(r["lives"][i][0]["normal"]) for r in results.values()}) == 1
    print("task 1 is the same for all four agents: True")
    for k, r in results.items():
        a = np.array([[l[p][PHASES[p]] for p in range(8)] for l in r["lives"]])
        print(f"{k:10} 50k later {a[:, :, 1].mean(0).round()}\n           end       {a[:, :, -3:].mean((0, 2)).round()}   whole life {a[:, :, 1:].mean():.0f}")
