"""Stage 6, step 3b: recognise old tasks correctly.

A saved copy is now tried from a standing start (the games are reset first), and it fits only if it earns
at least half of its usual reward. When no copy fits: strong shrink + explore + new normalizer (step 3a).
The limit was chosen on practice seeds 0-4: right copies earned 66% or more, wrong copies 22% or less.
Tested on both sequences, with the seeds used there before.
Run after steps 1c and 3a:  python step3b_fair_tryout.py     (about 12 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import step2_harder_changes as step2
from step1b_fixed_memory import GAME, HERE, Agent, ppo, step4
from step3a_reset_normalizer import ResetNormalizer

FITS = 0.5
BACKWARD = "reward for running backwards"
SEQUENCES = {"harder changes": (step2.PHASES, range(30, 40)),
             "forward and backward": (["normal", BACKWARD] * 3, range(20, 30))}


class FairMemory(ResetNormalizer):
    def fitting(self):
        return [i for i, s in enumerate(self.skills) if self.earned[i] >= FITS * abs(s["usual"])]


def run(job):
    sequence, seed = job
    phases = SEQUENCES[sequence][0]
    step4.GAMES = list(dict.fromkeys(phases))               # the tests play every game of this sequence
    agent = Agent(GAME, seed)
    memory, play = FairMemory(agent), ppo.collect

    def watched_play(envs, s, *rest):
        memory.before_batch()
        if memory.trying is not None:
            s, _ = envs.reset()                             # every copy starts standing
        result = play(envs, s, *rest)
        memory.after_batch(float(result[0]["r"].mean()))
        return result

    step4.real_collect = watched_play
    life = [step4.learn(agent, game) for game in phases]
    step4.real_collect = ppo.collect = play
    return life, memory.events


if __name__ == "__main__":
    jobs = [(q, s) for i in range(10) for q, (_, seeds) in SEQUENCES.items() for s in [seeds[i]]]
    with ProcessPoolExecutor(13) as pool:
        out = dict(zip(jobs, pool.map(run, jobs)))
    results = {q: {"lives": [out[q, s][0] for s in seeds], "events": [out[q, s][1] for s in seeds]}
               for q, (_, seeds) in SEQUENCES.items()}
    if step4.STEPS == 500_000:
        (HERE / "step3b_results.json").write_text(json.dumps(results))
    for q, r in results.items():
        phases, seeds = SEQUENCES[q]
        a = np.array([[l[p][phases[p]] for p in range(6)] for l in r["lives"]])
        print(f"\n{q}\n  50,000 steps after the change {a[:, :, 1].mean(0).round()}")
        print(f"  end of each task {a[:, :, -3:].mean((0, 2)).round()}   whole life {a[:, :, 1:].mean():.0f}")
        for s, events in zip(seeds, r["events"]):
            print("  seed", s, [(e["batch"] // 244 + 1, e["batch"] % 244, e["decision"], np.round(np.array(e["earned"]) / e["usual"], 2).tolist()) for e in events])
