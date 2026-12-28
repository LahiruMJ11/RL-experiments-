"""Stage 6, step 2: does the memory agent also work when the change is not a complete reversal?

normal -> weaker joints -> normal -> state numbers reordered -> weaker joints -> state numbers reordered
500,000 steps each, and nobody tells the agent. The rules are exactly those of step 1; the seeds are new.
Run:  python step2_harder_changes.py     (about 17 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import step1b_fixed_memory as step1b
from step1b_fixed_memory import HERE, step4
from step1c_gentle_repair import GentleMemory

WEAK, MIXED = "joints 2x weaker", "state numbers reordered"
PHASES = ["normal", WEAK, "normal", MIXED, WEAK, MIXED]
SEEDS = range(30, 40)
step4.GAMES = ["normal", WEAK, MIXED]                       # every test plays all three
step1b.PHASES = PHASES


class Plain:
    """Never does anything special."""

    def __init__(self, agent):
        self.events = []

    def before_batch(self):
        pass

    def after_batch(self, reward):
        pass


KINDS = {"memory + gentle shrink": GentleMemory, "no memory": step1b.NoMemory, "plain": Plain}
step1b.KINDS.update(KINDS)

if __name__ == "__main__":
    jobs = [(k, s) for s in SEEDS for k in KINDS]
    with ProcessPoolExecutor(13) as pool:
        out = dict(zip(jobs, pool.map(step1b.run, jobs)))
    results = {k: {"lives": [out[k, s][0] for s in SEEDS], "events": [out[k, s][1] for s in SEEDS]} for k in KINDS}
    if step4.STEPS == 500_000:
        (HERE / "step2_results.json").write_text(json.dumps(results))
    per_phase = step4.STEPS // 2048
    for k, r in results.items():
        a = np.array([[l[p][PHASES[p]] for p in range(6)] for l in r["lives"]])
        print(f"\n{k}\n  just after the change     {a[:, :, 0].mean(0).round()}\n  50,000 steps later        {a[:, :, 1].mean(0).round()}")
        print(f"  end of each task          {a[:, :, -3:].mean((0, 2)).round()}   whole life {a[:, :, 1:].mean():.0f}")
        for s, events in zip(SEEDS, r["events"]):
            print("  seed", s, [(e["batch"] // per_phase + 1, e["batch"] % per_phase, e["decision"], np.round(e.get("earned", []), 1).tolist()) for e in events])
