"""Stage 6, step 1c: can a reused skill stay young?

Whenever a saved copy is used again, its actor is first shrunk a little (x 0.8), with or without more exploration.
Same seeds as step 1b, so every run can be compared with its twin there.
Run after step1b_fixed_memory.py:  python step1c_gentle_repair.py     (about 10 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import step1b_fixed_memory as step1b
from step1b_fixed_memory import GAME, HERE, PHASES, SEEDS, FixedMemory, step4
from step4_many_changes import shrink

GENTLE = 0.8                                                # stage 5, step 3c: this keeps the skill


class GentleMemory(FixedMemory):
    explore = False

    def before_batch(self):
        decisions = len(self.events)
        super().before_batch()
        if len(self.events) > decisions and self.now is not None:      # a saved copy was just chosen
            shrink(self.agent, GENTLE)
            if self.explore:                                # halfway back to the spread of a new agent
                spread = self.agent.actor.log_std
                with torch.no_grad():
                    spread.copy_((spread - 0.5) / 2)
                self.agent.optimizer.state.pop(spread, None)


class GentleExploringMemory(GentleMemory):
    explore = True


NEW = {"gentle shrink": GentleMemory, "gentle shrink + explore": GentleExploringMemory}
step1b.KINDS.update(NEW)

if __name__ == "__main__":
    jobs = [(k, s) for s in SEEDS for k in NEW]
    with ProcessPoolExecutor(13) as pool:
        out = dict(zip(jobs, pool.map(step1b.run, jobs)))
    results = {k: {"lives": [out[k, s][0] for s in SEEDS], "events": [out[k, s][1] for s in SEEDS]} for k in NEW}
    if step4.STEPS == 500_000:
        (HERE / "step1c_results.json").write_text(json.dumps(results))
        old = json.loads((HERE / "step1b_results.json").read_text())["memory"]["lives"]
        for r in results.values():                          # before the first reuse, nothing may differ
            assert all(a[p][PHASES[p]] == b[p][PHASES[p]] for a, b in zip(r["lives"], old) for p in (0, 1))
        print("tasks 1 and 2 are identical to step 1b: True")
    for k, r in results.items():
        a = np.array([[l[p][PHASES[p]] for p in range(6)] for l in r["lives"]])
        print(f"{k}\n  end of each task {a[:, :, -3:].mean((0, 2)).round()}   whole life {a[:, :, 1:].mean():.0f}")
