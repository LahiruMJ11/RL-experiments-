"""Stage 6, step 3a: is the old normalizer the reason why the reordered numbers are learned so badly?

The whole sequence of step 2 again, with the same seeds. Only one thing differs: what happens when no saved copy fits.
Run after step2_harder_changes.py:  python step3a_reset_normalizer.py     (about 11 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from step2_harder_changes import HERE, PHASES, SEEDS, GentleMemory, step1b, step4
from step1b_fixed_memory import GAME, ppo


def reset_normalizer(agent):
    """The actor and the critic share one normalizer, so this changes what both of them see."""
    new = ppo.make_networks(GAME)[0].net[0]
    agent.actor.net[0].load_state_dict(new.state_dict())


class ResetNormalizer(GentleMemory):
    """No copy fits: strong shrink + explore as before, and also a new normalizer."""

    def repair(self):
        reset_normalizer(self.agent)

    def before_batch(self):
        decisions = len(self.events)
        super().before_batch()
        if len(self.events) > decisions and self.now is None:
            self.repair()


class AllNew(ResetNormalizer):
    """No copy fits: start with completely new networks. This shows how much is possible."""

    def repair(self):
        actor, critic = ppo.make_networks(GAME)
        self.agent.actor.load_state_dict(actor.state_dict())
        self.agent.critic.load_state_dict(critic.state_dict())
        self.agent.optimizer.state.clear()


KINDS = {"shrink + new normalizer": ResetNormalizer, "all new": AllNew}
step1b.KINDS.update(KINDS)

if __name__ == "__main__":
    jobs = [(k, s) for s in SEEDS for k in KINDS]
    with ProcessPoolExecutor(13) as pool:
        out = dict(zip(jobs, pool.map(step1b.run, jobs)))
    results = {k: {"lives": [out[k, s][0] for s in SEEDS], "events": [out[k, s][1] for s in SEEDS]} for k in KINDS}
    if step4.STEPS == 500_000:
        (HERE / "step3a_results.json").write_text(json.dumps(results))
        old = json.loads((HERE / "step2_results.json").read_text())["memory + gentle shrink"]
        for r in results.values():                          # nothing may differ before the first "new" decision
            for a, b, events in zip(r["lives"], old["lives"], old["events"]):
                first = min(e["batch"] for e in events if e["decision"] == "new") // (step4.STEPS // 2048)
                assert all(a[p][PHASES[p]] == b[p][PHASES[p]] for p in range(first))
        print("identical to step 2 until the first new decision: True")
    for k, r in results.items():
        a = np.array([[l[p][PHASES[p]] for p in range(6)] for l in r["lives"]])
        print(f"{k}\n  end of each task {a[:, :, -3:].mean((0, 2)).round()}   whole life {a[:, :, 1:].mean():.0f}")
