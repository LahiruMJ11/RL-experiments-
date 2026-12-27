"""Was exploration the problem? Same as step 2, but the policy is made uncertain when B starts.

Run after step2_a_b_a.py:  python step2b_uncertain_again.py
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from step2_a_b_a import SEEDS, Agent

HERE = Path(__file__).resolve().parent
CHANGES = ["buttons swapped", "state numbers reordered"]


def run(job):
    change, seed = job
    agent = Agent("CartPole", seed)
    A = agent.learn("normal", ["normal", change])
    with torch.no_grad():                       # logits / 10: same favourite move, much less certain
        agent.actor[-1].weight *= 0.1
        agent.actor[-1].bias *= 0.1
    return change, seed, A, agent.learn(change, ["normal", change])


if __name__ == "__main__":
    old = json.loads((HERE / "step2_results_cartpole.json").read_text())
    with ProcessPoolExecutor(10) as pool:
        out = list(pool.map(run, [(c, s) for c in CHANGES for s in SEEDS]))
    (HERE / "step2b_results.json").write_text(json.dumps({c: [B for d, _, _, B in out if d == c] for c in CHANGES}))
    assert all(A["normal"] == old[c][s - SEEDS[0]]["phases"][0]["normal"] for c, s, A, _ in out)   # same agents as before
    for change in CHANGES:
        rows = {"trained, unchanged": [r["phases"][1] for r in old[change]],
                "trained, made uncertain": [B for c, _, _, B in out if c == change],
                "fresh": [r["fresh"] for r in old[change]]}
        print(f"\n{change}")
        for name, runs in rows.items():
            first = [next((x for x, y in zip(r["step"], r[change]) if y >= 400), None) for r in runs]
            print(f"  {name:24} whole phase {np.mean([np.mean(r[change]) for r in runs]):4.0f}   "
                  f"randomness at start {np.mean([r['randomness'][0] for r in runs]):.2f}   "
                  f"end {[round(np.mean(r[change][-5:])) for r in runs]}\n{'':27}first test at 400+: {first}")
