"""Prints the measures of step 2.  Run:  python step2_summary.py CartPole"""
import json
import sys
from pathlib import Path
import numpy as np


def first_step(steps, curve, goal):
    """First test at which the score reaches the goal (nan = never)."""
    hit = np.flatnonzero(np.array(curve) >= goal)
    return steps[hit[0]] if len(hit) else np.nan


def show(name, x):
    print(f"  {name:44} mean {np.nanmean(x):9.1f}   each {[None if np.isnan(v) else round(float(v)) for v in x]}")


if __name__ == "__main__":
    game = sys.argv[1] if len(sys.argv) > 1 else "CartPole"
    results = json.loads((Path(__file__).resolve().parent / f"step2_results_{game.lower()}.json").read_text())
    for change, runs in results.items():
        A1, B, A2 = ([r["phases"][i] for r in runs] for i in range(3))
        F, U = [r["fresh"] for r in runs], [r["uncertain"] for r in runs]
        end = lambda curves, c: np.array([np.mean(p[c][-5:]) for p in curves])       # last 5 tests
        goal_B, goal_A = 0.8 * end(F, change).mean(), 0.8 * end(A1, "normal").mean()
        print(f"\n{change}")
        show("A before the change", end(A1, "normal"))
        show("B right after the change", [p[change][0] for p in B])
        show("B whole phase, trained agent", [np.mean(p[change]) for p in B])
        show("B whole phase, fresh agent", [np.mean(p[change]) for p in F])
        show("B whole phase, made uncertain", [np.mean(p[change]) for p in U])
        show("B at the end, trained agent", end(B, change))
        show("B at the end, fresh agent", end(F, change))
        show("B at the end, made uncertain", end(U, change))
        show(f"steps to reach {goal_B:.0f} on B, trained", [first_step(p["step"], p[change], goal_B) for p in B])
        show(f"steps to reach {goal_B:.0f} on B, fresh", [first_step(p["step"], p[change], goal_B) for p in F])
        show("A tested right after B (forgetting)", [p["normal"][0] for p in A2])
        show(f"steps to reach {goal_A:.0f} on A, first time", [first_step(p["step"], p["normal"], goal_A) for p in A1])
        show(f"steps to reach {goal_A:.0f} on A, second time", [first_step(p["step"], p["normal"], goal_A) for p in A2])
        show("A at the end, second time", end(A2, "normal"))
        print("  randomness at start of B: trained %.2f, fresh %.2f;  lowest in B: trained %.2f, fresh %.2f" % (
            *(np.mean([p["randomness"][0] for p in q]) for q in (B, F)), *(np.mean([min(p["randomness"]) for p in q]) for q in (B, F))))
        print("  B curve, trained:", np.mean([p[change] for p in B], 0).round().astype(int))
        print("  B curve, fresh:  ", np.mean([p[change] for p in F], 0).round().astype(int))
        print("  B curve, uncertain:", np.mean([p[change] for p in U], 0).round().astype(int))
        print("  A during B:      ", np.mean([p["normal"] for p in B], 0).round().astype(int))
        print("  A second time:   ", np.mean([p["normal"] for p in A2], 0).round().astype(int))
