"""Was the constant shrink too weak in step 4? Two stronger values, and more seeds for two old ones.

Run after step4_many_changes.py:  python step4b_stronger_shrink.py     (about 3 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from step4_many_changes import HERE, average, run

if __name__ == "__main__":
    jobs = [("constant", w, s, 4) for w in (3.0, 10.0) for s in (0, 1, 2)]
    jobs += [("constant", w, s, 4) for w in (0.03, 1.0) for s in (3, 4, 5)]
    with ProcessPoolExecutor(12) as pool:
        out = dict(zip(jobs, pool.map(run, jobs)))
    results = {str(w): [average(life) for (_, x, _, _), life in out.items() if x == w] for w in (3.0, 10.0, 0.03, 1.0)}
    (HERE / "step4b_results.json").write_text(json.dumps(results))
    for w, v in results.items():
        print(f"strength {w:5}: average score over 4 phases {np.mean(v):6.0f}   each {np.round(v)}")
