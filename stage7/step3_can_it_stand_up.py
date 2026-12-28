"""Stage 7, step 3: can this robot body stand up from its back at all?

No learning agent here. The computer searches for a list of motor pushes (4 seconds, a new push every 0.2 seconds)
that ends with the robot on its feet: try 200 lists, keep the best 20, try 200 similar ones, and so on.
Run:  python step3_can_it_stand_up.py     (about 1 minute)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from step1_flipping import HERE, make_env

STEPS, HOLD, ROUNDS, TRIES, BEST = 80, 4, 40, 200, 20


def play(env, pushes, start):
    u = env.unwrapped
    u.set_state(*start)
    up = []
    for t in range(STEPS):
        u.do_simulation(pushes[t // HOLD], u.frame_skip)
        up.append(np.cos(u.data.qpos[2]))
    return np.array(up)


def search(seed):
    env, dice = make_env("HalfCheetah"), np.random.default_rng(seed)
    env.reset(seed=seed)
    u = env.unwrapped
    q = u.data.qpos.copy()
    q[2] = np.pi
    start = (q, u.data.qvel * 0)
    for _ in range(40):                                     # first let it fall and lie still
        u.set_state(*start) if _ == 0 else None
        u.do_simulation(np.zeros(6), u.frame_skip)
    start = (u.data.qpos.copy(), u.data.qvel.copy() * 0)
    lying = float(np.cos(start[0][2]))
    middle, spread, history = np.zeros((STEPS // HOLD, 6)), np.ones((STEPS // HOLD, 6)), []
    for _ in range(ROUNDS):
        lists = np.clip(middle + spread * dice.normal(size=(TRIES, *middle.shape)), -1, 1)
        ups = np.array([play(env, p, start) for p in lists])
        points = ups[:, -20:].mean(1) + 0.2 * ups.max(1)    # upright during the last second
        good = lists[np.argsort(points)[-BEST:]]
        middle, spread = good.mean(0), good.std(0) + 0.05
        i = int(points.argmax())
        history.append((float(ups[i, -20:].mean()), lists[i].tolist()))
    best = max(history, key=lambda h: h[0])
    return {"lying": lying, "best": best[0], "pushes": best[1], "start": [x.tolist() for x in start]}


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        out = list(pool.map(search, range(12)))
    (HERE / "step3_results.json").write_text(json.dumps(out))
    print("body position when lying still (1 = on its feet, -1 = on its back):", np.round([o["lying"] for o in out], 2))
    print("best position in the last second:                                 ", np.round([o["best"] for o in out], 2))
