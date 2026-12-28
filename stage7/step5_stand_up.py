"""Stage 7, step 5: correct the body angle, then let the robot learn to stand up and keep running.

The simulator keeps counting the angle: after one full turn it says 6.28 instead of 0. Two corrections:
  wrapped    the angle always stays between -3.14 and 3.14
  sin + cos  two numbers instead of the angle: the same after every turn, and no jump (18 numbers in total)
Part 1: one network learns running and standing up together (half of the starts on the back, angle reward).
Part 2: two skills. One learns only to stand up, one learns only to run; the tilt decides which one plays.
Tested in the original game, with the original score.
Run:  python step5_stand_up.py     (about 5 minutes)
"""
import json
from concurrent.futures import ProcessPoolExecutor
import gymnasium as gym
import numpy as np
import torch
from step1_flipping import HERE, SEEDS, ppo, step2_a_b_a

SEES = {"raw": lambda s: s,
        "wrapped": lambda s: np.r_[s[0], (s[1] + np.pi) % (2 * np.pi) - np.pi, s[2:]],
        "sin + cos": lambda s: np.r_[s[0], np.sin(s[1]), np.cos(s[1]), s[2:]]}


class See(gym.ObservationWrapper):
    def __init__(self, env, how):
        super().__init__(env)
        self.how = SEES[how]
        n = len(self.how(np.zeros(17)))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float64)

    def observation(self, s):
        return self.how(s)


for how in SEES:                                            # one game for every way of seeing the angle
    gym.register(f"Cheetah {how}".replace(" ", "_").replace("+", "and") + "-v0",
                 entry_point=lambda how=how, **kw: See(gym.make("HalfCheetah-v5", **kw), how))
    ppo.GAMES[how] = {**ppo.GAMES["HalfCheetah"], "id": f"Cheetah {how}".replace(" ", "_").replace("+", "and") + "-v0"}


class Train(gym.Wrapper):
    """lesson "both": run + angle reward; "run": the same, but always starts standing; "stand up": only the angle counts."""

    def __init__(self, env, lesson, seed):
        super().__init__(env)
        self.on_back = {"both": 0.5, "run": 0.0, "stand up": 1.0}[lesson]
        self.lesson, self.dice, self.t = lesson, np.random.default_rng(seed), 0

    def reset(self, **kw):
        s, info = self.env.reset(**kw)
        self.t = 0
        return (lie_down(self.env), info) if self.dice.random() < self.on_back else (s, info)

    def step(self, a):
        s, r, terminated, truncated, info = self.env.step(a)
        self.t += 1
        tilt = np.cos(self.env.unwrapped.data.qpos[2])
        if self.lesson == "stand up":
            return s, tilt, terminated, truncated or self.t >= 200, info        # short episodes: 10 seconds
        return s, r + tilt, terminated, truncated, info


def lie_down(env):
    u = env.unwrapped
    q = u.data.qpos.copy()
    q[2] = np.pi
    u.set_state(q, u.data.qvel.copy())
    while not isinstance(env, See):
        env = env.env
    return env.observation(u._get_obs())


def learn(job):
    how, lesson, seed = job
    numbers = iter(range(1000 * seed, 1000 * seed + 100))
    step2_a_b_a.make_env = lambda game, change: Train(gym.make(ppo.GAMES[game]["id"]), lesson, next(numbers))
    step2_a_b_a.score = lambda *a, **k: 0.0                 # tested at the end only
    agent = step2_a_b_a.Agent(how, seed)
    agent.learn("normal", ["normal"])
    return agent.actor.state_dict()


def examine(how, runner, helper=None, on_back=False, episodes=5):
    """If there is a helper, it takes over when the robot is upside down, until it stands well again."""
    env, scores, stands = gym.make(ppo.GAMES[how]["id"]), [], []
    for ep in range(episodes):
        s, _ = env.reset(seed=10_000 + ep)
        if on_back:
            s = lie_down(env)
        total, up, helping = 0.0, [], False
        for _ in range(1000):
            tilt = np.cos(env.unwrapped.data.qpos[2])
            helping = helper is not None and (tilt < 0 or (helping and tilt < 0.8))
            s, r, *_ = env.step(ppo.best_move(helper if helping else runner, s))
            total += r
            up.append(np.cos(env.unwrapped.data.qpos[2]) > 0)
        scores.append(total), stands.append(np.mean(up[-100:]) > 0.5)
    return float(np.mean(scores)), float(np.mean(stands))


def actor(how, weights):
    a = ppo.make_networks(how)[0]
    a.load_state_dict(weights)
    return a


def test(job):
    how, runner, helper = job
    runner, helper = actor(how, runner), helper and actor(how, helper)
    return [*examine(how, runner, helper), *examine(how, runner, helper, on_back=True)]


if __name__ == "__main__":
    jobs = [(h, l, s) for s in SEEDS for h, l in [("raw", "both"), ("wrapped", "both"), ("sin + cos", "both"), ("sin + cos", "run"), ("sin + cos", "stand up")]]
    with ProcessPoolExecutor(13) as pool:
        W = dict(zip(jobs, pool.map(learn, jobs)))
        tests = {f"one network, {h}": [(h, W[h, "both", s], None) for s in SEEDS] for h in SEES}
        tests["runner alone, sin + cos"] = [("sin + cos", W["sin + cos", "run", s], None) for s in SEEDS]
        tests["stand-up skill alone"] = [("sin + cos", W["sin + cos", "stand up", s], None) for s in SEEDS]
        tests["two skills, sin + cos"] = [("sin + cos", W["sin + cos", "run", s], W["sin + cos", "stand up", s]) for s in SEEDS]
        results = {k: list(pool.map(test, v)) for k, v in tests.items()}
    torch.save(W, HERE / "step5_skills.pt")
    (HERE / "step5_results.json").write_text(json.dumps(results))
    for k, r in results.items():
        a = np.array(r)
        print(f"{k:26} starts standing: score {a[:, 0].mean():5.0f}   starts on its back: score {a[:, 2].mean():5.0f}, on its feet at the end {a[:, 3].mean():4.0%}",
              "each", (a[:, 3] * 100).astype(int), a[:, 2].round().astype(int))
