"""Stage 8, step 1: after the sensors change, is it the network or the old normalizer that stops the learning?

A robot learns with normal sensors, then its sensors change. We continue in six ways:
    network:     keep | shrink (x0.4, and explore again) | completely new
    normalizer:  old  | new
Run:  python step1_six_boxes.py HalfCheetah     (or Hopper, Walker)
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage3"))
import ppo

ppo.GAMES["Walker"] = {**ppo.GAMES["Hopper"], "id": "Walker2d-v5"}
BEFORE = int(os.environ.get("BEFORE", 1_000_000))           # steps with normal sensors
AFTER = int(os.environ.get("AFTER", 500_000))               # steps with changed sensors
TESTS, EPISODES = 10, 5                                     # tests after the change, games per test
SEEDS = range(60, 60 + int(os.environ.get("N_SEEDS", 10)))
WORKERS = int(os.environ.get("WORKERS", 8))                 # about half of the cores: keeps the Mac cool

NETWORKS, NORMALIZERS = ["keep", "shrink", "new"], ["old", "new"]
BOXES = [(net, norm) for net in NETWORKS for norm in NORMALIZERS]
PLAN = {"offset": BOXES, "wrong scale": BOXES,              # the two real tests
        "no change": BOXES[4:], "reordered": BOXES[4:]}     # two checks, only with a new network


def sensor_change(name, n, seed):
    """Every seed gets its own random change."""
    rng = np.random.default_rng([seed, 8])
    if name == "offset":                                    # as in arXiv 2610.01583
        shift = rng.normal(0, 0.5, n)
        return lambda s: s + shift
    if name == "wrong scale":                               # each sensor up to 10x too small or too big
        factor = 10 ** rng.uniform(-1, 1, n)
        return lambda s: s * factor
    if name == "reordered":
        return lambda s: s[::-1].copy()
    return lambda s: s


def make_envs(game, change, count):
    def one():
        env = gym.make(ppo.GAMES[game]["id"])
        env = gym.wrappers.TransformObservation(env, change, env.observation_space)
        return gym.wrappers.RecordEpisodeStatistics(env)
    return gym.vector.SyncVectorEnv([one] * count, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def test(actor, game, change):
    """Average score of the most likely moves, and how many robots end upside down (HalfCheetah only)."""
    envs = make_envs(game, change, EPISODES)
    s, _ = envs.reset(seed=10_000)
    total, playing, down = np.zeros(EPISODES), np.ones(EPISODES, bool), np.zeros(EPISODES, bool)
    while playing.any():
        with torch.no_grad():
            a = actor(torch.from_numpy(s).float())
        if game == "HalfCheetah":
            down = np.array([np.cos(e.unwrapped.data.qpos[2]) < 0 for e in envs.envs])
        s, r, terminated, truncated, _ = envs.step(ppo.for_env(actor, a))
        total += r * playing
        playing &= ~(terminated | truncated)
    envs.close()
    return float(total.mean()), float(down.mean())


def learn(agent, game, change, steps, seed, tests):
    actor, critic, optimizer = agent
    g = ppo.GAMES[game]
    envs, batch = make_envs(game, change, g["n_envs"]), g["n_envs"] * g["chunk"]
    rng = np.random.default_rng([seed, 1])
    torch.manual_seed(seed)
    s, _ = envs.reset(seed=seed)
    curve = [test(actor, game, change)] if tests else []
    n = steps // batch
    when = set(np.linspace(0, n, tests + 1).round().astype(int)[1:]) if tests else set()
    for i in range(1, n + 1):
        data, s, _ = ppo.collect(envs, s, actor, critic, g["chunk"])
        data["r"] *= g["reward_scale"]
        ppo.update(actor, critic, optimizer, data, rng, g)
        actor.net[0].learn(data["s"].flatten(0, 1))
        if i in when:
            curve.append(test(actor, game, change))
    envs.close()
    return curve


def new_agent(game, seed):
    torch.manual_seed(seed)
    actor, critic = ppo.make_networks(game)
    return actor, critic, torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=ppo.GAMES[game]["lr"])


def make_box(old, game, network, normalizer, seed):
    """The agent that continues after the change."""
    fresh = new_agent(game, seed + 5000)
    if network == "new":
        agent = fresh
        if normalizer == "old":
            agent[0].net[0].load_state_dict(old[0].net[0].state_dict())
        return agent
    new_norm = copy.deepcopy(fresh[0].net[0].state_dict())
    agent = copy.deepcopy(old)                              # copied together, so everything stays connected
    actor, _, optimizer = agent
    if network == "shrink":
        with torch.no_grad():
            for w in actor.net.parameters():
                w *= 0.4
                optimizer.state.pop(w, None)
            actor.log_std.fill_(-0.5)
            optimizer.state.pop(actor.log_std, None)
    if normalizer == "new":
        actor.net[0].load_state_dict(new_norm)
    return agent


def learn_first(job):
    game, seed = job
    agent = new_agent(game, seed)
    learn(agent, game, sensor_change("no change", 0, 0), BEFORE, seed, 0)
    return agent, test(agent[0], game, sensor_change("no change", 0, 0))


def run(job):
    game, change, network, normalizer, seed, old = job
    torch.set_num_threads(1)
    agent = make_box(old, game, network, normalizer, seed)
    n = len(old[0].net[0].mean)
    return learn(agent, game, sensor_change(change, n, seed), AFTER, seed + 1000, TESTS)


if __name__ == "__main__":
    game, start = sys.argv[1], time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        first = dict(zip(SEEDS, pool.map(learn_first, [(game, s) for s in SEEDS])))
        print(f"{game}: first {BEFORE} steps done after {time.time() - start:.0f} s, scores",
              [round(first[s][1][0]) for s in SEEDS], flush=True)
        keys = [(c, net, norm, s) for s in SEEDS for c, boxes in PLAN.items() for net, norm in boxes]
        out = dict(zip(keys, pool.map(run, [(game, *k, first[k[3]][0]) for k in keys])))
    results = {"before": [first[s][1] for s in SEEDS],
               "after": {c: {f"{net} network, {norm} normalizer": [out[c, net, norm, s] for s in SEEDS]
                             for net, norm in boxes} for c, boxes in PLAN.items()}}
    if BEFORE == 1_000_000 and AFTER == 500_000 and len(SEEDS) == 10:
        (HERE / f"step1_{game}.json").write_text(json.dumps(results))
    for c, boxes in results["after"].items():
        print(c)
        for name, lives in boxes.items():
            a = np.array(lives)[:, 1:, 0]
            print(f"  {name:32s} whole {a.mean():6.0f}   end {a[:, -3:].mean():6.0f}")
    print(f"{(time.time() - start) / 60:.1f} minutes")
