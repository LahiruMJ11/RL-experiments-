"""Stage 4, step 2: learn A, then B, then A again, beside a fresh agent that only sees B.

Run:  python step2_a_b_a.py CartPole         (about 1 minute)
      python step2_a_b_a.py HalfCheetah      (about 15 minutes)
"""
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from changes import make_env, ppo, score

CHOSEN = {"CartPole": ["buttons swapped", "reward only on the right side", "state numbers reordered"],
          "HalfCheetah": ["joints 2x weaker", "reward for running backwards", "state numbers reordered"]}
SEEDS = range(10, 20)             # HalfCheetah uses the first 5, because it is slow
TESTS = 25                       # how often each phase is interrupted for a test


class Agent:
    """A PPO agent that can keep learning from one game to the next."""

    def __init__(self, game, seed):
        torch.manual_seed(seed)
        self.game, self.g, self.seed = game, ppo.GAMES[game], seed
        self.rng = np.random.default_rng([seed, 1])
        self.actor, self.critic = ppo.make_networks(game)
        self.optimizer = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=self.g["lr"])

    def learn(self, change, test_on):
        """One phase. Nothing in the agent is reset, and it is not told which game it plays."""
        g = self.g
        envs = gym.vector.SyncVectorEnv(
            [lambda: gym.wrappers.RecordEpisodeStatistics(make_env(self.game, change))] * g["n_envs"],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
        s, _ = envs.reset(seed=self.seed)
        batches = g["steps"] // (g["n_envs"] * g["chunk"])
        test_at = set(np.linspace(0, batches, TESTS + 1).round().astype(int))
        curve = {"step": [], "randomness": [], **{c: [] for c in test_on}}
        for b in range(batches + 1):
            if b in test_at:
                curve["step"].append(b * g["n_envs"] * g["chunk"])
                for c in test_on:
                    curve[c].append(score(self.actor, self.game, c, episodes=5 if self.game == "CartPole" else 3))
            if b == batches:
                break
            data, s, _ = ppo.collect(envs, s, self.actor, self.critic, g["chunk"])
            data["r"] *= g["reward_scale"]
            with torch.no_grad():
                _, entropy = ppo.log_prob_and_entropy(self.actor, data["s"].flatten(0, 1), data["a"].flatten(0, 1))
            curve["randomness"].append(float(entropy))          # how random the policy still is
            ppo.update(self.actor, self.critic, self.optimizer, data, self.rng, g)
            if isinstance(self.actor, ppo.ContinuousActor):
                self.actor.net[0].learn(data["s"].flatten(0, 1))
        return curve


    def make_uncertain(self):
        """More random moves again; the favourite move stays the same."""
        with torch.no_grad():
            if isinstance(self.actor, ppo.ContinuousActor):
                self.actor.log_std.fill_(-0.5)                  # the spread a new agent starts with
            else:
                self.actor[-1].weight *= 0.1
                self.actor[-1].bias *= 0.1


def learn_a(job):
    """Phase A. The dice (random state) are saved too, so the agent can continue in another process."""
    game, seed = job
    agent = Agent(game, seed)
    curve = agent.learn("normal", ["normal"])
    return agent, curve, torch.get_rng_state()


def after_a(job):
    kind, change, seed, (agent, _, dice) = job
    if kind == "fresh":
        agent = Agent(agent.game, seed)                         # same starting weights, only sees B
    else:
        agent = copy.deepcopy(agent)                            # torch shares memory between processes:
        torch.set_rng_state(dice)                               # without a copy, runs overwrite each other
    if kind == "uncertain":
        agent.make_uncertain()
    curves = [agent.learn(change, ["normal", change])]
    if kind == "trained":
        curves.append(agent.learn("normal", ["normal", change]))
    return curves


if __name__ == "__main__":
    game = sys.argv[1] if len(sys.argv) > 1 else "CartPole"
    seeds = SEEDS if game == "CartPole" else SEEDS[:5]
    with ProcessPoolExecutor(12) as pool:
        A = dict(zip(seeds, pool.map(learn_a, [(game, s) for s in seeds])))
        jobs = [(kind, c, s) for kind in ("trained", "fresh", "uncertain") for c in CHOSEN[game] for s in seeds]
        out = dict(zip(jobs, pool.map(after_a, [(*j, A[j[2]]) for j in jobs])))
    results = {c: [{"phases": [A[s][1], *out["trained", c, s]], "fresh": out["fresh", c, s][0],
                    "uncertain": out["uncertain", c, s][0]} for s in seeds] for c in CHOSEN[game]}
    path = Path(__file__).resolve().parent / f"step2_results_{game.lower()}.json"
    path.write_text(json.dumps(results))
    print("saved", path)
