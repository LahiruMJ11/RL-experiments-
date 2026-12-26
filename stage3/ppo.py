"""Stage 3b: PPO for games with buttons or continuous moves.

Run:  python ppo.py            CartPole
      python ppo.py Acrobot    LunarLander, Pendulum, Hopper or HalfCheetah
"""
import math
import sys
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

LAMBDA = 0.95
CLIP = 0.2                    # keep the ratio between 0.8 and 1.2
VALUE_COEF = 0.5

# steps = total over all games.  One batch = n_envs games x chunk steps.
# epochs = how often each batch is reused.  entropy = bonus for staying random.
# reward_scale makes big rewards smaller for training only; scores are never scaled.
GAMES = {
    "CartPole": dict(id="CartPole-v1", steps=100_000, n_envs=4, chunk=128, minibatch=128,
                     lr=2.5e-3, gamma=0.99, reward_scale=1.0, epochs=4, entropy=0.01),
    "Acrobot": dict(id="Acrobot-v1", steps=200_000, n_envs=8, chunk=128, minibatch=128,
                    lr=2.5e-3, gamma=0.99, reward_scale=1.0, epochs=4, entropy=0.01),
    "LunarLander": dict(id="LunarLander-v3", steps=500_000, n_envs=8, chunk=256, minibatch=128,
                        lr=2.5e-3, gamma=0.99, reward_scale=0.1, epochs=4, entropy=0.01),
    # continuous moves
    "Pendulum": dict(id="Pendulum-v1", steps=200_000, n_envs=8, chunk=256, minibatch=128,
                     lr=1e-3, gamma=0.9, reward_scale=0.1, epochs=10, entropy=0.0),
    "Hopper": dict(id="Hopper-v5", steps=1_000_000, n_envs=8, chunk=256, minibatch=128,
                   lr=3e-4, gamma=0.99, reward_scale=0.1, epochs=10, entropy=0.0),
    "HalfCheetah": dict(id="HalfCheetah-v5", steps=1_000_000, n_envs=8, chunk=256, minibatch=128,
                        lr=1e-3, gamma=0.99, reward_scale=0.1, epochs=10, entropy=0.0),
}


def make_net(n_inputs, n_outputs):
    return nn.Sequential(
        nn.Linear(n_inputs, 64), nn.Tanh(),
        nn.Linear(64, 64), nn.Tanh(),
        nn.Linear(64, n_outputs),
    )


class Normalizer(nn.Module):
    """Rescales every state number to about -3..3, using the average and spread seen so far."""

    def __init__(self, n):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(0.0))

    def forward(self, s):
        return ((s - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10, 10)

    def learn(self, s):
        n, total = len(s), self.count + len(s)
        gap = s.mean(0) - self.mean
        self.var = (self.var * self.count + s.var(0) * n + gap ** 2 * self.count * n / total) / total
        self.mean, self.count = self.mean + gap * n / total, total


class ContinuousActor(nn.Module):
    """Outputs the middle (mean) of a bell curve for every joint. The spread is learned too."""

    def __init__(self, norm, n_inputs, n_joints, high):
        super().__init__()
        self.net = nn.Sequential(norm, *make_net(n_inputs, n_joints))
        self.log_std = nn.Parameter(torch.full((n_joints,), -0.5))      # spread = exp(-0.5) = 0.61
        self.high = high                                                # strongest push allowed

    def forward(self, s):
        return self.net(s)


def make_networks(game):
    env = gym.make(GAMES[game]["id"])
    n_inputs, moves = env.observation_space.shape[0], env.action_space
    if isinstance(moves, gym.spaces.Discrete):
        return make_net(n_inputs, int(moves.n)), make_net(n_inputs, 1)
    norm = Normalizer(n_inputs)                                         # shared by both networks
    actor = ContinuousActor(norm, n_inputs, moves.shape[0], float(moves.high[0]))
    return actor, nn.Sequential(norm, *make_net(n_inputs, 1))


def draw_move(actor, s):
    """A random move from the policy."""
    if isinstance(actor, ContinuousActor):
        mean = actor(s)
        return mean + actor.log_std.exp() * torch.randn_like(mean)      # a point on the bell curve
    return torch.multinomial(torch.log_softmax(actor(s), dim=1).exp(), 1).squeeze(1)


def best_move(actor, s):
    """The most likely move for one state, ready for env.step()."""
    with torch.no_grad():
        out = actor(torch.as_tensor(s, dtype=torch.float32))
    return for_env(actor, out) if isinstance(actor, ContinuousActor) else int(out.argmax())


def for_env(actor, a):
    """The policy works in -1..1; the game wants its own range."""
    a = a.numpy()
    return np.clip(a, -1, 1) * actor.high if isinstance(actor, ContinuousActor) else a


def log_prob_and_entropy(actor, s, a):
    """How likely was move a in state s, and how random is the policy there?"""
    if isinstance(actor, ContinuousActor):
        std = actor.log_std.exp()
        log_prob = -0.5 * ((a - actor(s)) / std) ** 2 - actor.log_std - 0.5 * math.log(2 * math.pi)
        entropy = actor.log_std + 0.5 + 0.5 * math.log(2 * math.pi)
        return log_prob.sum(dim=1), entropy.sum()                       # add up the joints
    log_probs = torch.log_softmax(actor(s), dim=1)
    log_prob = log_probs.gather(1, a[:, None]).squeeze(1)
    return log_prob, -(log_probs.exp() * log_probs).sum(dim=1).mean()


def collect(envs, s, actor, critic, chunk):
    """Play chunk steps in every game with the current policy."""
    keys = ("s", "a", "log_prob", "r", "value", "next_value", "terminated", "done")
    data, finished = {k: [] for k in keys}, []
    for _ in range(chunk):
        with torch.no_grad():
            obs = torch.from_numpy(s).float()
            a = draw_move(actor, obs)                               # one move per game
            log_prob, _ = log_prob_and_entropy(actor, obs, a)
            s_next, r, terminated, truncated, info = envs.step(for_env(actor, a))
            done = terminated | truncated

            # a finished game restarts at once, so its true last state is kept in info
            true_next = s_next.copy()
            for i in np.flatnonzero(done):
                true_next[i] = info["final_obs"][i]
                finished.append(info["final_info"]["episode"]["r"][i])

            step = (obs, a, log_prob, torch.tensor(r),
                    critic(obs).squeeze(1), critic(torch.from_numpy(true_next).float()).squeeze(1),
                    torch.tensor(terminated), torch.tensor(done))
        for k, x in zip(keys, step):
            data[k].append(x if k in ("s", "a") else x.float())
        s = s_next
    return {k: torch.stack(x) for k, x in data.items()}, s, finished


def gae(d, gamma):
    """Advantage of every step, working backwards."""
    # delta = what happened - what the critic expected
    delta = d["r"] + gamma * d["next_value"] * (1 - d["terminated"]) - d["value"]
    A, out = torch.zeros_like(delta[0]), []
    for t in reversed(range(len(delta))):
        A = delta[t] + gamma * LAMBDA * (1 - d["done"][t]) * A       # cut where a game ended
        out.append(A)
    return torch.stack(out[::-1])


def ppo_loss(actor, critic, s, a, old_log_prob, A, value_target, entropy_coef):
    log_prob, entropy = log_prob_and_entropy(actor, s, a)

    ratio = torch.exp(log_prob - old_log_prob)                       # new chance / old chance
    clipped = torch.clamp(ratio, 1 - CLIP, 1 + CLIP)
    policy_loss = -torch.min(ratio * A, clipped * A).mean()

    value_loss = ((critic(s).squeeze(1) - value_target) ** 2).mean()
    return policy_loss + VALUE_COEF * value_loss - entropy_coef * entropy


def update(actor, critic, optimizer, d, rng, g):
    """Learn from one batch, going over it several times. g = the settings of the game."""
    A = gae(d, g["gamma"])
    value_target = A + d["value"]
    s, a, old, A, value_target = (x.flatten(0, 1) for x in
                                  (d["s"], d["a"], d["log_prob"], A, value_target))
    for _ in range(g["epochs"]):
        order = torch.from_numpy(rng.permutation(len(a)))
        for i in order.split(g["minibatch"]):
            A_i = (A[i] - A[i].mean()) / (A[i].std() + 1e-8)
            loss = ppo_loss(actor, critic, s[i], a[i], old[i], A_i, value_target[i], g["entropy"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
            optimizer.step()


def train(steps=None, seed=0, game="CartPole"):
    g = GAMES[game]
    steps = steps or g["steps"]
    envs = gym.make_vec(g["id"], num_envs=g["n_envs"], vectorization_mode="sync",
                        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
                        wrappers=[gym.wrappers.RecordEpisodeStatistics])
    rng = np.random.default_rng([seed, 1])
    torch.manual_seed(seed)
    actor, critic = make_networks(game)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=g["lr"])

    scores, batch = [], g["n_envs"] * g["chunk"]                     # (step, score) per game
    s, _ = envs.reset(seed=seed)
    for step in range(batch, steps + 1, batch):
        data, s, finished = collect(envs, s, actor, critic, g["chunk"])
        data["r"] *= g["reward_scale"]
        update(actor, critic, optimizer, data, rng, g)
        if isinstance(actor, ContinuousActor):
            actor.net[0].learn(data["s"].flatten(0, 1))              # update the average and spread
        scores += [(step, float(x)) for x in finished]               # the data is thrown away
    return actor, scores


def evaluate(actor, episodes=20, game="CartPole"):
    """Average score with the most likely move and no learning."""
    env, totals = gym.make(GAMES[game]["id"]), []
    for ep in range(episodes):
        s, done, total = env.reset(seed=10_000 + ep)[0], False, 0.0
        while not done:
            s, r, terminated, truncated, _ = env.step(best_move(actor, s))
            total, done = total + r, terminated or truncated
        totals.append(total)
    return np.mean(totals)


if __name__ == "__main__":
    game = sys.argv[1] if len(sys.argv) > 1 else "CartPole"
    if game not in GAMES:
        sys.exit(f"choose one of: {', '.join(GAMES)}")
    actor, scores = train(game=game)
    tenth = GAMES[game]["steps"] // 10
    for start in range(0, 10 * tenth, tenth):
        part = [x for step, x in scores if start < step <= start + tenth]
        print(f"steps {start:>7}-{start + tenth:<8} games {len(part):>4}  mean score {np.mean(part):7.1f}")
    print(f"trained agent: {evaluate(actor, game=game):.0f}")
