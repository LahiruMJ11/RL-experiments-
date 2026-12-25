"""Stage 3b: PPO on CartPole.  Run:  python ppo.py"""
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

GAMMA, LAMBDA = 0.99, 0.95
LR = 2.5e-3
STEPS = 100_000               # total steps, counted over all games
N_ENVS, CHUNK = 4, 128        # 4 games x 128 steps = 512 steps per batch
EPOCHS, MINIBATCH = 4, 128    # go over each batch 4 times, 128 steps at a time
CLIP = 0.2                    # keep the ratio between 0.8 and 1.2
VALUE_COEF, ENTROPY_COEF = 0.5, 0.01


def make_net(n_inputs, n_outputs):
    return nn.Sequential(
        nn.Linear(n_inputs, 64), nn.Tanh(),
        nn.Linear(64, 64), nn.Tanh(),
        nn.Linear(64, n_outputs),
    )


def collect(envs, s, actor, critic):
    """Play CHUNK steps in every game with the current policy."""
    keys = ("s", "a", "log_prob", "r", "value", "next_value", "terminated", "done")
    data, finished = {k: [] for k in keys}, []
    for _ in range(CHUNK):
        with torch.no_grad():
            obs = torch.from_numpy(s)
            log_probs = torch.log_softmax(actor(obs), dim=1)
            a = torch.multinomial(log_probs.exp(), 1)               # draw one move per game
            s_next, r, terminated, truncated, info = envs.step(a.squeeze(1).numpy())
            done = terminated | truncated

            # a finished game restarts at once, so its true last state is kept in info
            true_next = s_next.copy()
            for i in np.flatnonzero(done):
                true_next[i] = info["final_obs"][i]
                finished.append(info["final_info"]["episode"]["r"][i])

            step = (obs, a.squeeze(1), log_probs.gather(1, a).squeeze(1), torch.tensor(r),
                    critic(obs).squeeze(1), critic(torch.from_numpy(true_next)).squeeze(1),
                    torch.tensor(terminated), torch.tensor(done))
        for k, x in zip(keys, step):
            data[k].append(x if k in ("s", "a") else x.float())
        s = s_next
    return {k: torch.stack(x) for k, x in data.items()}, s, finished


def gae(d):
    """Advantage of every step, working backwards."""
    # delta = what happened - what the critic expected
    delta = d["r"] + GAMMA * d["next_value"] * (1 - d["terminated"]) - d["value"]
    A, out = torch.zeros(N_ENVS), []
    for t in reversed(range(CHUNK)):
        A = delta[t] + GAMMA * LAMBDA * (1 - d["done"][t]) * A       # cut where a game ended
        out.append(A)
    return torch.stack(out[::-1])


def ppo_loss(actor, critic, s, a, old_log_prob, A, value_target):
    log_probs = torch.log_softmax(actor(s), dim=1)
    log_prob = log_probs.gather(1, a[:, None]).squeeze(1)

    ratio = torch.exp(log_prob - old_log_prob)                       # new chance / old chance
    clipped = torch.clamp(ratio, 1 - CLIP, 1 + CLIP)
    policy_loss = -torch.min(ratio * A, clipped * A).mean()

    value_loss = ((critic(s).squeeze(1) - value_target) ** 2).mean()
    entropy = -(log_probs.exp() * log_probs).sum(dim=1).mean()       # high = still random
    return policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy


def update(actor, critic, optimizer, d, rng):
    """Learn from one batch, going over it EPOCHS times."""
    A = gae(d)
    value_target = A + d["value"]
    s, a, old, A, value_target = (x.flatten(0, 1) for x in
                                  (d["s"], d["a"], d["log_prob"], A, value_target))
    for _ in range(EPOCHS):
        order = torch.from_numpy(rng.permutation(len(a)))
        for i in order.split(MINIBATCH):
            A_i = (A[i] - A[i].mean()) / (A[i].std() + 1e-8)
            loss = ppo_loss(actor, critic, s[i], a[i], old[i], A_i, value_target[i])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
            optimizer.step()


def train(steps=STEPS, seed=0):
    envs = gym.make_vec("CartPole-v1", num_envs=N_ENVS, vectorization_mode="sync",
                        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
                        wrappers=[gym.wrappers.RecordEpisodeStatistics])
    rng = np.random.default_rng([seed, 1])
    torch.manual_seed(seed)
    actor, critic = make_net(4, 2), make_net(4, 1)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=LR)

    scores = []                                                      # (step, score) per game
    s, _ = envs.reset(seed=seed)
    for step in range(N_ENVS * CHUNK, steps + 1, N_ENVS * CHUNK):
        data, s, finished = collect(envs, s, actor, critic)
        update(actor, critic, optimizer, data, rng)                  # then the data is thrown away
        scores += [(step, float(x)) for x in finished]
    return actor, scores


def evaluate(actor, episodes=20):
    """Average score with the most likely move and no learning."""
    env, totals = gym.make("CartPole-v1"), []
    for ep in range(episodes):
        s, done, total = env.reset(seed=10_000 + ep)[0], False, 0.0
        while not done:
            with torch.no_grad():
                a = int(actor(torch.from_numpy(s)).argmax())
            s, r, terminated, truncated, _ = env.step(a)
            total, done = total + r, terminated or truncated
        totals.append(total)
    return np.mean(totals)


if __name__ == "__main__":
    actor, scores = train()
    for start in range(0, STEPS, 10_000):
        chunk = [x for step, x in scores if start < step <= start + 10_000]
        print(f"steps {start:>6}-{start + 10_000:<7} games {len(chunk):>4}  mean score {np.mean(chunk):6.1f}")
    print(f"trained agent: {evaluate(actor):.0f} (the maximum is 500)")
