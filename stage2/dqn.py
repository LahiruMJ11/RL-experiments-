"""Stage 2: DQN on CartPole.  Run:  python dqn.py"""
import copy
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)      # small networks run fastest on one CPU thread

GAMMA = 0.99
LR = 3e-4                     # learning rate: the job alpha did in the table
STEPS = 100_000
BATCH = 64
BUFFER_SIZE = 50_000
WARMUP = 1_000                # steps to collect before training starts
TARGET_EVERY = 500            # steps between copies into the frozen network
EPS_START, EPS_END, EPS_STEPS = 1.0, 0.05, 10_000


def make_network(n_inputs, n_actions):
    """Replaces the Q table: state numbers in, one Q value per action out."""
    return nn.Sequential(
        nn.Linear(n_inputs, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, n_actions),
    )


class ReplayBuffer:
    """Remembers the last BUFFER_SIZE steps and hands out random batches."""

    def __init__(self, size, n_inputs):
        self.s = np.zeros((size, n_inputs), dtype=np.float32)
        self.a = np.zeros(size, dtype=np.int64)
        self.r = np.zeros(size, dtype=np.float32)
        self.s_next = np.zeros((size, n_inputs), dtype=np.float32)
        self.terminated = np.zeros(size, dtype=np.float32)
        self.size, self.count = size, 0

    def add(self, s, a, r, s_next, terminated):
        i = self.count % self.size            # when full, overwrite the oldest
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.s_next[i], self.terminated[i] = s_next, terminated
        self.count += 1

    def sample(self, batch, rng):
        i = rng.integers(min(self.count, self.size), size=batch)
        return [torch.from_numpy(x[i])
                for x in (self.s, self.a, self.r, self.s_next, self.terminated)]


def epsilon_greedy(net, s, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(net[-1].out_features))     # explore
    with torch.no_grad():
        return int(net(torch.from_numpy(s)).argmax())      # exploit


def update(net, frozen, optimizer, batch):
    """One learning step on a random batch of remembered steps."""
    s, a, r, s_next, terminated = batch
    old = net(s).gather(1, a[:, None]).squeeze(1)          # Q(s, a) for the action taken
    with torch.no_grad():                                  # targets are fixed numbers
        best_next = frozen(s_next).max(dim=1).values
        target = r + GAMMA * best_next * (1 - terminated)  # just r if terminated
    loss = nn.functional.mse_loss(old, target)             # mean of (target - old)^2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def train(steps=STEPS, seed=0):
    env = gym.make("CartPole-v1")
    n_inputs, n_actions = env.observation_space.shape[0], int(env.action_space.n)
    rng = np.random.default_rng([seed, 1])
    torch.manual_seed(seed)

    net = make_network(n_inputs, n_actions)
    frozen = copy.deepcopy(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    buffer = ReplayBuffer(BUFFER_SIZE, n_inputs)

    returns, total = [], 0.0                  # returns: (step, return) per episode
    s, _ = env.reset(seed=seed)
    for step in range(1, steps + 1):
        # 1. act
        epsilon = max(EPS_END, EPS_START - (EPS_START - EPS_END) * step / EPS_STEPS)
        a = epsilon_greedy(net, s, epsilon, rng)
        s_next, r, terminated, truncated, _ = env.step(a)

        # 2. remember
        buffer.add(s, a, r, s_next, terminated)
        s, total = s_next, total + r
        if terminated or truncated:
            returns.append((step, total))
            s, total = env.reset()[0], 0.0

        # 3. learn from a random batch
        if step >= WARMUP:
            update(net, frozen, optimizer, buffer.sample(BATCH, rng))

        # 4. refresh the frozen copy
        if step % TARGET_EVERY == 0:
            frozen.load_state_dict(net.state_dict())
    return net, returns


def evaluate(net, episodes=20, seed=10_000):
    """Average return with no exploration and no learning."""
    env, rng, totals = gym.make("CartPole-v1"), np.random.default_rng(0), []
    for ep in range(episodes):
        s, done, total = env.reset(seed=seed + ep)[0], False, 0.0
        while not done:
            s, r, terminated, truncated, _ = env.step(epsilon_greedy(net, s, 0.0, rng))
            total, done = total + r, terminated or truncated
        totals.append(total)
    return np.mean(totals)


if __name__ == "__main__":
    print(f"untrained network: {evaluate(make_network(4, 2)):.0f} steps")
    net, returns = train()
    for start in range(0, STEPS, 10_000):
        chunk = [ret for step, ret in returns if start < step <= start + 10_000]
        print(f"steps {start:>6}-{start + 10_000:<6} episodes {len(chunk):>4}  "
              f"mean return {np.mean(chunk):6.1f}")
    print(f"trained network:   {evaluate(net):.0f} steps (the maximum is 500)")
