"""Stage 3a: REINFORCE on CartPole.  Run:  python reinforce.py"""
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

GAMMA = 0.99
LR = 1e-3
EPISODES = 1_000


def make_policy(n_inputs, n_actions):
    """State numbers in, one logit (raw score) per action out."""
    return nn.Sequential(
        nn.Linear(n_inputs, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, n_actions),
    )


def choose_action(policy, s, rng, greedy=False):
    with torch.no_grad():
        probs = torch.softmax(policy(torch.from_numpy(s)), dim=0).numpy()
    if greedy:
        return int(probs.argmax())                         # the most likely action
    return int(rng.random() > probs[0])                    # draw: 0 = left, 1 = right


def play_episode(env, policy, rng, greedy=False, seed=None):
    """Play one full game and remember every step of it."""
    states, actions, rewards = [], [], []
    s, done = env.reset(seed=seed)[0], False
    while not done:
        a = choose_action(policy, s, rng, greedy)
        s_next, r, terminated, truncated, _ = env.step(a)
        states.append(s)
        actions.append(a)
        rewards.append(r)
        s, done = s_next, terminated or truncated
    return states, actions, rewards


def returns_after_each_step(rewards):
    """G for every step, working backwards from the end of the episode."""
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + GAMMA * G
        out.append(G)
    return np.array(out[::-1], dtype=np.float32)


def update(policy, optimizer, states, actions, rewards, baseline=True):
    """One learning step from one finished episode."""
    G = torch.from_numpy(returns_after_each_step(rewards))
    if baseline:
        G = (G - G.mean()) / (G.std() + 1e-8)              # better or worse than usual?
    logits = policy(torch.from_numpy(np.array(states)))
    log_probs = torch.log_softmax(logits, dim=1)
    taken = log_probs[torch.arange(len(actions)), torch.tensor(actions)]
    loss = -(taken * G).mean()                             # the REINFORCE loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def train(episodes=EPISODES, seed=0, baseline=True):
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng([seed, 1])
    torch.manual_seed(seed)
    policy = make_policy(4, 2)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LR)

    scores = []
    for ep in range(episodes):
        first_seed = seed if ep == 0 else None
        states, actions, rewards = play_episode(env, policy, rng, seed=first_seed)
        update(policy, optimizer, states, actions, rewards, baseline)
        scores.append(sum(rewards))                        # the episode is now thrown away
    return policy, scores


def evaluate(policy, greedy, episodes=20):
    """Average score with no learning."""
    env, rng = gym.make("CartPole-v1"), np.random.default_rng(0)
    return np.mean([sum(play_episode(env, policy, rng, greedy, seed=10_000 + ep)[2])
                    for ep in range(episodes)])


if __name__ == "__main__":
    policy, scores = train()
    for start in range(0, EPISODES, 100):
        print(f"episodes {start:>4}-{start + 100:<5} mean score {np.mean(scores[start:start + 100]):6.1f}")
    print(f"total steps played: {sum(scores):,.0f}")
    print(f"trained, greedy:   {evaluate(policy, greedy=True):.0f}")
    print(f"trained, sampling: {evaluate(policy, greedy=False):.0f}")
