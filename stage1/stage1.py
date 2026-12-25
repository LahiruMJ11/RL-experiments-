"""Stage 1: value iteration and Q-learning.  Run:  python stage1.py"""
import numpy as np
from gridworld import GridWorld, policy_value, show

GAMMA = 0.95


def value_iteration(env, gamma, tol=1e-8):
    """Planning: we KNOW env.P (shape S,A,S) and env.R (shape S,A)."""
    V = np.zeros(env.n_states)
    while True:
        # Bellman optimality backup, for every state and action at once
        Q = env.R + gamma * env.P @ V      # reward now + discounted value of s'
        V_new = Q.max(axis=1)              # value of a state = its best action

        if np.max(np.abs(V_new - V)) < tol:
            return V_new, Q.argmax(axis=1)
        V = V_new


def epsilon_greedy(Q, s, epsilon, rng):
    """Random action with probability epsilon, otherwise the best known one."""
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))   # explore
    return int(Q[s].argmax())                  # exploit


def q_learning(env, gamma, episodes=5000, alpha=0.1, epsilon=0.1, seed=0):
    """Learning: we may NOT use env.P or env.R, only reset() and step()."""
    # [seed, 1] keeps the agent's dice separate from the maze's: with identical
    # dice, the floor only ever slipped in the direction the agent was exploring
    rng = np.random.default_rng([seed, 1])
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(episodes):
        s, total, done = env.reset(), 0.0, False
        while not done:
            a = epsilon_greedy(Q, s, epsilon, rng)
            s_next, r, terminated, truncated = env.step(a)
            if terminated:
                target = r                              # no future after the end
            else:
                target = r + gamma * Q[s_next].max()    # bootstrap from our estimate
            Q[s, a] += alpha * (target - Q[s, a])       # move a little towards it

            s, total, done = s_next, total + r, terminated or truncated
        returns.append(total)
    return Q, returns


if __name__ == "__main__":
    env = GridWorld()

    V_star, pi_star = value_iteration(env, GAMMA)
    print("Value iteration (knows the model)")
    show(env, V_star, pi_star)
    assert np.allclose(policy_value(env, pi_star, GAMMA), V_star, atol=1e-5)
    print("check 1 passed: V* satisfies the Bellman equation\n")

    rng = np.random.default_rng(0)
    picks = [epsilon_greedy(np.array([[0., 1., 0., 0.]]), 0, 0.2, rng)
             for _ in range(20000)]
    assert abs(np.mean(np.array(picks) == 1) - 0.85) < 0.02
    print("check 2 passed: best action chosen about 85% of the time\n")

    Q, returns = q_learning(env, GAMMA)
    pi_q = Q.argmax(axis=1)
    print("Q-learning (only sees samples)")
    show(env, Q.max(axis=1), pi_q)
    learned = policy_value(env, pi_q, GAMMA)[env.start]
    print(f"mean return, first 100 episodes: {np.mean(returns[:100]):.2f}, "
          f"last 100: {np.mean(returns[-100:]):.2f}")
    print(f"value from start: optimal {V_star[env.start]:.3f}, learned policy {learned:.3f}")
    assert learned > V_star[env.start] - 0.08
    print("check 3 passed: the learned policy is close to optimal")
