# RL experiments

Reinforcement learning algorithms written from scratch in Python, one step at a time.

## 1.) Pole balancing with DQN

A Deep Q-Network (DQN) learns to balance a pole on a moving cart, in the
[CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/) environment from Gymnasium.
At every step it can only push the cart left or right.

![Untrained agent on the left, trained agent on the right](visualizations/stage2/3_before_and_after.gif)

*Left: before training, the pole falls after about 10 steps. Right: after training, it stays up for 500 steps, the maximum.*

**How it works**

- A small neural network (4,610 weights) estimates how good each push is.
- A replay buffer stores past steps, and the network learns from random batches of them.
- A frozen copy of the network, refreshed every 500 steps, keeps the learning targets steady.

**Results**

![Learning curves of five training runs](visualizations/stage2/1_dqn_learning_curve.png)

Each agent trains for 100,000 steps. Results depend on the random seed: on five seeds not used for tuning,
the trained agents scored 186, 500, 265, 500 and 483 out of 500. The GIF shows seed 0.

**Run it**

```bash
pip install gymnasium pygame-ce torch numpy matplotlib pillow

python stage2/dqn.py            # train an agent and print its progress
python stage2/watch.py          # watch the untrained and trained agents in a window
python stage2/watch.py --gif    # make the GIF above
```

Code: [`stage2/dqn.py`](stage2/dqn.py)

## 2.) Pole balancing with PPO

Proximal Policy Optimization (PPO) plays the same CartPole game. Instead of estimating how good each push is,
it learns the probability of each push directly.

![Untrained agent on the left, trained PPO agent on the right](visualizations/stage3/4_ppo_before_and_after.gif)

*The bars show the probability the agent gives to each push. Left: before training, always close to 50/50.
Right: after training, it balances the pole for 500 steps, the maximum.*

**How it works**

- The actor chooses the pushes, and the critic estimates how much reward to expect from each state.
- Four games run side by side, and the agent learns from chunks of 512 steps.
- Each chunk is reused four times. Clipping discourages the policy from changing too much on one chunk.

**Results**

![Learning curves of PPO, DQN and REINFORCE](visualizations/stage3/3_three_agents.png)

After 100,000 steps of training, PPO scored 500 out of 500 on all five seeds not used for tuning.
The chart also shows DQN and REINFORCE, a simpler policy gradient method, on the same seeds.
This is one easy game with light tuning, so it is not a general ranking of the three algorithms.

**Run it**

```bash
python stage3/ppo.py                # train an agent and print its progress
python stage3/watch.py ppo          # watch the untrained and trained agents in a window
python stage3/watch.py ppo --gif    # make the GIF above
```

Code: [`stage3/ppo.py`](stage3/ppo.py), [`stage3/reinforce.py`](stage3/reinforce.py)
