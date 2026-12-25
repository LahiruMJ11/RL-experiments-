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
