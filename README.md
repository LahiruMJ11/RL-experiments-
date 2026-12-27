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

**The same PPO on other games**

Every game trains its own network. All GIFs show the agent after training.

<table>
  <tr><th colspan="3">Buttons: the agent picks one of a few moves (bars = probability of each move)</th></tr>
  <tr>
    <td align="center" valign="top" width="33%"><b>Acrobot</b><br>swing the tip above the line<br><img src="visualizations/stage3/trained/acrobot.gif" alt="Trained PPO agent swinging up in Acrobot" width="270"></td>
    <td align="center" valign="top" width="33%"><b>LunarLander</b><br>land softly between the flags<br><img src="visualizations/stage3/trained/lunarlander.gif" alt="Trained PPO agent landing in LunarLander" width="270"></td>
    <td width="33%"></td>
  </tr>
  <tr><th colspan="3">Continuous pushes: the agent decides how hard to push each joint (bars = push from -1 to +1)</th></tr>
  <tr>
    <td align="center" valign="top" width="33%"><b>Pendulum</b><br>swing up and stay upright<br><img src="visualizations/stage3/trained/pendulum.gif" alt="Trained PPO agent holding a pendulum upright" width="270"></td>
    <td align="center" valign="top" width="33%"><b>Hopper</b><br>hop forward on one leg<br><img src="visualizations/stage3/trained/hopper.gif" alt="Trained PPO agent hopping forward" width="270"></td>
    <td align="center" valign="top" width="33%"><b>HalfCheetah</b><br>run forward as fast as possible<br><img src="visualizations/stage3/trained/halfcheetah.gif" alt="Trained PPO agent running as a half cheetah" width="270"></td>
  </tr>
</table>

Scores on five seeds not used for tuning (higher is better):

| Game | Training steps | Before training | After training |
|---|---|---|---|
| Acrobot | 200,000 | -500 to -85 | -75, -89, -74, -77, -75 |
| LunarLander | 500,000 | -758 to -117 | 232, 204, 55, 238, 227 |
| Pendulum | 200,000 | -1557 to -1076 | -147, -146, -146, -146, -142 |
| Hopper | 1,000,000 | 8 to 35 | 3299, 3226, 3395, 3294, 2027 |
| HalfCheetah | 1,000,000 | -477 to -34 | 4846, 3806, 5659, 5012, 5547 |

**Run it**

```bash
pip install "gymnasium[box2d,mujoco]"      # extra games

python stage3/ppo.py                       # train on CartPole and print the progress
python stage3/ppo.py HalfCheetah           # or Acrobot, LunarLander, Pendulum, Hopper
python stage3/watch.py ppo                 # watch the untrained and trained agents in a window
python stage3/watch.py ppo HalfCheetah     # the same for another game
python stage3/watch.py ppo --gif           # make the GIF
```

Code: [`stage3/ppo.py`](stage3/ppo.py), [`stage3/reinforce.py`](stage3/reinforce.py)

## 3.) Keeping the ability to learn when the task changes

When the task keeps changing, a normal PPO agent slowly loses its ability to learn new things.
This is called loss of plasticity. Here HalfCheetah must run forward, then backward, then forward again, and so on:
six tasks of 500,000 steps each. The agent is never told that the task has changed.

![Plain PPO on the left, PPO that repairs itself on the right, over six tasks](visualizations/stage5/9_before_and_after.gif)

*Both agents at the end of each task (seed 12, the run closest to the average).
Left: plain PPO is almost unable to learn by task 6. Right: the agent that repairs itself still learns every task.*

**How it works**

1. **Notice:** the agent watches its own reward. A sudden, large fall means that the task has probably changed.
2. **Shrink:** every weight of the actor is multiplied by 0.4, because large weights make it hard to learn something new.
3. **Explore:** the randomness of the moves goes back to its starting value.

**Results**

Score at the end of each task, average of five seeds (higher is better):

| Agent | 1 forward | 2 backward | 3 forward | 4 backward | 5 forward | 6 backward |
|---|---|---|---|---|---|---|
| Plain PPO | 5133 | 1945 | 2639 | 672 | 431 | 106 |
| **PPO that repairs itself** | 5133 | 6863 | 4828 | 7144 | 5271 | **6908** |
| New agent for every task | 5133 | 6821 | 4200 | 7143 | 4524 | 6828 |

- It noticed all 25 task changes within 2,048 steps, with 2 false alarms.
- It learns about as well as a new agent for every task, without being told when the task changes.

**Limits**

- It does not prevent forgetting: the agent has to relearn an old task when it comes back.
- It was tested on one game with one easy-to-notice change, and the alarm limit was chosen using the same five seeds.

**Run it**

```bash
python stage5/step4_many_changes.py          # plain PPO and new agents (about 20 minutes)
python stage5/step5_detect_and_act.py        # the agent that repairs itself (about 10 minutes)
python visualizations/stage5/make_gif.py     # make the GIF above (about 5 minutes)
```

Code: [`stage5/step5_detect_and_act.py`](stage5/step5_detect_and_act.py)
