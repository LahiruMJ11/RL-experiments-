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

- It does not prevent forgetting: the agent has to relearn an old task when it comes back. Section 4 adds a memory for this.
- It was tested on one game with one easy-to-notice change, and the alarm limit was chosen using the same five seeds.

**Run it**

```bash
python stage5/step4_many_changes.py          # plain PPO and new agents (about 20 minutes)
python stage5/step5_detect_and_act.py        # the agent that repairs itself (about 10 minutes)
python visualizations/stage5/make_gif.py     # make the GIF above (about 5 minutes)
```

Code: [`stage5/step5_detect_and_act.py`](stage5/step5_detect_and_act.py)

## 4.) Remembering old tasks

The agent from section 3 can learn new tasks, but it forgets the old ones. Here it also gets a memory.
Now there are four kinds of task: run forward, run backward, run with weaker joints, and run with the state numbers
in a different order. The agent is never told when the task changes, or which task it is.

![Plain PPO, no memory and the complete agent, soon after an old task returns](visualizations/stage7/2_final_exam.gif)

*Each agent 50,000 training steps after an old task comes back (seed 58, the run closest to the average).*

**How it works**

1. **Notice:** the reward suddenly falls, so the task has probably changed.
2. **Save:** the agent stores the skill it was using.
3. **Try:** every saved skill plays for a short time, from a standing start.
4. **Reuse or repair:** if a skill still earns at least half of its usual reward, the agent continues with it.
   If none does, the agent shrinks its weights, explores again and learns the new task.

**Final test**

Eight tasks of 500,000 steps each, on ten seeds that were not used before. All rules were fixed before the test.
In training, a robot that lies on its back for one second is put back on its feet. This help is the same for all four agents,
and there is no help when the scores are measured.

![Scores of the four agents over eight tasks](visualizations/stage7/1_final_exam.png)

| Agent | Whole life | Soon after an old task returns | End of returning tasks |
|---|---|---|---|
| Plain PPO | 817 | -318 | 91 |
| No memory | 4243 | 1059 | 5163 |
| New agent for every task (told about each change) | 4356 | 1692 | 5295 |
| **Complete agent** | **4949** | **5330** | **5727** |

*Average scores. "Soon" means after 50,000 steps. "Whole life" leaves out the test at the exact moment of each change.*

**Conclusions**

- The agent noticed 69 of 70 changes, and made the right choice every time.
- Memory gives a much faster start when an old task returns: about five times the score of the agent without memory.
- Over the whole life, it was better than a new agent for every task in 9 of 10 seeds, without being told about the changes.
- Falling over was a real problem. In an earlier test without the help, robots often learned to slide on their backs,
  and the complete agent only did as well as a new agent (3715 and 3712).

**Limits**

- If a skill was not learned well the first time, the memory brings back that weak skill.
- In this test, the robot does not stand up by itself; the simulator does it. Section 5 shows a way to solve this.
- It was tested on one robot, with sudden changes only.

**Run it**

```bash
python stage7/step2_exam_helped_up.py       # the final test (about 25 minutes)
python visualizations/stage7/draw_exam.py   # make the chart
python visualizations/stage7/make_gif.py    # make the GIF (about 7 minutes)
```

Code: [`stage6/step4_final_exam.py`](stage6/step4_final_exam.py) (the agents and the tasks),
[`stage7/step2_exam_helped_up.py`](stage7/step2_exam_helped_up.py) (the test with the help)

## 5.) Standing up again with hierarchical RL

When the robot falls on its back, one network that learns everything never gets up. Sliding on its back already earns
some reward, so it keeps doing that. The solution here is a simple form of hierarchical RL: a higher level chooses
which skill acts, and each skill has its own network and its own reward.

![One network stays on its back, two skills stand up and run](visualizations/stage7/3_stand_up.gif)

*Both robots start on their backs. Left: one network for everything. Right: two skills (seed 1, the run closest to the average).*

- **Higher level:** a fixed rule. If the robot is on its back, the stand-up skill acts. When it stands again, the running skill acts.
- **Stand-up skill:** earns reward only for the angle of the body.
- **Running skill:** earns reward for running, plus a small bonus for staying upright.

| Average of ten seeds | Score when starting on its back | Gets up |
|---|---|---|
| One network for everything | 1529 | 0% |
| **Two skills** | **6356** | **100%** |

The robot usually stands up in about one second. The two skills together used twice as much training as the one network,
the higher level is written by hand and not learned, and this is not yet part of the agent in section 4.

```bash
python stage7/step5_stand_up.py                       # train and test (about 5 minutes)
python visualizations/stage7/make_stand_up_gif.py     # make the GIF
```

Code: [`stage7/step5_stand_up.py`](stage7/step5_stand_up.py)
