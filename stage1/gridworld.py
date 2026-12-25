"""A small gridworld. Read this file, but you don't need to change it yet.

S start   # wall   X pit (-1, ends episode)   G goal (+1, ends episode)
Every step also costs a little (step_reward), so shorter paths are better.
With probability `slip`, your action is replaced by a random one.
"""
import numpy as np

GRID = ["S....",
        ".##..",
        "...X.",
        ".#...",
        "...#G"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # up, right, down, left
ARROWS = "^>v<"


class GridWorld:
    def __init__(self, slip=0.1, step_reward=-0.01, max_steps=200, seed=0):
        self.slip, self.step_reward, self.max_steps = slip, step_reward, max_steps
        self.rng = np.random.default_rng(seed)
        self.cells = [(r, c) for r, row in enumerate(GRID)
                      for c, ch in enumerate(row) if ch != "#"]
        self.index = {cell: s for s, cell in enumerate(self.cells)}
        self.n_states, self.n_actions = len(self.cells), len(MOVES)
        self.start = next(s for s in range(self.n_states) if self.char(s) == "S")
        self.terminal = np.array([self.char(s) in "GX" for s in range(self.n_states)])
        self._build_model()

    def char(self, s):
        r, c = self.cells[s]
        return GRID[r][c]

    def _move(self, s, a):
        r, c = self.cells[s]
        dr, dc = MOVES[a]
        return self.index.get((r + dr, c + dc), s)   # blocked: stay in place

    def _reward(self, s_next):
        return self.step_reward + {"G": 1.0, "X": -1.0}.get(self.char(s_next), 0.0)

    def _build_model(self):
        """P[s, a, s'] = transition probability, R[s, a] = expected reward."""
        nS, nA = self.n_states, self.n_actions
        self.P, self.R = np.zeros((nS, nA, nS)), np.zeros((nS, nA))
        for s in range(nS):
            for a in range(nA):
                if self.terminal[s]:
                    self.P[s, a, s] = 1.0            # stay forever, reward 0
                    continue
                for b in range(nA):
                    p = self.slip / nA + (1 - self.slip) * (a == b)
                    s_next = self._move(s, b)
                    self.P[s, a, s_next] += p
                    self.R[s, a] += p * self._reward(s_next)

    # The interface a learning agent sees (same shape as Gymnasium)
    def reset(self):
        self.s, self.t = self.start, 0
        return self.s

    def step(self, a):
        if self.rng.random() < self.slip:
            a = self.rng.integers(self.n_actions)
        self.s, self.t = self._move(self.s, a), self.t + 1
        terminated = bool(self.terminal[self.s])
        truncated = self.t >= self.max_steps and not terminated
        return self.s, self._reward(self.s), terminated, truncated


def policy_value(env, policy, gamma):
    """Exact value of a deterministic policy: solve V = R_pi + gamma P_pi V."""
    i = np.arange(env.n_states)
    return np.linalg.solve(np.eye(env.n_states) - gamma * env.P[i, policy],
                           env.R[i, policy])


def show(env, V, policy):
    for r, row in enumerate(GRID):
        values, arrows = "", ""
        for c, ch in enumerate(row):
            s = env.index.get((r, c))
            values += "   ####" if s is None else f"{V[s]:7.2f}"
            arrows += " " + (ch if ch in "#GX" else ARROWS[policy[s]])
        print(values, "   ", arrows)
