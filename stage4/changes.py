"""Changed versions of the games. Each one differs from the normal game in ONE thing."""
import sys
from pathlib import Path
import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3"))
import ppo


def cartpole(**settings):
    def apply(game):
        for name, value in settings.items():
            setattr(game, name, value)
        game.total_mass = game.masspole + game.masscart         # these two depend on the others
        game.polemass_length = game.masspole * game.length
    return apply


def cheetah(gravity=1.0, friction=1.0, mass=1.0, strength=1.0, dead=()):
    def apply(game):                                            # 1.0 = normal
        m = game.model
        m.opt.gravity[2] *= gravity
        m.geom_friction[:, 0] *= friction
        m.body_mass[:] *= mass
        m.body_inertia[:] *= mass
        m.actuator_gear[:, 0] *= strength
        m.actuator_gear[list(dead), 0] = 0.0                    # these joints no longer respond
    return apply


# name: (type of change, what it does)
CHANGES = {
    "CartPole": {
        "normal": ("-", None),
        "gravity x3": ("dynamics", cartpole(gravity=29.4)),
        "pole 4x longer": ("dynamics", cartpole(length=2.0)),
        "pole 5x shorter": ("dynamics", cartpole(length=0.1)),
        "pole 10x heavier": ("dynamics", cartpole(masspole=1.0)),
        "push 3x weaker": ("dynamics", cartpole(force_mag=3.3)),
        "push 3x stronger": ("dynamics", cartpole(force_mag=30.0)),
        "buttons swapped": ("dynamics", cartpole(force_mag=-10.0)),
        "reward only on the right side": ("reward", lambda s, r, info: float(s[0] > 0.5)),
        "state numbers reordered": ("observations", lambda s: s[[2, 3, 0, 1]]),
        "speeds hidden": ("observations", lambda s: s * np.array([1, 0, 1, 0], dtype=s.dtype)),
    },
    "HalfCheetah": {
        "normal": ("-", None),
        "gravity x0.5": ("dynamics", cheetah(gravity=0.5)),
        "gravity x1.5": ("dynamics", cheetah(gravity=1.5)),
        "friction x0.2": ("dynamics", cheetah(friction=0.2)),
        "friction x3": ("dynamics", cheetah(friction=3.0)),
        "body 2x heavier": ("dynamics", cheetah(mass=2.0)),
        "joints 2x weaker": ("dynamics", cheetah(strength=0.5)),
        "back foot dead": ("dynamics", cheetah(dead=[2])),
        "back thigh dead": ("dynamics", cheetah(dead=[0])),
        "reward for running backwards": ("reward", lambda s, r, info: r - 2 * info["reward_forward"]),
        "state numbers reordered": ("observations", lambda s: s[::-1].copy()),
        "speeds hidden": ("observations", lambda s: s * (np.arange(17) < 8)),
    },
}


class Changed(gym.Wrapper):
    def __init__(self, env, kind, change):
        super().__init__(env)
        self.kind, self.change = kind, change
        if kind == "dynamics":
            change(env.unwrapped)

    def see(self, s):
        return self.change(s) if self.kind == "observations" else s

    def reset(self, **kw):
        s, info = self.env.reset(**kw)
        return self.see(s), info

    def step(self, a):
        s, r, terminated, truncated, info = self.env.step(a)
        if self.kind == "reward":
            r = self.change(s, r, info)
        return self.see(s), r, terminated, truncated, info


def make_env(game, change="normal", **kw):
    return Changed(gym.make(ppo.GAMES[game]["id"], **kw), *CHANGES[game][change])


def score(actor, game, change="normal", episodes=10):
    """Average score with no learning and no random moves."""
    env, totals = make_env(game, change), []
    for ep in range(episodes):
        s, done, total = env.reset(seed=10_000 + ep)[0], False, 0.0
        while not done:
            s, r, terminated, truncated, _ = env.step(ppo.best_move(actor, s))
            total, done = total + r, terminated or truncated
        totals.append(total)
    return float(np.mean(totals))
