"""Published ways to protect learning, each as a small addition to PPO.

A method behaves like an optimizer: PPO calls step(), and the method does its extra work right after it.
"""
import torch
import step1_six_boxes                                      # makes stage3 importable
import ppo


class AdamEach(torch.optim.Optimizer):
    """Adam that remembers the age of every single weight, so that one neuron can start again.
    (Continual backpropagation's own code does the same.)"""

    def __init__(self, params, lr):
        super().__init__(params, dict(lr=lr))
        for w in self.param_groups[0]["params"]:
            self.state[w] = dict(m=torch.zeros_like(w), v=torch.zeros_like(w), b1=torch.ones_like(w), b2=torch.ones_like(w))

    @torch.no_grad()
    def step(self):
        for w in self.param_groups[0]["params"]:
            s = self.state[w]
            s["m"].lerp_(w.grad, 0.1)
            s["v"].mul_(0.999).addcmul_(w.grad, w.grad, value=0.001)
            s["b1"] *= 0.9
            s["b2"] *= 0.999
            w -= self.param_groups[0]["lr"] * (s["m"] / (1 - s["b1"])) / ((s["v"] / (1 - s["b2"])).sqrt() + 1e-8)

    def forget(self, w, where):
        for k, start in (("m", 0.0), ("v", 0.0), ("b1", 1.0), ("b2", 1.0)):
            self.state[w][k][where] = start


class Plain:
    """PPO without additions."""

    def __init__(self, game, seed, setting=None):
        torch.manual_seed(seed)
        self.actor, self.critic = ppo.make_networks(game)
        self.setting, self.lr = setting, ppo.GAMES[game]["lr"]
        self.nets = [self.actor.net, self.critic]
        self.params = [*self.actor.parameters(), *self.critic.parameters()]
        self.dice = torch.Generator().manual_seed(seed + 7)  # own dice: the method does not disturb those of PPO
        self.restarted, self.hooks = 0, []
        self.optimizer = self.make_optimizer()

    def make_optimizer(self):
        return torch.optim.Adam(self.params, lr=self.lr)

    def agent(self):
        self.attach()
        return self.actor, self.critic, self

    def attach(self):                                       # methods that watch the neurons use this
        pass

    def detach(self):                                       # needed before the agent is copied or sent
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def new_normalizer(self):
        norm = self.actor.net[0]
        norm.load_state_dict(ppo.Normalizer(len(norm.mean)).state_dict())

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self):
        self.optimizer.step()
        with torch.no_grad():
            self.extra()

    def extra(self):
        pass

    def restart(self, net, layer, which):
        """New random incoming weights, no outgoing weights: the neuron starts again without disturbing the others."""
        into, out = net[layer], net[layer + 2]
        limit = into.in_features ** -0.5                    # the same start values as a new layer
        into.weight[which] = (torch.rand(len(which), into.in_features, generator=self.dice) * 2 - 1) * limit
        into.bias[which] = 0.0
        out.weight[:, which] = 0.0
        self.optimizer.forget(into.weight, which)
        self.optimizer.forget(into.bias, which)
        self.optimizer.forget(out.weight, (slice(None), which))
        self.restarted += len(which)


class ShrinkPerturb(Plain):
    """At every step all weights shrink a little and get a little noise. setting = (shrink, noise)"""

    def make_optimizer(self):
        return torch.optim.AdamW(self.params, lr=self.lr, weight_decay=self.setting[0])

    def extra(self):
        for net in self.nets:
            for w in net.parameters():
                w += self.setting[1] * torch.randn(w.shape, generator=self.dice)


class ReDo(Plain):
    """After every batch: restart the neurons whose output hardly changes. setting = threshold"""

    def make_optimizer(self):
        self.seen, self.steps = [], 0
        return AdamEach(self.params, self.lr)

    def attach(self):
        if not self.hooks:
            self.hooks = [self.actor.net.register_forward_pre_hook(self.look)]

    def look(self, net, inputs):
        if torch.is_grad_enabled():                         # only while learning
            self.seen = (self.seen + [inputs[0].detach()])[-4:]         # 4 x 128 = 512 states

    def extra(self):
        self.steps += 1
        if self.steps % 160:                                # one batch = 10 epochs x 16 steps
            return
        for net in self.nets:
            x, spreads = torch.cat(self.seen), {}
            for i, part in enumerate(net):
                x = part(x)
                if isinstance(part, torch.nn.Tanh):
                    spreads[i - 1] = x.std(0)
            for layer, spread in spreads.items():
                which = torch.where(spread <= self.setting * spread.mean())[0]
                if len(which):
                    self.restart(net, layer, which)


class ContinualBackprop(Plain):
    """At every step: a tiny chance to restart the least useful neuron. setting = share restarted per step"""
    MATURE, KEEP = 1000, 0.99

    def make_optimizer(self):
        self.out = {}
        self.info = {(n, layer): dict(use=torch.zeros(64), mean=torch.zeros(64), age=torch.zeros(64))
                     for n in range(2) for layer in (1, 3)}
        return AdamEach(self.params, self.lr)

    def attach(self):
        if not self.hooks:
            self.hooks = [self.nets[n][layer + 1].register_forward_hook(Watch(self.out, (n, layer)))
                          for n, layer in self.info]

    def extra(self):
        for (n, layer), i in self.info.items():
            h, following = self.out[n, layer], self.nets[n][layer + 2]
            i["age"] += 1
            i["use"].lerp_(following.weight.abs().mean(0) * h.abs().mean(0), 1 - self.KEEP)
            i["mean"].lerp_(h.mean(0), 1 - self.KEEP)
            old = torch.where(i["age"] > self.MATURE)[0]
            if len(old) == 0 or torch.rand(1, generator=self.dice) > self.setting * len(old):
                continue
            right = 1 - self.KEEP ** i["age"]
            which = old[(i["use"] / right)[old].argmin()][None]
            following.bias += (following.weight[:, which] * (i["mean"] / right)[which]).sum(1)  # keep its average effect
            self.restart(self.nets[n], layer, which)
            for k in i:
                i[k][which] = 0.0


class Watch:
    def __init__(self, out, key):
        self.out, self.key = out, key

    def __call__(self, module, inputs, output):
        if torch.is_grad_enabled():
            self.out[self.key] = output.detach()


METHODS = {"plain PPO": Plain, "ReDo": ReDo, "continual backprop": ContinualBackprop, "shrink and perturb": ShrinkPerturb}
# ranges from arXiv 2612.41191 (only the last two shrink strengths are stronger: stage 5 showed that weak ones do nothing)
SETTINGS = {"plain PPO": [None], "ReDo": [0.025, 0.05, 0.1], "continual backprop": [1e-5, 1e-4, 1e-3],
            "shrink and perturb": [(0.01, 1e-5), (0.1, 1e-4), (1.0, 1e-4)]}
