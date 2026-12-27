"""Stage 5, step 3: can the old network still learn something new, when there is no game involved?

Every network gets the same states, and must learn to add the same random amounts to its own answers:
target = own answer now + random amount. So all networks start with exactly the same error.
Run after agents.py:  python step3_exercise.py     (about 1 minute)
"""
import copy
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from step1_reset_parts import CHANGES, GAME, HERE, SEEDS, Agent
from changes import make_env, ppo
from agents import FILE

STEPS, BATCH = 3000, 128
POINTS = [0, 30, 100, 300, 1000, 3000]
NETWORKS = ["new", "old, end of A", "old, end of B", "fresh agent, end of B", "old, weights shuffled"]
EXERCISES = {"smooth pattern": 1e-3, "pure noise": 1e-3, "smooth pattern, small steps": 3e-4}   # Adam step sizes


def layers(net):
    return [layer for layer in net if isinstance(layer, torch.nn.Linear)]


def visit(actor, change, n=2000):
    """States that this agent sees when it plays."""
    env, out = make_env(GAME, change), []
    s, _ = env.reset(seed=1)
    for _ in range(n):
        out.append(torch.as_tensor(s, dtype=torch.float32))
        with torch.no_grad():
            s, _, terminated, truncated, _ = env.step(ppo.draw_move(actor, out[-1][None])[0].numpy())
        if terminated or truncated:
            s, _ = env.reset()
    return torch.stack(out)


def amounts(kind, x, n_out, rng):
    """The random amounts to learn, about -3..3 for every output."""
    if kind == "pure noise":
        return torch.randn(len(x), n_out, generator=rng)            # no rule: every state must be memorised
    waves = torch.cos(x @ torch.randn(x.shape[1], 64, generator=rng) * 0.3 + 6.28 * torch.rand(64, generator=rng))
    y = waves @ torch.randn(64, n_out, generator=rng)
    return (y - y.mean(0)) / y.std(0)


def exercise(net, x, y, lr, seed):
    """Remaining error in % (100 = nothing learned) after each number of steps."""
    net = copy.deepcopy(net)
    with torch.no_grad():
        target = net(x) + y
    optimizer, rng, errors = torch.optim.Adam(net.parameters(), lr=lr), torch.Generator().manual_seed(seed), []
    for step in range(STEPS + 1):
        if step in POINTS:
            with torch.no_grad():
                errors.append(100 * float(((net(x) - target) ** 2).mean() / (y ** 2).mean()))
        i = torch.randint(len(x), (BATCH,), generator=rng)
        loss = ((net(x[i]) - target[i]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return errors


def run(job):
    change, seed = job
    torch.set_num_threads(1)
    saved = torch.load(FILE)
    rows = {"new": None, "old, end of A": ("end of A", seed), "old, end of B": ("trained", change, seed),
            "fresh agent, end of B": ("fresh", change, seed)}
    agents = {}
    for name, key in rows.items():
        agents[name] = Agent(GAME, seed + 100 if key is None else seed)
        if key is not None:
            agents[name].actor.load_state_dict(saved[key]["actor"])
            agents[name].critic.load_state_dict(saved[key]["critic"])
    torch.manual_seed(seed)
    states = torch.cat([visit(agents[n].actor, change) for n in list(rows)[1:]])
    x = ((states - states.mean(0)) / states.std(0)).clamp(-10, 10)      # a well-filled normalizer, the same for all
    out = {}
    for part in ("actor", "critic"):
        nets = {n: (a.actor.net if part == "actor" else a.critic)[1:] for n, a in agents.items()}
        mixed = copy.deepcopy(nets["old, end of A"])                     # same weight sizes, but no knowledge
        with torch.no_grad():
            for layer in layers(mixed):
                w = layer.weight.flatten()
                layer.weight.copy_(w[torch.randperm(len(w))].view_as(layer.weight))
        nets["old, weights shuffled"] = mixed
        for kind, lr in EXERCISES.items():
            rng = torch.Generator().manual_seed(1000 + seed)
            some = torch.randperm(len(x), generator=rng)[:256] if kind == "pure noise" else torch.arange(len(x))
            y = amounts(kind.split(",")[0], x[some], layers(mixed)[-1].out_features, rng)
            for n in NETWORKS:
                out[f"{part} | {kind} | {n}"] = exercise(nets[n], x[some], y, lr, seed)
    return out


if __name__ == "__main__":
    jobs = [(c, s) for c in CHANGES for s in SEEDS[:5]]
    with ProcessPoolExecutor(10) as pool:
        done = dict(zip(jobs, pool.map(run, jobs)))
    results = {c: {k: [done[c, s][k] for s in SEEDS[:5]] for k in done[c, SEEDS[0]]} for c in CHANGES}
    (HERE / "step3_results.json").write_text(json.dumps({"steps": POINTS, **results}))
    for c in CHANGES:
        print(f"\nstates from: {c}      remaining error (%) after steps {POINTS}")
        for k, runs in results[c].items():
            print(f"  {k:62}", np.round(np.mean(runs, 0), 1), " last, each seed", np.round([r[-1] for r in runs], 1))
