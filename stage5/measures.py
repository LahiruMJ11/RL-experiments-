"""What is going on inside a network? Every measure takes the outputs of the 64 neurons for many states."""
import torch


def neuron_outputs(net, states):
    """Outputs of both hidden layers (after tanh): two tables of states x 64 neurons."""
    out, x = [], states
    with torch.no_grad():
        for layer in net:
            x = layer(x)
            if isinstance(layer, torch.nn.Tanh):
                out.append(x)
    return out


def stuck(h):
    """% of neurons that give almost the same output for every state (it does not matter which output)."""
    return 100 * float((h.std(0) < 0.05).float().mean())


def dormant(h):
    """% of neurons with an output close to 0, compared with the average neuron (the usual test, made for ReLU)."""
    size = h.abs().mean(0)
    return 100 * float((size / size.mean() <= 0.025).float().mean())


def saturated(h):
    """% of all outputs beyond +-0.95: there tanh is flat, so less than 10% of the learning signal gets through."""
    return 100 * float((h.abs() > 0.95).float().mean())


def rank(h):
    """How many different directions the neurons really use (99% of the sum of the singular values)."""
    s = torch.linalg.svdvals(h)
    return int((s.cumsum(0) / s.sum() < 0.99).sum()) + 1


def weight_size(net):
    """Typical size of one weight in the two hidden layers."""
    w = torch.cat([layer.weight.detach().flatten() for layer in net if isinstance(layer, torch.nn.Linear)][:2])
    return float(w.pow(2).mean().sqrt())


def measure(net, states):
    layers = neuron_outputs(net, states)
    both = torch.cat(layers, dim=1)
    return {"stuck": stuck(both), "dormant": sum(map(dormant, layers)) / 2, "saturated": saturated(both),
            "rank": rank(layers[1]), "weight size": weight_size(net)}
