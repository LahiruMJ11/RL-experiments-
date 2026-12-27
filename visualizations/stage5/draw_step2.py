"""Picture for stage 5, step 2: the inside of the actor and the critic while learning A and then B."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
d = json.loads((HERE.parents[1] / "stage5" / "step2_results.json").read_text())
CHANGE = "reward for running backwards"
INK, MUTED, BLUE, ORANGE, GREEN = "#191919", "#666666", "#257de0", "#c2571a", "#1b8a5a"
MEASURES = [("stuck", "stuck neurons (%)", (0, 70)), ("saturated", "saturated outputs (%)", (0, 85)),
            ("weight size", "size of a weight", (0, 0.65))]
mean = lambda runs, net, key: np.mean([[m[key] for m in r[net]] for r in runs], axis=0)

fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True)
fig.subplots_adjust(left=0.1, right=0.98, top=0.79, bottom=0.08, wspace=0.24, hspace=0.22)
fig.text(0.02, 0.95, "Inside the HalfCheetah agent: no stuck actor neurons, but growing weights and saturation",
         fontsize=16, weight="bold", color=INK)
fig.text(0.02, 0.91, f"A = normal game, B = {CHANGE}. Average of 5 runs, on the states each agent visits.",
         fontsize=11.5, color=MUTED)
x = np.array(d["A"][0]["step"]) / 1000
for row, net in zip(axes, ("actor", "critic")):
    for ax, (key, title, limits) in zip(row, MEASURES):
        ax.axvspan(1000, 2000, color="#f4f4f4")
        ax.plot(x, mean(d["A"], net, key), color=BLUE, lw=2.5, label="trained agent")
        for kind, color, style in (("trained", BLUE, "-"), ("fresh", ORANGE, "-"), ("new actor", GREEN, "--")):
            label = {"trained": None, "fresh": "fresh agent", "new actor": "trained agent with a new actor"}[kind]
            ax.plot(x + 1000, mean(d["B"][CHANGE][kind], net, key), color=color, ls=style, lw=2.5, label=label)
        ax.set_ylim(*limits)
        ax.set_xlim(0, 2000)
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        if net == "actor":
            ax.set_title(title, loc="left", fontsize=12.5, weight="bold", color=INK, pad=20)
            for at, name in ((500, "A"), (1500, "B")):
                ax.text(at, 1.02, name, transform=ax.get_xaxis_transform(), ha="center", color=MUTED)
        else:
            ax.set_xlabel("training steps (thousands)", color=INK)
    row[0].set_ylabel(net.upper(), fontsize=12.5, weight="bold", color=INK, labelpad=10)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.012, 0.9), ncol=3, frameon=False, fontsize=11.5)
fig.savefig(HERE / "2_inside_the_network.png", dpi=110)
