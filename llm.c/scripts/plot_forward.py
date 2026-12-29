"""Plot measured CUDA-event samples and, when available, full training runs."""
import csv
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results_haomin")
colors = ["#516982", "#008578"]
ink = "#172D44"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink,
                     "ytick.color": ink, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c0cad2"})


def read(name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))


samples = read("forward.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.45))
for ax, op, name in zip(axes, ["ln", "sm"], ["LayerNorm", "Causal softmax"]):
    data = [[float(r["us"]) for r in samples if r["kernel"] == op and r["variant"] == v]
            for v in ("base", "cached")]
    base, cached = map(statistics.median, data)
    ax.set_title(f"{name}    {base/cached:.2f}×", loc="left", weight="bold", pad=15)
    ax.set_ylim(-.6, 1.6)
    ax.set_xlim(0, base*1.35)
    ax.set_yticks([1, 0], ["Original", "Cached"])
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e9ed")
    ax.set_xlabel("Median latency (µs)", labelpad=8)
    for i, t in enumerate([base, cached]):
        ax.barh(1-i, t, height=.54, color=colors[i])
        ax.text(t + .03*base, 1-i, f"{t:,.2f}", va="center", weight="bold")
fig.tight_layout(pad=1.6)
fig.savefig(folder/"kernels.png", dpi=170)
plt.close(fig)

if (folder/"steps.csv").exists():
    rows = read("steps.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
    for ax, labels, title in zip(axes, [("base", "ln", "sm", "both"), ("orig", "um", "lt", "merged")],
                                 ["Individual switches", "Group comparison"]):
        for label, color in zip(labels, colors+["#BB590C", "#6133A0"]):
            series = [float(r["ms"]) for r in rows if r["variant"] == label]
            if not series:
                continue
            ax.plot(range(2, len(series)+1), series[1:], color=color, label=label, linewidth=1.4)
        ax.set_title(title, loc="left", weight="bold")
        ax.legend(ncol=4, frameon=False, loc="lower right", bbox_to_anchor=(1,1))
        ax.grid(axis="y", color="#e1e9ed")
        ax.set_ylabel("Step latency (ms)")
    axes[-1].set_xlabel("Training step (first step excluded)")
    fig.tight_layout(pad=1.5)
    fig.savefig(folder/"steps.png", dpi=160)
