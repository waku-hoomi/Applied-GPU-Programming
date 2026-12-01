#!/usr/bin/env python3
"""Plot histograms dumped by ./histogram --dump.

Usage: python3 plot_hist.py <results_dir>

Reads every hist_<dist>_N<len>.csv in <results_dir> and writes
<results_dir>/plots/hist_<dist>_N<len>.png plus a combined hist_all.png.
"""
import csv
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NUM_BINS = 4096
SATURATION = 127
YLIM = 135
DISTRIBUTIONS = ["uniform", "normal"]
LENGTHS = [1024, 10240, 102400, 1024000]
FILE_RE = re.compile(r"^hist_([A-Za-z]+)_N(\d+)\.csv$")


def read_csv(path):
    """Return (bins, counts) lists from a 'bin,count' CSV with a header."""
    bins, counts = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bins.append(int(row["bin"]))
            counts.append(int(row["count"]))
    return bins, counts


def draw(ax, bins, counts, title):
    ax.bar(bins, counts, width=1.0, linewidth=0)
    ax.axhline(SATURATION, color="red", linestyle="--", linewidth=1,
               label=f"saturation {SATURATION}")
    ax.set_xlim(0, NUM_BINS - 1)
    ax.set_ylim(0, YLIM)
    ax.set_xlabel("bin")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize="small")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    results_dir = sys.argv[1]
    plot_dir = os.path.join(results_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    data = {}  # (dist, length) -> (bins, counts)
    for name in sorted(os.listdir(results_dir)):
        m = FILE_RE.match(name)
        if not m:
            continue
        dist, length = m.group(1), int(m.group(2))
        bins, counts = read_csv(os.path.join(results_dir, name))
        data[(dist, length)] = (bins, counts)

        fig, ax = plt.subplots(figsize=(10, 4))
        draw(ax, bins, counts, f"{dist}, N = {length}")
        fig.tight_layout()
        out = os.path.join(plot_dir, f"hist_{dist}_N{length}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"wrote {out}")

    if not data:
        print(f"no hist_<dist>_N<len>.csv files found in {results_dir}")
        sys.exit(1)

    # Combined figure: rows = distributions, columns = input lengths.
    fig, axes = plt.subplots(len(DISTRIBUTIONS), len(LENGTHS),
                             figsize=(20, 8), squeeze=False)
    for r, dist in enumerate(DISTRIBUTIONS):
        for c, length in enumerate(LENGTHS):
            ax = axes[r][c]
            if (dist, length) in data:
                bins, counts = data[(dist, length)]
                draw(ax, bins, counts, f"{dist}, N = {length}")
            else:
                ax.set_title(f"{dist}, N = {length} (missing)")
                ax.axis("off")
    fig.tight_layout()
    out = os.path.join(plot_dir, "hist_all.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
