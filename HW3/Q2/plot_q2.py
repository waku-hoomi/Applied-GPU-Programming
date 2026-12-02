"""Plot the Q2 results from results/q2_results.csv (written by HW3_Q2_reduction.ipynb).

Usage: python plot_q2.py [results/q2_results.csv]
Writes image/q2_cpu_vs_gpu.png and image/q2_variants.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
csv = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "results" / "q2_results.csv"
out = here / "image"
out.mkdir(exist_ok=True)

df = pd.read_csv(csv)
variants = ["naive", "shared", "warp", "opt"]
sizes = sorted(df.N.unique())

# CPU vs GPU (opt kernel)
o = df[df.variant == "opt"].sort_values("N")
x = np.arange(len(o)); w = 0.27
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.bar(x - w, o.cpu_us, w, label="CPU (sequential float sum)")
ax.bar(x, o.gpu_kernel_us, w, label="GPU kernel only")
ax.bar(x + w, o.gpu_total_us, w, label="GPU incl. H2D + D2H copies")
ax.set_xticks(x); ax.set_xticklabels([str(n) for n in o.N], rotation=30)
ax.set_yscale("log")
ax.set_xlabel("Array length N"); ax.set_ylabel("Time (µs, log scale)")
ax.set_title("Reduction: CPU vs GPU (opt kernel, 256 threads/block, NVIDIA L4)")
ax.legend(); ax.grid(axis="y", which="both", alpha=0.3)
plt.tight_layout(); plt.savefig(out / "q2_cpu_vs_gpu.png", dpi=150); plt.close(fig)

# Kernel time of all variants
fig, ax = plt.subplots(figsize=(11, 4.5))
for i, v in enumerate(variants):
    d = df[df.variant == v].sort_values("N")
    ax.bar(np.arange(len(d)) + (i - 1.5) * 0.2, d.gpu_kernel_us, 0.2, label=v)
ax.set_xticks(np.arange(len(sizes))); ax.set_xticklabels([str(n) for n in sizes], rotation=30)
ax.set_yscale("log"); ax.set_xlabel("Array length N"); ax.set_ylabel("Kernel time (µs, log)")
ax.set_title("Kernel time of the four reduction variants (NVIDIA L4)"); ax.legend()
ax.grid(axis="y", which="both", alpha=0.3)
plt.tight_layout(); plt.savefig(out / "q2_variants.png", dpi=150); plt.close(fig)
print("written to", out)
