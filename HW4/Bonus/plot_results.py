"""Plots for HW4 Bonus from the CSV files written by run_all.sh.

Run from inside HW4/Bonus/:  python3 plot_results.py
Writes PNGs into image/.
"""
import csv
import os
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "image"
os.makedirs(OUT, exist_ok=True)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# Q1: mean GFLOP/s per dimX (table printed, bar chart saved).
rows = read("results/q1_flops.csv")
by_dim = defaultdict(list)
for r in rows:
    # Steady-state throughput: drop the first SpMV (one-time setup cost). Recomputed
    # from the raw columns so CSVs from older builds give the same number.
    d = int(r["dimX"])
    it = int(r["iters"])
    steady_ms = float(r["spmv_ms_total"]) - float(r["first_spmv_ms"])
    by_dim[d].append(2.0 * (3 * d - 6) * (it - 1) / (steady_ms * 1e-3) / 1e9)
dims = sorted(by_dim)
print("Q1  dimX  mean GFLOP/s  (runs)")
for d in dims:
    print(f"    {d:>8}  {mean(by_dim[d]):10.4f}  {by_dim[d]}")
plt.figure(figsize=(6, 4))
plt.bar([str(d) for d in dims], [mean(by_dim[d]) for d in dims], color="#3b6ea5")
plt.xlabel("dimX")
plt.ylabel("SpMV GFLOP/s, steady state (mean of 3 runs)")
plt.title("cuSPARSE SpMV throughput")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "bonus_q1_gflops.png"), dpi=150)

# Q3: relative error vs nsteps at dimX = 1024.
rows = read("results/q3_error.csv")
ns = [int(r["nsteps"]) for r in rows]
err = [float(r["rel_error"]) for r in rows]
print("Q3  nsteps  iters  rel_error")
for r in rows:
    print(f"    {r['nsteps']:>6}  {r['iters']:>6}  {r['rel_error']}")
plt.figure(figsize=(6, 4))
plt.plot(ns, err, marker="o")
plt.xscale("log")
plt.xlabel("nsteps")
plt.ylabel("relative error  ||temp - exact|| / ||exact||")
plt.title("Approximation error, dimX = 1024")
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "bonus_q3_error.png"), dpi=150)

# Q4: loop time and first SpMV time, prefetch on vs off.
rows = read("results/q4_prefetch.csv")
agg = defaultdict(lambda: defaultdict(list))
for r in rows:
    key = (int(r["dimX"]), int(r["prefetch"]))
    agg[key]["loop"].append(float(r["loop_ms"]))
    agg[key]["first"].append(float(r["first_spmv_ms"]))
dims = sorted({k[0] for k in agg})
print("Q4  dimX  prefetch  loop_ms  first_spmv_ms")
for d in dims:
    for pf in (0, 1):
        a = agg[(d, pf)]
        print(f"    {d:>9}  {pf}  {mean(a['loop']):10.3f}  {mean(a['first']):10.3f}")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
x = range(len(dims))
w = 0.38
for ax, metric, label in ((axes[0], "loop", "time loop (ms)"),
                          (axes[1], "first", "first SpMV (ms)")):
    ax.bar([i - w / 2 for i in x], [mean(agg[(d, 0)][metric]) for d in dims], w, label="no prefetch")
    ax.bar([i + w / 2 for i in x], [mean(agg[(d, 1)][metric]) for d in dims], w, label="prefetch")
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(d) for d in dims])
    ax.set_xlabel("dimX")
    ax.set_ylabel(label)
    ax.set_yscale("log")
    ax.legend()
fig.suptitle("Unified Memory: prefetch vs on-demand page faults (nsteps = 100)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "bonus_q4_prefetch.png"), dpi=150)
print("Plots written to", OUT)
