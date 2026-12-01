#!/usr/bin/env bash
# Build and run all HW3 Q1 experiments. Run on JupyterLab from inside q1_histogram/.
set -euo pipefail

# Make sure nvcc is found even if /usr/local/cuda/bin is not on PATH.
if [ -d /usr/local/cuda/bin ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi

nvcc -O2 -lineinfo -arch=sm_90 histogram.cu -o histogram

mkdir -p results

DISTS="uniform normal"
LENGTHS="1024 10240 102400 1024000"

# 1) Histograms for the plots (opt kernel), one log per run.
for dist in $DISTS; do
  for N in $LENGTHS; do
    ./histogram "$N" "$dist" opt --dump "results/hist_${dist}_N${N}.csv" \
      | tee "results/run_${dist}_N${N}.txt"
  done
done

# 2) Kernel comparison sweep. Files are truncated first so reruns do not accumulate.
for kernel in naive shared opt; do
  out="results/compare_${kernel}.txt"
  : > "$out"
  for dist in $DISTS; do
    for N in $LENGTHS; do
      ./histogram "$N" "$dist" "$kernel" | tee -a "$out"
    done
  done
done

# 3) Plots.
python3 plot_hist.py results
