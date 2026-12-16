#!/usr/bin/env bash
# Build and run all HW4 Bonus experiments. Run on JupyterLab from inside HW4/Bonus/.
# Output: results/*.txt (full logs) and results/*.csv (one RESULT line per run).
set -euo pipefail

source ./env.sh
# HEAT_FLAGS must stay unquoted: it holds several flags.
nvcc -O2 -lineinfo -arch=sm_90 heat.cu -o heat $HEAT_FLAGS

# Quick smoke test before the long sweeps.
./heat 1024 10 1

mkdir -p results
HEADER="dimX,nsteps,iters,prefetch,spmv_ms_total,first_spmv_ms,loop_ms,gflops,rel_error"

# Runs ./heat with the given args, appends the log to $1 and the RESULT line to $2.
run() {
  local log="$1" csv="$2"; shift 2
  ./heat "$@" | tee -a "$log" | grep '^RESULT,' | cut -d, -f2- >> "$csv"
}

# Q1: SpMV FLOPS for several dimX (nsteps fixed, 3 repeats each).
: > results/q1_flops.txt
echo "$HEADER" > results/q1_flops.csv
for dimX in 1024 2048 4096 8192 65536 1048576; do
  for rep in 1 2 3; do
    run results/q1_flops.txt results/q1_flops.csv "$dimX" 1000 1
  done
done

# Q3: relative error vs nsteps at dimX = 1024.
: > results/q3_error.txt
echo "$HEADER" > results/q3_error.csv
for nsteps in 100 1000 5000 10000 20000; do
  run results/q3_error.txt results/q3_error.csv 1024 "$nsteps" 1
done

# Q4: with (1) and without (0) prefetching, several sizes, 3 repeats each.
: > results/q4_prefetch.txt
echo "$HEADER" > results/q4_prefetch.csv
for dimX in 1024 65536 1048576 16777216; do
  for pf in 0 1; do
    for rep in 1 2 3; do
      run results/q4_prefetch.txt results/q4_prefetch.csv "$dimX" 100 "$pf"
    done
  done
done

echo "Done. CSV files:"
ls -l results/*.csv
