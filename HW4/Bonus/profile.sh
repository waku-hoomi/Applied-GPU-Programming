#!/usr/bin/env bash
# Profiling for HW4 Bonus Q2 (ncu) and Q4 (nsys Unified Memory). Run on JupyterLab
# from inside HW4/Bonus/ after run_all.sh has built ./heat.
# Usage: ./profile.sh [all|names|ncu|um]   (default: all)
set -euo pipefail
MODE="${1:-all}"

source ./env.sh   # PATH and LD_LIBRARY_PATH for the pip cuSPARSE/cuBLAS
mkdir -p results/profiles

# 1) Kernel names, so we know what the cuSPARSE SpMV kernel is called.
if [ "$MODE" = all ] || [ "$MODE" = names ]; then
nsys profile --force-overwrite=true -o results/profiles/names ./heat 8192 10 1 > /dev/null
nsys stats --report cuda_gpu_kern_sum results/profiles/names.nsys-rep \
  | tee results/profiles/kernel_names.txt
fi

# 2) Q2: Nsight Compute on one SpMV launch (skip the first 5 to avoid warm-up),
#    with the Roofline and Compute Workload sections (plus SOL and memory for context).
#    The regex matches the cuSPARSE CSR SpMV kernel names (csrmv...). If ncu reports
#    "No kernels were profiled", replace it with a name from kernel_names.txt.
#    --clock-control none: ncu normally locks the GPU clocks to base frequency, which is
#    not allowed on a MIG slice ("Cannot lock GPU clock frequencies on MIG").
if [ "$MODE" = all ] || [ "$MODE" = ncu ]; then
for dimX in 8192 1048576; do
  ncu --force-overwrite --clock-control none \
      -k regex:'csrmv|spmv' --launch-skip 5 --launch-count 1 \
      --section SpeedOfLight \
      --section SpeedOfLight_RooflineChart \
      --section SpeedOfLight_HierarchicalDoubleRooflineChart \
      --section ComputeWorkloadAnalysis \
      --section MemoryWorkloadAnalysis \
      --section LaunchStats --section Occupancy \
      -o "results/profiles/ncu_spmv_${dimX}" ./heat "$dimX" 20 1 \
    || echo "ncu failed for dimX=${dimX} (see message above)"
  # With -o, ncu writes only the report file; export its sections as text.
  # (Timings printed by ./heat under ncu are meaningless: every kernel is replayed.)
  ncu --import "results/profiles/ncu_spmv_${dimX}.ncu-rep" --page details \
    > "results/profiles/ncu_spmv_${dimX}.txt" || true
done
fi

# 3) Q4: Unified Memory traffic and page faults, with and without prefetching.
if [ "$MODE" = all ] || [ "$MODE" = um ]; then
for pf in 0 1; do
  nsys profile --force-overwrite=true \
       --cuda-um-cpu-page-faults=true --cuda-um-gpu-page-faults=true \
       -o "results/profiles/um_pf${pf}" ./heat 1048576 100 "$pf" > /dev/null
  nsys stats --report cuda_gpu_mem_time_sum --report cuda_gpu_mem_size_sum \
             --report um_sum --report um_total_sum \
             "results/profiles/um_pf${pf}.nsys-rep" \
    | tee "results/profiles/um_pf${pf}.txt" \
    || echo "Some nsys report was not available; run 'nsys stats --help-reports' to list names"
done
fi

echo "Done. Open the .ncu-rep / .nsys-rep files in the GUI for screenshots."
