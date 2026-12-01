# HW3 Q1: Histogram with Shared Memory and Atomics

Report section: `Q1.md`. Run on the KTH JupyterLab server (H100 MIG slice, 16 SMs, `sm_90`, CUDA 12.5).

## Reproduce
```bash
cd HW3/Q1
./run_all.sh        # builds, runs all experiments, writes results/ and results/plots/
```
`run_all.sh` builds with `nvcc -O2 -lineinfo -arch=sm_90 histogram.cu -o histogram`, then:
1. runs the `opt` kernel for N = 1024, 10240, 102400, 1024000 with both distributions and dumps the histograms (`results/hist_<dist>_N<N>.csv`);
2. runs all three kernels (`naive`, `shared`, `opt`) for the same inputs (`results/compare_<kernel>.txt`);
3. plots the histograms with `plot_hist.py` (needs matplotlib).

Single run: `./histogram <N> [uniform|normal] [naive|shared|opt] [--dump file.csv]`

Profiling (Q1.7):
```bash
ncu --clock-control none -k histogram_kernel -c 1 --section LaunchStats --section Occupancy \
    --section SpeedOfLight --section MemoryWorkloadAnalysis ./histogram 1024 uniform opt
```
