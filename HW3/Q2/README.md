# HW3 Q2: Reduction

Report section: `Q2.md`. Run on Google Colab with an NVIDIA L4 (58 SMs, `sm_89`, CUDA 13.0).

## Files
- `reduction.cu` – source (4 variants: `naive`, `shared`, `warp`, `opt`), based on `hw3_reduction_template.cu`
- `HW3_Q2_reduction.ipynb` – Colab notebook that builds, tests, benchmarks, plots and profiles (with saved outputs)
- `results/` – raw results from the Colab run (`q2_results.csv`, plots)
- `plot_q2.py` – redraws the plots in `image/` from `results/q2_results.csv`

## Reproduce
1. Open `HW3_Q2_reduction.ipynb` in Colab, select **Runtime → Change runtime type → L4 GPU**.
2. *Run all*. The notebook writes `reduction.cu`, builds it, checks correctness (odd lengths, all variants),
   runs the benchmark (N = 512 … 262144, ×2, 10 sizes, all 4 variants, 100 runs each),
   plots the CPU-vs-GPU bar chart, and profiles N = 262144 with Nsight Compute.
3. Optional: `python plot_q2.py results/q2_results.csv` redraws `image/*.png` locally.

Manual build / run:
```bash
nvcc -O3 -lineinfo -arch=sm_89 reduction.cu -o reduction     # L4; T4: sm_75, school H100: sm_90
./reduction <N> [naive|shared|warp|opt]                      # default: opt
```

Profiling (Q2.6):
```bash
ncu -k reduction_kernel -c 1 --section LaunchStats --section Occupancy --section SpeedOfLight ./reduction 262144 opt
```
(add `--clock-control none` on the school GPU)
