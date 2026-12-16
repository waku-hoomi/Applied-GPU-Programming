# HW4 Bonus: 1D Heat Equation with cuSPARSE, cuBLAS and Unified Memory

Report section: `bonus.md`. Run on the KTH JupyterLab server (H100 MIG slice `1g.10gb`, 16 SMs, `sm_90`, CUDA 12.5).

## Files
| File | What it does |
|---|---|
| `heat.cu` | `hw4-heat-template.cu` completed: Unified Memory, prefetching, cuSPARSE SpMV (generic API), cuBLAS axpy/nrm2, SpMV timing |
| `env.sh` | Build/run environment (sourced by the scripts) |
| `run_all.sh` | Builds `heat` and runs the Bonus.1, Bonus.3 and Bonus.4 sweeps → `results/*.csv` |
| `profile.sh` | Nsight Compute (Bonus.2) and Nsight Systems UM metrics (Bonus.4) → `results/profiles/` |
| `plot_results.py` | Plots from the CSVs → `image/` (needs matplotlib) |

## Reproduce
```bash
cd HW4/Bonus
./run_all.sh            # build + all timing/error runs (a few minutes)
./profile.sh            # or: ./profile.sh names | ncu | um
python3 plot_results.py
```
Single run (after `source env.sh`): `./heat <dimX> <nsteps> [prefetch=1]`. Every run prints one line
`RESULT,dimX,nsteps,iters,prefetch,spmv_ms_total,first_spmv_ms,loop_ms,gflops,rel_error`.

## Notes on the JupyterLab environment
- `/usr/local/cuda` there has no cuSPARSE/cuBLAS headers. `env.sh` falls back to the pip wheels in
  `site-packages/nvidia/` (cuSPARSE 12.5.8, cuBLAS 12.8.4): adds `-I`, links through `.libs/` symlinks
  (the wheels ship only `libcusparse.so.12`) and sets `LD_LIBRARY_PATH`. On a normal CUDA install it just uses `-lcublas -lcusparse`.
- ncu cannot lock clocks on a MIG slice, so `profile.sh` uses `--clock-control none`.
- Timings printed by `heat` while running under ncu are meaningless (kernel replay).
- The Roofline figure (`image/bonus_q2_roofline.png`) was taken in the Nsight Compute GUI from
  `results/profiles/ncu_spmv_1048576.ncu-rep` (Details → GPU Speed Of Light → Roofline Double Precision).
