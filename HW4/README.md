# DD2360 HW4 – Thread Scheduling, CUDA Streams, NVIDIA Libraries and Unified Memory

Each question has its own folder with the source code, the report section (`*.md`) and the figures used in the report.

| Folder | Question | Main source | Report | Platform used |
|---|---|---|---|---|
| `Q1/` | Q1 Thread scheduling and execution efficiency | `warp_divergence.cu` (check only) | `Q1.md` | any CUDA GPU |
| `Q2/` | Q2 CUDA Streams | TODO | `Q2.md` | TODO |
| `Bonus/` | Bonus: cuSPARSE / cuBLAS and Unified Memory | `heat.cu` (from `hw4-heat-template.cu`) | `bonus.md` | KTH JupyterLab, H100 MIG 1g.10gb (`sm_90`) |

Requirements: CUDA toolkit (`nvcc`). Pick `-arch` for your GPU: `sm_75` (T4), `sm_89` (L4), `sm_90` (H100 / school GPU).

---

## Q1 – Thread Scheduling and Execution Efficiency

Q1 is answered analytically in `Q1/Q1.md`. The program below checks the warp and divergence counts.
```bash
cd Q1
nvcc -O2 -arch=sm_75 warp_divergence.cu -o warp_divergence
./warp_divergence          # the three cases of Q1.1 - Q1.3
./warp_divergence X Y      # any other picture size
```
More details: `Q1/README.md`.

## Q2 – CUDA Streams

TODO

## Bonus – NVIDIA libraries and Unified Memory

The heat-equation template completed with cuSPARSE (SpMV), cuBLAS (axpy, nrm2) and Unified Memory with optional prefetching.
```bash
cd Bonus
./run_all.sh            # build + all experiments -> results/*.csv
./profile.sh            # ncu roofline (Bonus.2) + nsys UM metrics (Bonus.4)
python3 plot_results.py # figures -> image/
```
On the KTH JupyterLab image cuSPARSE/cuBLAS are only available as pip wheels; `env.sh` handles this. More details: `Bonus/README.md`.

---

## Submission zip
```bash
cd ..   # repository root
zip -r HW4_GroupN.zip HW4 -x "HW4/**/*.zip"
```
