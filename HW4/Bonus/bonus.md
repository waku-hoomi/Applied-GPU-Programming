# Bonus  NVIDIA Libraries and Unified Memory

All numbers come from runs on the KTH JupyterLab server (H100 MIG slice, 16 SMs, CUDA 12.5;
cuSPARSE 12.5.8 and cuBLAS 12.8.4 from the pip wheels in the conda environment) on 2026-12-16.
Code: `heat.cu` (completed from `hw4-heat-template.cu`), usage `./heat <dimX> <nsteps> [prefetch=1]`.
`run_all.sh` and `profile.sh` regenerate all data (`results/*.csv`, `results/profiles/`); see `README.md`.

## Implementation

- `temp`, `tmp` and the three CSR arrays of A (values, column indices, row pointers) are
  allocated with `cudaMallocManaged`. A is built on the host by `matrixInit`, `temp` is
  initialized on the host; the time loop runs entirely on the GPU.
- Each time step: `cusparseSpMV` (generic API, CSR, `CUSPARSE_SPMV_ALG_DEFAULT`) computes
  `tmp = A * temp`; `cublasDaxpy` computes `temp = alpha * tmp + temp`; `cublasDnrm2`
  computes `||tmp||`, and the loop stops early when it falls below 1e-4.
- The template declared the legacy `cusparseMatDescr_t`. The legacy `csrmv` routines were
  removed in CUDA 12, so we use `cusparseSpMatDescr_t` / `cusparseDnVecDescr_t` with
  `cusparseSpMV_bufferSize` and `cusparseSpMV`.
- The convergence check uses `||tmp||` (as in the pseudocode): `tmp = A*temp` is the update,
  which goes to zero at steady state, while `||temp||` stays in the hundreds.
- The relative error is `||temp - exact|| / ||exact||` as defined in the assignment.
  `matrixInit` in the template never set `ArowPtr[0]`; we set it to 0.
- Prefetching (when `cudaDevAttrConcurrentManagedAccess` is 1, which it is on this system):
  A, its index arrays and `temp` are prefetched to the CPU before initialization, and all five
  arrays are prefetched to the GPU before the time loop. `prefetch=0` disables both.

## Bonus.1  SpMV FLOPS

**How we approximate the FLOPS.** A stores `nnz = 3*dimX - 6` non-zeros (rows 0 and
dimX-1 are empty). Every stored non-zero costs one multiplication and one addition, so one
SpMV performs `2 * nnz` floating-point operations. We time every `cusparseSpMV` call with a
pair of CUDA events and divide:

`FLOPS = 2 * nnz * (iterations - 1) / (total SpMV time - first SpMV time)`

The first call is excluded because it includes one-time costs (lazy kernel loading and
cuSPARSE setup): it takes about 4 ms, while every later call at small sizes takes about 13 µs.
Each value is the mean of 3 runs with nsteps = 1000.

| dimX | nnz | FLOP per SpMV | time per SpMV (µs) | GFLOP/s |
|---:|---:|---:|---:|---:|
| 1024 | 3066 | 6132 | 12.48 | 0.491 |
| 2048 | 6138 | 12276 | 12.96 | 0.947 |
| 4096 | 12282 | 24564 | 12.66 | 1.940 |
| 8192 | 24570 | 49140 | 13.25 | 3.708 |
| 65536 | 196602 | 393204 | 20.22 | 19.45 |
| 1048576 | 3145722 | 6291444 | 212.19 | 29.65 |

![SpMV GFLOP/s](image/bonus_q1_gflops.png)

From 1024 to 8192 the time per SpMV is almost constant (about 13 µs), so GFLOP/s grows
linearly with dimX: the problem is too small to fill the GPU and the time is set by launch
latency, not by work. Nsight Systems shows why the floor is this high: one `cusparseSpMV`
call launches three kernels, `csr_partition_kernel` (~3.1 µs), `csrmv_v3_kernel` (~3.0 µs)
and `vector_scalar_multiply_kernel` (~1.0 µs, scales the output by beta), plus the gaps
between launches. Only at dimX ≥ 65536 does the work dominate, and throughput saturates
around 30 GFLOP/s.

## Bonus.2  Roofline and Compute Workload (Nsight Compute)

Profiled kernel: `csrmv_v3_kernel` (the SpMV kernel itself; cuSPARSE also launches a
partition kernel and a scaling kernel per call), dimX = 1048576, grid 4916 × 128 threads.
On the MIG slice ncu cannot lock the clocks, so we profiled with `--clock-control none`;
ncu warns that the results may be less consistent.

![Roofline](image/bonus_q2_roofline.png)

*FP64 roofline of `csrmv_v3_kernel` (Nsight Compute). Ceilings from ncu at the current clock:
FP64 peak 4.05 TFLOP/s; L1 4.05 TB/s, L2 1.09 TB/s, DRAM 418.9 GB/s (ridge point at
9.68 FLOP/byte for DRAM). Achieved: 89.3 GFLOP/s at arithmetic intensity 0.18 (L1),
0.30 (L2) and 0.26 (DRAM) FLOP/byte.*

| Metric | Value |
|---|---:|
| Duration | 169.18 µs |
| DRAM throughput | 338.67 GB/s = 81 % of the 418.9 GB/s DRAM roof (the SOL section prints 123.97 %, see below) |
| Compute (SM) throughput | 37.16 % |
| FP64 performance | 89.3 GFLOP/s (hardware-counted) = 2 % of the 4.05 TFLOP/s FP64 peak |
| L1 hit rate / L2 hit rate | 16.3 % / 20.2 % |
| Executed IPC (active) | 1.50 |
| Highest pipeline | ALU (integer/logic), 27.2 % |
| Achieved occupancy | 96.5 % (theoretical 100 %) |

**Where the kernel sits on the roofline.** One SpMV row reads three values (3 × 8 B), three
column indices (3 × 4 B), one row pointer (4 B) and one element of `temp` (8 B), and writes
one element of `tmp` (8 B): about 56 B for 6 useful FLOP, so the algorithmic arithmetic
intensity is **≈ 0.107 FLOP/byte**. ncu measures 0.26 FLOP/byte at DRAM because it counts
every FP64 instruction the kernel executes (89.3 GFLOP/s × 169.18 µs ≈ 15.1 MFLOP, about
2.4× the 6.29 MFLOP the SpMV needs; FMAs count as 2, and the cuSPARSE kernel does extra
FP64 work such as the alpha scaling and partial-sum handling). Either way the kernel is
far left of the DRAM ridge point (9.68 FLOP/byte): **it is memory-bound**. On the chart
the achieved points sit on the DRAM slope, at 2 % of the FP64 peak.

The DRAM traffic agrees with our model: 338.67 GB/s × 169.18 µs = 57.3 MB, within 2.5 % of
the 58.7 MB we estimated, so every byte is loaded about once. That is 81 % of the DRAM
roof (418.9 GB/s), close to what a streaming kernel can reach in practice. The Speed Of
Light table reports "123.97 %" for the same bandwidth: it divides by a different peak
reference (≈ 273 GB/s), which we attribute to profiling on a MIG slice without locked
clocks (ncu warns that results may be inconsistent); the roofline, which ncu computes at
the current clock, gives the consistent 81 %. Measured end to end (including the
partition and scaling kernels and launch gaps) one call achieves ≈ 30 GFLOP/s (Bonus.1); the
main kernel alone does 6.29 MFLOP / 169.18 µs ≈ 37 GFLOP/s of useful work.

**Compute workload.** The SMs are busy only 37.6 % of the issue slots (IPC 1.5). The most
used pipeline is the integer ALU, not the FP64 units: the work is mostly index arithmetic
and address computation for the CSR structure, and the warps spend most of their time
waiting for memory. Occupancy (96.5 %) is not the limiter, and the low cache hit rates are
expected because every matrix element is used exactly once.

**Main optimization areas.**
1. **Reduce the bytes moved** (the only lever for a memory-bound kernel). A is a constant
   stencil (1, -2, 1): a dedicated stencil kernel needs no values, column indices or row
   pointers, which cuts the traffic from ≈ 56 B to ≈ 16 B per row (read `temp`, write
   `tmp`), up to ≈ 3.5× fewer bytes. Fusing the SpMV, the axpy and the norm into one kernel
   would also avoid re-reading `tmp` and `temp` in separate kernels. Lower precision
   (FP32) would halve the remaining traffic if the accuracy is acceptable.
2. **Remove per-call overhead.** Each `cusparseSpMV` call launches three kernels; the
   matrix never changes, so the partition step could be done once
   (`cusparseSpMV_preprocess`). End to end one call costs 212 µs versus 169 µs for the main
   kernel.
3. **Remove per-step synchronization** (dominant at small dimX, where one time step costs
   ≈ 65 µs while one SpMV costs ≈ 13 µs). `cublasDnrm2` in HOST pointer mode copies the
   norm back and synchronizes every step. Keeping the norm on the device, testing
   convergence only every k steps, or capturing the loop in a CUDA Graph would hide the
   launch latencies.
Compute-side changes (more FP64 throughput, higher occupancy) would not help: the kernel is
not limited by them.

## Bonus.3  Relative error vs nsteps (dimX = 1024)

| nsteps | iterations run | relative error |
|---:|---:|---:|
| 100 | 100 | 0.9893 |
| 1000 | 1000 | 0.9670 |
| 5000 | 5000 | 0.9255 |
| 10000 | 10000 | 0.8933 |
| 20000 | 20000 | 0.8458 |

![Relative error vs nsteps](image/bonus_q3_error.png)

The error decreases monotonically but stays large. The rod starts at 0 in the interior and
the exact (steady-state) solution is the straight line from 200 to 300, so at the start the
error is ≈ 1. Heat enters only from the two ends and spreads diffusively: with
`alpha = 0.4` (which plays the role of α·Δt/Δx²) a disturbance travels about
`sqrt(2 * 0.4 * n)` grid points in n steps, i.e. ≈ 126 points after 20000 steps, out of 1024.
Consistent with this, `1 - error` grows like `sqrt(nsteps)`: from 1000 to 10000 steps (×10)
it grows from 0.033 to 0.107 (×3.2 ≈ √10). Reaching the steady state needs on the order of
dimX² / alpha ≈ 2.6 million steps. The early-exit test `||tmp|| < 1e-4` never fired: every
run used all nsteps iterations. The scheme stays stable because alpha = 0.4 < 0.5.

## Bonus.4  Prefetching in Unified Memory

Mean of 3 runs, nsteps = 100.

| dimX | first SpMV, no prefetch (ms) | first SpMV, prefetch (ms) | loop, no prefetch (ms) | loop, prefetch (ms) | loop saved |
|---:|---:|---:|---:|---:|---:|
| 1024 | 4.21 | 4.04 | 10.71 | 10.51 | 1.9 % |
| 65536 | 5.11 | 4.17 | 12.19 | 11.59 | 4.9 % |
| 1048576 | 11.67 | 4.30 | 48.96 | 41.64 | 14.9 % |
| 16777216 | 103.33 | 7.02 | 578.88 | 482.24 | 16.7 % |

![Prefetch vs no prefetch](image/bonus_q4_prefetch.png)

The steady-state SpMV time is the same with and without prefetching (e.g. 3.05 vs 3.04 ms
per call at dimX = 16777216). The whole difference is in the **first** SpMV: without
prefetching the data still sits in host memory when the GPU first touches it, so the GPU
page-faults and the driver migrates pages on demand. The saved loop time (7.3 ms at 1M,
96.6 ms at 16M) matches the difference in the first SpMV (7.4 ms and 96.3 ms). The benefit
grows with the problem size because more pages have to be migrated.

Nsight Systems UM metrics at dimX = 1048576:

| | no prefetch | prefetch |
|---|---:|---:|
| Host-to-device UM transfers | 1096 | 25 |
| Data migrated HtoD | 50.336 MB | 50.336 MB |
| Average transfer size | 0.046 MB | 2.013 MB |
| Total HtoD transfer time | 3.47 ms | 1.12 ms |
| GPU page faults | 368 | none reported |
| CPU page faults | 145 | none reported |

The same 50.3 MB moves in both cases. This is exactly the data first written on the host:
A (24 MiB), column indices (12 MiB), row pointers (4 MiB) and `temp` (8 MiB) = 48 MiB
= 50.3 MB; `tmp` is first touched on the GPU and never migrates. Without prefetching it
moves in 1096 small fault-driven chunks (median 8 KB) at ≈ 14.5 GB/s of transfer time, plus
the cost of servicing 368 GPU faults during the first kernel. With prefetching it moves in
25 chunks of ≈ 2 MB at ≈ 45 GB/s, before the time loop starts, and no faults are recorded.
The CPU faults without prefetching come from the host's first touch of the fresh managed
allocations during initialization; prefetching to the CPU first populates those pages.
