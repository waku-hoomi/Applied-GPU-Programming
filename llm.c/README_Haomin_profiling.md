# FP32 LayerNorm and causal softmax on a Tesla T4

Haomin Zhang, Topic 1. The implementation is in [1768966](https://github.com/waku-hoomi/Applied-GPU-Programming/commit/1768966) on `haomin-profiling-optimizing`, based on `45be83f`. We tested the GPT-2 124M FP32 trainer with TinyShakespeare on one Colab Tesla T4 (70 W, driver 580.82.07), CUDA 13.0.88, Nsight Systems and Compute 2025.3.1. The benchmark uses `nvcc -O3 --use_fast_math -std=c++17 -arch=sm_75 -lineinfo`, with TF32 disabled.

## What changed

[The trainer](train_gpt2_fp32.cu) and [the microbenchmark](dev/cuda/profile_fp32_forward.cu) share the same launch functions and [new kernels](llmc/fp32_forward.cuh). The attention path uses scaled causal softmax on [B × heads, T, T]. The separate vocabulary benchmark in `dev/cuda/softmax_forward.cu` measures a different operation.

- **LayerNorm.** The original warp computes the mean, then the centered variance, then the affine output in three input passes. For aligned C = 768 rows each lane now loads six float4 vectors and reuses them across all three stages. The mean uses round-to-nearest division to keep the constant-row test accurate under fast math. The kernel saves the statistics needed by the backward pass. Blocks changed from 512 to 128 threads.
- **Causal softmax.** The original kernel uses online normalization and rereads scores to recompute exponentials. For T = 64 or 1024, each lane now caches up to T/32 values. Invalid scores contribute zero to the sum. The warp reduces the max and sum and reuses the exponentials to write only the valid prefix. The following dense GEMM reads the masked triangle, so the trainer clears the attention buffer once on allocation in all modes.
- **Limits.** Unsupported fast-path shapes use the original kernels with their original constraints. At T = 1024 the cached softmax uses 63 registers per thread, and LayerNorm uses 58. The compiler reported no spills on sm_75. Extending the same approach to longer rows can increase register pressure.

`FWD_MODE=base` selects the two original kernels with the shared initialization. `ln` or `sm` selects one change. `both` is the default. On the integrated branch these switches affect only the two kernels. Use the pinned commits below for a comparison that isolates each group member's work.

## Kernel measurements

![Latency of the original and cached kernels](results_haomin/kernels.png)

Each measurement uses the median of ten paired rounds of 50 launches per variant after warm-up, alternating their order. The CUDA-event interval excludes host transfers, input generation and correctness checks. The useful payload for LayerNorm is 4 × (2 × BT × C + 2 × BT) bytes, excluding shared affine parameters. For softmax it is 4 × B × heads × T × (T + 1) bytes, counting a read and write of each valid element. Divide by elapsed seconds and 10⁹ for effective GB/s. Nsight Compute counters are from a separate run, one launch per variant.

| Kernel | Median µs | Effective GB/s | DRAM read MB | DRAM write MB | DRAM % of sustained peak | Warp instructions |
|---|---:|---:|---:|---:|---:|---:|
| LayerNorm original | 187.38 | 134.48 | 24.50 | 12.76 | 62.40 | 3,891,200 |
| LayerNorm cached | 114.56 | 219.96 | 14.74 | 13.79 | 79.94 | 987,136 |
| Causal softmax original | 1098.71 | 183.42 | 156.37 | 121.74 | 78.83 | 28,694,064 |
| Causal softmax cached | 989.16 | 203.73 | 128.59 | 120.25 | 80.25 | 26,300,928 |

LayerNorm sped up 1.64× with 40% fewer DRAM reads and 75% fewer warp instructions. The softmax baseline already reached 79% of sustained DRAM throughput. Caching reduced reads by 18%, but writes were almost unchanged. This helps explain its smaller 1.11× speedup. The paired measurements compare whole kernels, so they cannot isolate the effect of any single instruction or block size.

## Numerical and training checks

The microbenchmark checks outputs against a double-precision CPU reference, including constant rows, extreme logits, a masked future maximum, row sums, exact zeros above the diagonal, and fallback shapes. Absolute tolerance is 2e-5 except for rstd (1e-4) and masked entries (zero). The FP32 test now propagates failed gradient checks and nonfinite values into its exit status. All four modes passed the PyTorch fixture at B = 4, T = 64, including logits, gradients and ten losses. The greatest absolute loss difference across the four modes was 0.000027 at printed precision.

One unmeasured epoch on the original code preceded the following unprofiled runs. Each used B = 4, T = 1024, 12 heads, C = 768. Latencies average steps 2 to 74, throughput is 4,096 tokens divided by mean seconds per step. See [training.csv](results_haomin/training.csv) for the first step, all-step means and median. [steps.csv](results_haomin/steps.csv) retains individual losses and timings.

| Run order | Configuration | Mean ms | Tokens/s | Loss at test step 9 |
|---:|---|---:|---:|---:|
| 1 | base | 1355.75 | 3021 | 0.376509 |
| 2 | ln | 1352.53 | 3028 | 0.376511 |
| 3 | sm | 1348.04 | 3038 | 0.376510 |
| 4 | both | 1334.36 | 3070 | 0.376510 |
| 5 | orig, untouched 45be83f | 1354.51 | 3024 | 0.376510 |

A forward pass uses 25 LayerNorm calls and 12 causal softmax calls. Multiplying the isolated time savings by these counts predicts about 3.14 ms per step. The sequential run showed a larger 21.39 ms difference between base and both (1.58%). Changing GPU clocks and cache behavior limit attribution. In the [order check](results_haomin/order.csv), the four 12-step runs averaged 1332.96, 1341.62, 1355.62 and 1349.07 ms after excluding each first step. The two original runs averaged 1341.01 ms and the two cached runs 1348.62 ms (+0.57%). This reversal gives no consistent evidence of an end-to-end training speedup from the two forward kernels alone.

The [Nsight Systems summary](results_haomin/nsys.csv) confirms the fast paths ran in the trainer. Across seven forwards the 175 LayerNorm calls averaged 187.01 → 112.42 µs and the 84 softmax calls averaged 1099.91 → 974.16 µs. Their original shares were only 0.5% and 1.4% of GPU kernel time in this short trace.

## Same-session group comparison

| Version | Source | Mean ms, steps 2–74 | Tokens/s |
|---|---|---:|---:|
| Original | 45be83f | 1354.51 | 3024 |
| Prefetched Unified Memory | fbba1a7 | 1346.94 | 3041 |
| Cached LayerNorm and softmax | 1768966 | 1334.36 | 3070 |
| cuBLASLt with 0 MB workspace | 7195c4e | 1319.89 | 3103 |
| All three, prefetch and 0 MB | 19c5534 | 1314.37 | 3116 |

All versions passed the numerical fixture on the same T4. The merged version finished 2.96% faster in step latency than the untouched original in this session. We ran one epoch per version. The traces show variation within a single run, so small gaps between versions are uncertain. The separate group branches and combined version use different GEMM and memory settings. Only the four individual switches above isolate the two forward kernels.

![Step latency across variants](results_haomin/steps.png)

The [integrated test matrix](results_haomin/integration_checks.csv) covers all four memory modes with workspace limits of 0 and 32 MB, using both optimized kernels. All eight passed. The [short traces](results_haomin/page_faults.csv) contain 1,479 CPU Unified Memory fault event records for each of the two prefetch configurations. No GPU fault events were recorded. These counts come from Nsight Systems SQLite event rows, not transferred bytes or unique pages. Explicit-memory runs have no Unified Memory counts.

## Reproduction on a Colab T4

Run the following inside `llm.c/` from a full clone of the group repository with the three team branches available. In a notebook, use `%%bash` and change to that directory at the start of each cell. The scripts use Python 3, nvcc, cuBLAS/Lt, tar, git and matplotlib. Profiling needs Nsight Systems and Compute with counter access.

```bash
nvidia-smi
nvcc --version
bash dev/download_starter_pack.sh
make test_gpt2fp32cu train_gpt2fp32cu
FWD_MODE=both ./test_gpt2fp32cu
```

For the independent study check out `haomin-profiling-optimizing` **before** running the commands below. For the full comparison run on the integrated `main` branch and set `extra=--integration`. Use a separate output directory per experiment. The script builds independent binaries from Git archives without changing the working tree. It runs each training benchmark with profiling disabled, then collects separate traces.

```bash
set -e
extra=""  # on integrated main use extra=--integration
out=/tmp/forward-study
for phase in build check micro ncu train summary order nsys; do
    python scripts/forward_bench.py "$phase" --out "$out" $extra
done
python scripts/plot_forward.py "$out"
cat "$out/training.csv"
```

The training flags are `-b 4 -t 1024 -v 100000 -s 100000 -m 1 -g 2`. Validation and sampling still run outside the timed steps. The order check uses four 12-step runs in the sequence base, both, both, base. Nsight Systems uses four training steps plus two validation forwards and one sampling forward from a separate short input. Profile totals therefore cover seven forwards. Do not mix their durations with the 74-step latency results. If counters are unavailable, omit the ncu phase and report that limitation.

[CUDA effective bandwidth](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation) · [Nsight Compute profiling metrics](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
