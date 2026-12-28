# GPT-2 124M FP32: Unified Memory (Topic 6)

Branch `feiyu-unified-memory`, based on `main` (`45be83f`). It replaces the explicit `cudaMalloc` / `cudaMemcpy` memory management of `train_gpt2_fp32.cu` with Unified Memory. No kernel is changed.

**Status:** built and run on a Colab Tesla T4 (driver 580.82.07, CUDA 13.0) on 2026-12-28. All modes pass numerical validation. See [Results](#results).

## Memory modes

One binary contains all variants. The environment variable `MEM_MODE` selects one:

| `MEM_MODE` | Allocation | CPU/GPU transfers | Hints |
| :--- | :--- | :--- | :--- |
| `explicit` (default) | `cudaMalloc` | `cudaMemcpy` | none, original llm.c behaviour |
| `um` | `cudaMallocManaged` | page migration on demand | none |
| `um_advise` | `cudaMallocManaged` | page migration on demand | `cudaMemAdvise` |
| `um_prefetch` | `cudaMallocManaged` | `cudaMemPrefetchAsync` | `cudaMemAdvise` |

| Buffer | Used by | Hint | Prefetch |
| :--- | :--- | :--- | :--- |
| parameters, gradients, AdamW `m` and `v`, activations | GPU (CPU only fills the parameters once) | preferred location = GPU | to GPU once, after allocation, if it fits |
| `inputs`, `targets` | CPU writes, GPU reads, every step | read mostly | to GPU every step |
| `acts.losses`, logits when sampling | GPU writes, CPU reads | (part of activations) | to CPU before the read, back to GPU after |

## Code changes

- `llmc/unified_memory.h` (new): mode selection, allocation, hints, prefetching. Supports the CUDA 12 and CUDA 13 signatures of `cudaMemAdvise` / `cudaMemPrefetchAsync`.
- `train_gpt2_fp32.cu`: allocations and copies go through that header. In UM modes the checkpoint is read directly into managed memory, and the CPU reads the losses and logits in place.
- `test_gpt2_fp32.cu`: prints the memory mode.
- `scripts/um_benchmark.sh` (new): validation, benchmark and profiling runs.

A plain CPU access is not ordered with GPU work the way `cudaMemcpy` is. The UM modes therefore call `cudaDeviceSynchronize()` before the CPU writes a new batch and before it reads results.

## Run on Colab (T4)

Choose Runtime > Change runtime type > T4 GPU. Run the commands in a terminal, or in cells that start with `%%bash`.

### 1. Setup

```bash
cd llm.c
nvidia-smi
nvcc --version
pip install -q tiktoken requests tqdm
python dev/data/tinyshakespeare.py
chmod +x dev/download_starter_pack.sh
./dev/download_starter_pack.sh
make test_gpt2fp32cu train_gpt2fp32cu
```

### 2. Validation

Every mode must print `PASS` before benchmarking (`overall okay: 1` and the gradient check `TENSOR OK`).

```bash
./scripts/um_benchmark.sh test
```

### 3. Step latency

Run all modes in the same Colab session. Different sessions are not comparable. The script first does 5 unmeasured warm-up runs, because a cold T4 is faster until it reaches its 70 W power cap.

```bash
BATCHES="4 8" REPEATS=3 ./scripts/um_benchmark.sh bench
```

### 4. More data than GPU memory

```bash
BATCHES="12" REPEATS=1 WARMUP=0 ./scripts/um_benchmark.sh bench
```

Buffer sizes computed from the allocation code (T=1024, without CUDA overhead):

| Batch size | Buffers |
| ---: | ---: |
| 4 | 7.7 GiB |
| 8 | 13.5 GiB |
| 12 | 19.3 GiB |

`explicit` runs out of GPU memory above batch size 8. The UM modes can allocate the buffers, but on the standard Colab runtime (12.7 GB RAM, no swap) they run out of **host** memory and are killed (`failed_137`), see [Results](#results). This can also crash the notebook, so run this step last, or use a high-RAM runtime. Do not use a batch size above 15: the `int` offset `l * B * NH * T * T` overflows at 16.

### 5. Page faults and migrations

```bash
BATCHES="4" ./scripts/um_benchmark.sh profile
```

The numbers are in `um_results/profile_b4_<mode>_stats.txt`. Fault tracing slows the program down, so take step times only from step 3.

### 6. Save the results

Colab deletes its files when the session ends. Download `um_results.tar.gz` afterwards.

```bash
tar --exclude='*.nsys-rep' -czf um_results.tar.gz um_results
```

`um_results/bench.csv` has one row per run. The first step is a separate column, because it also allocates and populates memory. The program's own "total average iteration time" includes that step.

## Results

Tesla T4 (15 GiB, 70 W), Colab standard runtime (2 CPUs, 12.7 GB RAM), T=1024. Data: `results_feiyu_um/bench_t4.csv` and `results_feiyu_um/profile_b4_t4.csv`, transcribed from the notebook output.

**Validation:** all four modes print `overall okay: 1`, and all gradient checks are `TENSOR OK`.

**Step time**, mean of 3 runs. "Steady" excludes the first step. Batch 4 uses the `2_warm` runs.

| Mode | B=4 first step | B=4 steady | B=8 first step | B=8 steady |
| :--- | ---: | ---: | ---: | ---: |
| `explicit` | 1264 ms | 1262.9 ms | 2541 ms | 2555.3 ms |
| `um` | 1532 ms | 1263.7 ms | 3020 ms | 2559.7 ms |
| `um_advise` | 1372 ms | 1263.3 ms | 2716 ms | 2562.9 ms |
| `um_prefetch` | 1271 ms | 1265.2 ms | 2556 ms | 2554.7 ms |

- In steady state all modes are within 0.3% of `explicit`.
- The cost of UM is in the first step: +268 ms (B=4) and +478 ms (B=8) for `um`. Prefetching reduces it to +7 ms and +15 ms.

**nsys, B=4, 74 steps:**

| Mode | GPU page faults | Host to device | Total `memset` time |
| :--- | ---: | ---: | ---: |
| `explicit` | not applicable | 500 MB in 154 copies | 252 ms |
| `um` | 78,231 | 289 MB in 8,500 migrations | 709 ms |
| `um_advise` | 23,569 | 232 MB in 6,703 migrations | 374 ms |
| `um_prefetch` | none recorded | 502 MB in 468 migrations | 254 ms |

All modes clear the same 57.4 GB with `memset`, so the extra time in `um` and `um_advise` is consistent with first-touch page faults.

**More data than GPU memory:**

| Batch size | `explicit` | `um` / `um_advise` / `um_prefetch` |
| ---: | :--- | :--- |
| 10 | out of GPU memory | one step (4249 / 3992 / 3851 ms), then killed: host memory full |
| 12 | out of GPU memory | validation loss only, no training step, then host memory full |

At batch size 10, available host memory fell from about 11 GB to 1.3 GB (sampled every 5 s), which is much more than the roughly 1.5 GiB that does not fit on the GPU. We did not find out why. The single B=10 step is not a performance result.

**Pitfalls**

- Thermal and power throttling: from a cold start, B=4 `explicit` drifted from about 1000 to 1260 ms per step. The first round of `1_cold_start` therefore makes the modes that ran later look slower. Warm up first, and compare later rounds only. In the warm runs the SM clock averaged 720 MHz with the power cap active.
- There is no profile for B=10: the host ran out of memory before it could run.
