# GPT-2 124M FP32: Unified Memory (Topic 6)

Branch `feiyu-unified-memory`, based on `main` (`45be83f`). It replaces the explicit `cudaMalloc` / `cudaMemcpy` memory management of `train_gpt2_fp32.cu` with Unified Memory. No kernel is changed.

**Status:** code written, not yet compiled with `nvcc` or run on a GPU. There are no results yet.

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

Run all modes in the same Colab session. Different sessions are not comparable.

```bash
BATCHES="4 8" REPEATS=3 ./scripts/um_benchmark.sh bench
```

### 4. More data than GPU memory

```bash
BATCHES="12" REPEATS=1 ./scripts/um_benchmark.sh bench
```

Buffer sizes computed from the allocation code (T=1024, without CUDA overhead):

| Batch size | Buffers |
| ---: | ---: |
| 4 | 7.7 GiB |
| 8 | 13.5 GiB |
| 12 | 19.3 GiB |

The T4 has 15 GiB, so we expect `explicit` to report `out_of_memory` at batch size 12, while the UM modes can page to host memory. They also need enough free host RAM for the part that does not fit. Do not use a batch size above 15: the `int` offset `l * B * NH * T * T` overflows at 16.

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
