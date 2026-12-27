# GPT-2 124M FP32 Optimization: cuBLASLt Epilogue Bias Fusion

This branch (`dechi-cublas`) optimizes the forward matrix multiplication (`matmul_forward`) in `llm.c`'s FP32 GPT-2 124M training pipeline on an NVIDIA Tesla T4 GPU by replacing the custom CUDA kernel with `cuBLASLt` and fusing the bias addition via `CUBLASLT_EPILOGUE_BIAS`.

## Key Changes
* **`llm.c/train_gpt2_fp32.cu`**:
  * Replaced `matmul_forward_kernel4` with `cublasLtMatmul` using `CUBLASLT_EPILOGUE_BIAS` (commit `880bcd2`).
  * Added configurable workspace size via the `LT_WORKSPACE_MB` environment variable (`0`, `4`, or `32` MB; default `32` MB).
  * Implemented lazy initialization for `cublasLtHandle_t` inside `matmul_forward` to ensure compatibility with `test_gpt2_fp32.cu` (commit `81ab565`).
* **`llm.c/train_gpt2_fp32_baseline.cu`**: Unmodified baseline backup for comparison.

## Hardware & Software Environment
* **GPU:** NVIDIA Tesla T4 (15,360 MiB VRAM, 70W power cap)
* **Driver / CUDA:** Driver `580.82.07`, CUDA `13.0` (`nvcc V13.0.88`)
* **Dataset:** TinyShakespeare (`dev/data/tinyshakespeare.py`)
* **Precision:** FP32 (`TF32` disabled)

## Reproduction Steps

### 1. Prepare Dataset & Starter Pack
```bash
cd llm.c
pip install -q tiktoken requests tqdm
python dev/data/tinyshakespeare.py
chmod +x dev/download_starter_pack.sh
./dev/download_starter_pack.sh
```

### 2. Compile
```bash
make test_gpt2fp32cu train_gpt2fp32cu
```

### 3. Numerical Verification
Verify correctness across workspace configurations (must output `overall okay: 1`):
```bash
LT_WORKSPACE_MB=0  ./test_gpt2fp32cu | tail -n 3
LT_WORKSPACE_MB=4  ./test_gpt2fp32cu | tail -n 3
LT_WORKSPACE_MB=32 ./test_gpt2fp32cu | tail -n 3
```

### 4. Performance Benchmarking
Measure average iteration time (`B=4`, `T=1024`, 74 steps):
```bash
LT_WORKSPACE_MB=0  ./train_gpt2fp32cu | tail -n 2
LT_WORKSPACE_MB=4  ./train_gpt2fp32cu | tail -n 2
LT_WORKSPACE_MB=32 ./train_gpt2fp32cu | tail -n 2
```

### 5. Profiling with Nsight Systems
```bash
LT_WORKSPACE_MB=32 nsys profile --stats=true -o v2_cublaslt_report ./train_gpt2fp32cu
nsys stats --report cuda_gpu_kern_sum v2_cublaslt_report.nsys-rep | head -n 20
```

## Summary of Results (Tesla T4, FP32)
| Version | Implementation | Validation | Session 1 (ms/iter) | Session 2 (ms/iter) |
| :--- | :--- | :--- | :--- | :--- |
| **v0 (Baseline)** | `matmul_forward_kernel4` (fused bias) | `overall okay: 1` | `1044.66` | — |
| **v1 (cuBLAS)** | `cublasSgemm` + `add_bias_kernel` | `overall okay: 1` | `1048.36` | — |
| **v2 (cuBLASLt)** | `CUBLASLT_EPILOGUE_BIAS` (`WS=0 MB`) | `overall okay: 1` | **`991.39`** | **`1152.30`** |
| **v2 (cuBLASLt)** | `CUBLASLT_EPILOGUE_BIAS` (`WS=4 MB`) | `overall okay: 1` | `1049.79` | `1194.51` |
| **v2 (cuBLASLt)** | `CUBLASLT_EPILOGUE_BIAS` (`WS=32 MB`) | `overall okay: 1` | `1052.75` | `1194.42` |

*Note: Separate Colab sessions allocated T4 instances with slightly different clock speeds/load; compare `v0/v1/v2` within Session 1 and workspace sweep consistency within Session 2.*