# Applied GPU Programming

## GPT-2 124M FP32 project

We profiled and optimized [llm.c](llm.c/) on a Colab Tesla T4 with TinyShakespeare. The combined trainer supports Unified Memory, warp-level forward kernels and cuBLASLt with fused bias.

[Run the T4 notebook in Colab](https://colab.research.google.com/github/waku-hoomi/Applied-GPU-Programming/blob/main/llm.c/forward_study.ipynb) · [Measured results](llm.c/results_haomin/training.csv) · [Step latencies](llm.c/results_haomin/steps.png)

| Contributor | Implementation and experiments | Runtime setting used for the combined run |
|---|---|---|
| Feiyu Chen | [Unified Memory](llm.c/README_Feiyu_unified_memory.md) | `MEM_MODE=um_prefetch` |
| Haomin Zhang | [LayerNorm and causal softmax profiling](llm.c/README_Haomin_profiling.md) | `FWD_MODE=both` |
| De-Chi Hao | [cuBLASLt forward GEMM](llm.c/README_Dechi_cublas.md.md) | `LT_WORKSPACE_MB=0` |

### Quick validation

From the repository root on a T4 with the CUDA toolkit, run the following in a Bash shell.

```bash
cd llm.c
bash dev/download_starter_pack.sh
make test_gpt2fp32cu train_gpt2fp32cu
export MEM_MODE=um_prefetch FWD_MODE=both LT_WORKSPACE_MB=0
./test_gpt2fp32cu
./train_gpt2fp32cu -b 4 -t 1024 -v 100000 -s 100000 -m 1 -g 2
```

Check for `TENSOR OK` and `overall okay: 1`. Without environment overrides, the integrated trainer uses explicit memory, both cached forward kernels and a 32 MB workspace limit. Use [the comparison script](llm.c/scripts/forward_bench.py) with `--integration` to rebuild the original and individual versions from Git history.

The [study](llm.c/README_Haomin_profiling.md) reports kernel timings, effective bandwidth, Nsight counters, a run-order check and same-session group results. The combined configuration averaged 1314.37 ms per step compared with 1354.51 ms for the untouched original in one 74-step run per configuration, excluding step 1. Changes in the two forward kernels alone did not consistently reduce full-step latency.
