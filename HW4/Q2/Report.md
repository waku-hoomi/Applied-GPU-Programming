# Multi-Stream CUDA Matrix Multiplication Report

## Experimental Environment
- **Platform:** Google Colab
- **GPU:** NVIDIA Tesla T4 (`sm_75`)
- **Precision:** Single-precision floating point (`-DUSE_FLOAT`)
- **Host Memory:** Pinned memory (`cudaMallocHost`) for true asynchronous H2D/D2H transfers
- **Thread Block Size:** `BLOCK_SIZE = 16` ($16 \times 16$ threads per block)

---

## 1. Correctness Validation (Row-Segmented Multi-Stream)

The modified row-segmented multi-stream implementation (`matMul_streams_row.cu`) works correctly across all tested matrix dimensions ($M = 1024, 2048, 4096, 8192$). All runs passed verification:

| Matrix Dimension ($M$) | $S_{\text{seg}}$ | Streams | End-to-End Time (ms) | Verification |
| :---: | :---: | :---: | :---: | :---: |
| 1024 | 256 | 4 | 8.395 | PASS |
| 2048 | 256 | 4 | 45.135 | PASS |
| 4096 | 256 | 4 | 322.323 | PASS |
| 8192 | 256 | 4 | 2792.596 | PASS |

**Validation Method:**
Because full CPU verification of matrix multiplication has $O(M^3)$ complexity and becomes prohibitively slow for large dimensions ($M \ge 4096$), a CPU-based sampled verification routine (`verifySampled`) was implemented. It randomly selects target coordinates $(r, c)$—**500 samples** for $M \le 1024$ and **100 samples** for $M > 1024$—and recomputes the dot product in `double` precision on the CPU. The GPU result is accepted if the absolute difference stays within the floating-point tolerance (`EPSILON = 1e-3f`, relaxed by $10\times$ for $M > 1024$ to account for accumulated rounding error).

> **[INSERT SCREENSHOT HERE]**  
> *Colab terminal output showing `verify=PASS` for `./matMul_row` across $M = 1024, 2048, 4096, 8192$. (Use the verification output screenshot `image_b4b0ff.png`.)*

---

## 2. Nsight Systems Timeline Analysis (Row-Segmented)

The Nsight Systems timeline for `M = 4096, S_seg = 256, 4 streams` confirms that communication and computation overlap effectively across multiple CUDA streams.

> **[INSERT SCREENSHOT HERE]**  
> *Nsight Systems Timeline View of `row_4096_s256.nsys-rep` showing Stream 13–16 and the `[All Streams]` row. (Use `row_4096_s256` timeline screenshot.)*

**Key Observations:**
- **Stream 13 Overhead (`27.6%` vs. `24.1%–24.2%`):** Stream 13 (corresponding to `stream 0`) performs the single initial H2D transfer of the full matrix $B$ (visible as the thicker green block at the start of the timeline). Using `cudaEventRecord(b_ready)` and `cudaStreamWaitEvent`, the other three streams wait until $B$ is ready before launching their respective work.
- **Concurrent Kernel Execution:** In the `[All Streams]` row, blue `matrixMulRowKernel` bars stack into two overlapping layers, proving that multiple streams execute kernels concurrently on the Tesla T4.
- **Asynchronous Transfers & Compute-Bound Profile:** Because host memory is allocated with `cudaMallocHost`, the green H2D and purple D2H transfers execute asynchronously alongside kernels on other streams. However, the blue kernel blocks dominate the timeline duration, indicating that at $M = 4096$ and $S_{\text{seg}} = 256$, execution is primarily compute-bound rather than transfer-bound.
- **Non-blocking Host Thread:** The main CPU thread (`[1451] matMul_row`) spends nearly the entire execution window inside `cudaDeviceSynchronize()`, confirming that all segment operations were queued asynchronously to the GPU.
- **Dynamic Kernel Duration:** Kernel bars become noticeably shorter after approximately `+850 ms`, which reflects reduced initial resource contention (after matrix $B$'s transfer completes) and/or GPU boost clock ramp-up.

---

## 3. Performance Evaluation & Segment Size Tuning (Row-Segmented)

> **[INSERT IMAGE HERE]**  
> *Bar chart `q3_bar_chart.png` comparing 1-stream baseline, 4-stream ($S_{\text{seg}} = 4$), and 4-stream (best $S_{\text{seg}}$) across $M = 1024$ to $16384$ (log scale).*

| $M$ | 1-stream Baseline (ms) | 4-stream, $S_{\text{seg}}=4$ (ms) | Best 4-stream Setting | Speedup vs. Baseline |
| :---: | :---: | :---: | :---: | :---: |
| 1024 | ~6.8–7.0 | 6.837 | $S_{\text{seg}} = 16$ (**5.595 ms**) | ~1.25x |
| 2048 | 49.446 | 60.204 | $S_{\text{seg}} = 64$ (**40.850 ms**) | **1.21x** |
| 4096 | 344.098 | 868.645 | $S_{\text{seg}} = 16$ (**328.041 ms**) | **1.05x** |
| 8192 | 2867.028 | 8765.242 | $S_{\text{seg}} = 16$ (**2820.675 ms**) | **1.02x** |
| 16384 | 29878.273 | 73297.732 | $S_{\text{seg}} = 16$ (**27817.290 ms**) | **1.07x** |

**Impact of Segment Size ($S_{\text{seg}}$) on Performance:**
- **Too small ($S_{\text{seg}} = 4$ rows):** Performance degrades severely as $M$ grows, becoming **2.5x–3.1x slower** than the 1-stream baseline at $M \ge 4096$ (e.g., `73,297.732 ms` vs. `29,878.273 ms` at $M = 16384$). Two factors cause this bottleneck:
  1. **Excessive launch and DMA overhead:** Partitioning $M = 16384$ into 4-row segments generates 4,096 segments (over 12,000 asynchronous CUDA operations).
  2. **Thread underutilization:** Since `BLOCK_SIZE = 16`, a segment height of `4` forces 75% of the threads in every thread block (12 out of 16 rows) to sit idle due to boundary checks.
- **Optimal range ($S_{\text{seg}} = 16$ or $64$ rows):** Setting $S_{\text{seg}}$ to an exact multiple of `BLOCK_SIZE` eliminates wasted threads while keeping enough segments in flight to overlap H2D/D2H transfers with computation. $S_{\text{seg}} = 16$ consistently yielded the best or near-best timing across $M = 1024, 4096, 8192, 16384$.
- **Too large ($S_{\text{seg}} = 256, 1024$ rows):** Increasing $S_{\text{seg}}$ further reduces the number of segments available to pipeline across the 4 streams, causing performance to converge back toward the 1-stream baseline (e.g., `28,872.891 ms` for $S_{\text{seg}}=1024$ at $M=16384$).
- **Diminishing speedup with larger $M$:** Because computation scales as $O(M^3)$ while data transfer scales as $O(M^2)$, compute time completely dominates large matrices, naturally limiting the maximum achievable speedup from communication-computation overlap.

---

## 4. Tile-Segmented Multi-Stream Implementation

In `matMul_streams_tile.cu`, the segmentation unit was changed from row strips to 2D tiles ($T \times T$). Instead of transferring the full matrix $B$ once and synchronizing with an event, each stream independently transfers an $A$ row-strip (`cudaMemcpyAsync`), a $B$ column-strip (`cudaMemcpy2DAsync`, strided to compact), executes `matrixMulTileKernel`, and writes the $C$ tile back (`cudaMemcpy2DAsync`, compact to strided) in a round-robin schedule across 4 streams.

### 4.1 Correctness Validation
All tested dimensions passed the same CPU sampled verification (`verifySampled`):

| Matrix Dimension ($M$) | Tile Size | Streams | End-to-End Time (ms) | Verification |
| :---: | :---: | :---: | :---: | :---: |
| 1024 | $256 \times 256$ | 4 | 5.791 | PASS |
| 2048 | $256 \times 256$ | 4 | 36.647 | PASS |
| 4096 | $256 \times 256$ | 4 | 300.068 | PASS |
| 8192 | $256 \times 256$ | 4 | 2576.650 | PASS |

> **[INSERT SCREENSHOT HERE]**  
> *Colab terminal output showing `verify=PASS` for `./matMul_tile` across $M = 1024, 2048, 4096, 8192$. (Same screenshot `image_b4b0ff.png` as Section 1.)*

### 4.2 Nsight Systems Timeline Analysis

> **[INSERT SCREENSHOT HERE]**  
> *Nsight Systems Timeline View of `tile_4096_t256.nsys-rep` showing Streams 13–16 and `[All Streams]`. (Use `tile_4096_t256` timeline screenshot.)*

**Key Observations:**
- **Perfect Load Balance (`25.0%` per stream):** Unlike the row-segmented version where Stream 13 carried extra load for $B$, all four streams (Streams 13–16) show an exact **25.0%** distribution because the 256 tiles ($16 \times 16$) are evenly assigned round-robin with no global barrier event.
- **Higher Memory Transfer Density:** The timeline shows a much denser pattern of green (H2D) and purple (D2H) blocks interleaved with short blue kernel blocks. This reflects the repeated transfers of $A$ and $B$ strips and the overhead of strided `cudaMemcpy2DAsync` calls.
- **Pipeline Overlap:** Throughout the execution window (`+350 ms` to `+780 ms`), data transfers and kernel computations continuously overlap across the 4 streams while the host thread waits in `cudaDeviceSynchronize()`.

### 4.3 Performance Evaluation & Tile Size Selection

> **[INSERT IMAGE HERE]**  
> *Bar chart `q4_bar_chart.png` comparing 1-stream baseline, 4-stream ($T = 256$), and 4-stream (best Tile) across $M = 1024$ to $16384$ (log scale).*

| $M$ | 1-stream Baseline (ms) | 4-stream, $T=256$ (ms) | Best 4-stream Setting | Speedup vs. Baseline |
| :---: | :---: | :---: | :---: | :---: |
| 1024 | 4.624 | 4.172 | $T = 256$ (**4.172 ms**) | **1.11x** |
| 2048 | 35.854 | 31.712 | $T = 512$ (**29.818 ms**) | **1.20x** |
| 4096 | 398.816 | 331.501 | $T = 256$ (**331.501 ms**) | **1.20x** |
| 8192 | 3115.598 | 2796.331 | $T = 256$ (**2796.331 ms**) | **1.11x** |
| 16384 | 27902.624 | 31934.480 | $T = 256$ (**31934.480 ms**) | **0.87x** (slower) |

**How to Pick a Suitable Tile Size ($T$):**
1. **Align with `BLOCK_SIZE` (16):** $T$ should be a multiple of 16 to avoid inactive boundary threads inside thread blocks.
2. **Avoid overly small tiles ($T = 64, 128$):** Small tiles severely hurt performance (e.g., at $M = 4096$, $T = 64$ took `1752.336 ms`—over **4.3x slower** than the baseline). Because each tile re-fetches an $A$ row-strip and a $B$ column-strip, total redundant H2D traffic scales inversely with $T$ (approximately $2M^3 / T$). Moreover, strided `cudaMemcpy2DAsync` transfers lose PCIe bandwidth efficiency when each row chunk is too narrow.
3. **Balance parallelism and memory contention ($T = 256$ or $512$):** $T = 256$ consistently achieved the best overall performance across $M = 1024, 4096, 8192$, delivering **1.11x–1.20x speedup** over the 1-stream baseline by keeping redundant transfers manageable while generating enough tiles to keep all 4 streams saturated.
4. **Large-matrix behavior ($M = 16384$):** At $M = 16384$, the 1-stream baseline (`27,902.624 ms`) outperformed all 4-stream tiled configurations (`31,934–32,514 ms`). At this scale, redundant H2D/D2H traffic across 4,096 tiles and concurrent memory-bandwidth contention between streams outweigh the benefits of overlapping communication with computation.