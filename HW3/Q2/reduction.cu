// DD2360 HW3 Q2: sum reduction of a 1D float array with shared memory and atomics.
//
// Build (Colab L4): nvcc -O3 -lineinfo -arch=sm_89 reduction.cu -o reduction
//       (Colab T4: -arch=sm_75, school H100: -arch=sm_90)
// Usage: ./reduction <inputLength> [naive|shared|warp|opt]
//
// Based on hw3_reduction_template.cu. Note: the template declares the input as
// unsigned int*, but the task asks for 32-bit floats, so float* is used.
//
// Variants (all write the final sum with atomicAdd into one float in global memory):
//   naive  : one thread per element, atomicAdd of every element directly to global memory
//   shared : one element per thread, tree reduction in shared memory, one atomicAdd per block
//   warp   : one element per thread, warp-shuffle reduction (__shfl_down_sync) + a tiny
//            shared array for the per-warp partial sums, one atomicAdd per block
//   opt    : same kernel as "warp", but the grid is capped at (#SMs x blocks/SM) and each
//            thread first sums many elements with a grid-stride loop (default)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <random>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

#ifndef NUM_RUNS
#define NUM_RUNS 100
#endif

#define WARP_SIZE 32

static_assert((BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0, "BLOCK_SIZE must be a power of two");
static_assert(BLOCK_SIZE >= WARP_SIZE && BLOCK_SIZE <= 1024, "BLOCK_SIZE must be in [32, 1024]");

const unsigned int RANDOM_SEED = 42;
const double REL_TOL = 1e-4;  // tolerance when comparing GPU sum with the CPU reference

// Abort with file/line info if a CUDA API call fails.
#define CHECK(call)                                                        \
  do {                                                                     \
    cudaError_t err_ = (call);                                             \
    if (err_ != cudaSuccess) {                                             \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
              cudaGetErrorString(err_));                                   \
      exit(EXIT_FAILURE);                                                  \
    }                                                                      \
  } while (0)

#define CHECK_LAUNCH() CHECK(cudaGetLastError())

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Variant "naive": every element is added to the global result with an atomic.
__global__ void reduce_naive_kernel(const float *input, float *output,
                                    unsigned int len) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < len) {
    atomicAdd(output, input[i]);
  }
}

// Variant "shared": classic tree reduction in shared memory (sequential
// addressing, no divergence inside active warps, no bank conflicts).
__global__ void reduce_shared_kernel(const float *input, float *output,
                                     unsigned int len) {
  __shared__ float s_data[BLOCK_SIZE];

  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * blockDim.x + tid;

  // 1) Each thread loads one element (0 if out of range).
  s_data[tid] = (i < len) ? input[i] : 0.0f;
  __syncthreads();

  // 2) Halve the number of active threads in every step.
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_data[tid] += s_data[tid + stride];
    }
    __syncthreads();
  }

  // 3) One atomic per block adds the block's partial sum to the result.
  if (tid == 0) {
    atomicAdd(output, s_data[0]);
  }
}

// Sum of 'val' over the 32 lanes of a warp, using register shuffles.
// After the loop, lane 0 holds the warp's total.
__inline__ __device__ float warpReduceSum(float val) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

// Variants "warp" and "opt" (template kernel):
// grid-stride accumulation in registers + warp shuffles + one atomic per block.
// With grid = ceil(len / blockDim) the loop runs once per thread ("warp");
// with a capped grid each thread sums several elements first ("opt").
__global__ void reduction_kernel(const float *input, float *output,
                              unsigned int len) {
//@@ Insert code below to compute reduction using shared memory and atomics
  __shared__ float s_warp[BLOCK_SIZE / WARP_SIZE];  // one partial sum per warp

  unsigned int tid = threadIdx.x;
  unsigned int lane = tid % WARP_SIZE;
  unsigned int warp = tid / WARP_SIZE;

  // 1) Grid-stride loop: each thread sums its elements in a register.
  //    size_t index so that i + stride cannot wrap around for large inputs.
  float sum = 0.0f;
  size_t stride = (size_t)blockDim.x * gridDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < len; i += stride) {
    sum += input[i];
  }

  // 2) Reduce inside each warp with shuffles (no shared memory, no __syncthreads).
  sum = warpReduceSum(sum);
  if (lane == 0) s_warp[warp] = sum;
  __syncthreads();

  // 3) The first warp reduces the per-warp partial sums.
  if (warp == 0) {
    sum = (lane < blockDim.x / WARP_SIZE) ? s_warp[lane] : 0.0f;
    sum = warpReduceSum(sum);
    // 4) One atomic per block.
    if (lane == 0) atomicAdd(output, sum);
  }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

enum Variant { V_NAIVE, V_SHARED, V_WARP, V_OPT };

static const char *variantName(Variant v) {
  switch (v) {
    case V_NAIVE:  return "naive";
    case V_SHARED: return "shared";
    case V_WARP:   return "warp";
    default:       return "opt";
  }
}

static void usage(const char *prog) {
  fprintf(stderr,
          "Usage: %s <inputLength> [naive|shared|warp|opt]\n"
          "  inputLength: number of elements, 1 .. %u\n",
          prog, UINT_MAX);
}

static void launchReduction(Variant v, int grid, const float *dIn, float *dOut,
                            unsigned int n) {
  switch (v) {
    case V_NAIVE:  reduce_naive_kernel<<<grid, BLOCK_SIZE>>>(dIn, dOut, n); break;
    case V_SHARED: reduce_shared_kernel<<<grid, BLOCK_SIZE>>>(dIn, dOut, n); break;
    case V_WARP:
    case V_OPT:    reduction_kernel<<<grid, BLOCK_SIZE>>>(dIn, dOut, n); break;
  }
  CHECK_LAUNCH();
}

// CPU reference: sequential sum in float (same data type as the GPU).
static float cpuReduce(const float *in, unsigned int n) {
  float sum = 0.0f;
  for (unsigned int i = 0; i < n; ++i) sum += in[i];
  return sum;
}

int main(int argc, char **argv) {

  unsigned int inputLength;
  float *hostInput;
  float hostOutput;
  float *deviceInput;
  float *deviceOutput;

  //@@ Insert code below to read in inputLength from args
  if (argc < 2 || argv[1][0] == '-') {
    usage(argv[0]);
    return EXIT_FAILURE;
  }
  char *endPtr = NULL;
  unsigned long parsed = strtoul(argv[1], &endPtr, 10);
  if (*endPtr != '\0' || parsed == 0 || parsed > UINT_MAX) {
    fprintf(stderr, "Invalid inputLength '%s'\n", argv[1]);
    usage(argv[0]);
    return EXIT_FAILURE;
  }
  inputLength = (unsigned int)parsed;

  Variant variant = V_OPT;
  if (argc >= 3) {
    if      (strcmp(argv[2], "naive") == 0)  variant = V_NAIVE;
    else if (strcmp(argv[2], "shared") == 0) variant = V_SHARED;
    else if (strcmp(argv[2], "warp") == 0)   variant = V_WARP;
    else if (strcmp(argv[2], "opt") == 0)    variant = V_OPT;
    else {
      fprintf(stderr, "Unknown kernel '%s'\n", argv[2]);
      usage(argv[0]);
      return EXIT_FAILURE;
    }
  }

  printf("The input length is %u\n", inputLength);

  //@@ Insert code below to allocate Host memory for input and output
  size_t inputBytes = (size_t)inputLength * sizeof(float);
  hostInput = (float *)malloc(inputBytes);
  if (!hostInput) {
    fprintf(stderr, "Host allocation failed\n");
    return EXIT_FAILURE;
  }

  //@@ Insert code below to initialize hostInput to random numbers in [0, 1)
  std::mt19937 gen(RANDOM_SEED);  // fixed seed -> reproducible input
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  for (unsigned int i = 0; i < inputLength; ++i) hostInput[i] = dist(gen);

  //@@ Insert code below to create reference result in CPU
  // Timed NUM_RUNS times; every call is timed on its own, so the compiler
  // cannot merge the repeated sums.
  float resultRef = 0.0f;
  double cpuTotalUs = 0.0;
  for (int r = 0; r < NUM_RUNS; ++r) {
    auto t0 = std::chrono::high_resolution_clock::now();
    float s = cpuReduce(hostInput, inputLength);
    auto t1 = std::chrono::high_resolution_clock::now();
    cpuTotalUs += std::chrono::duration<double, std::micro>(t1 - t0).count();
    if (r == 0) resultRef = s;
    else if (s != resultRef) { fprintf(stderr, "CPU result not deterministic\n"); }
  }
  double cpuUs = cpuTotalUs / NUM_RUNS;

  // High-precision reference (double) to see how accurate each float sum is.
  double refDouble = 0.0;
  for (unsigned int i = 0; i < inputLength; ++i) refDouble += hostInput[i];

  //@@ Insert code below to allocate GPU memory here
  CHECK(cudaMalloc(&deviceInput, inputBytes));
  CHECK(cudaMalloc(&deviceOutput, sizeof(float)));

  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));

  //@@ Insert code to Copy memory to the GPU here
  CHECK(cudaMemcpy(deviceInput, hostInput, inputBytes, cudaMemcpyHostToDevice));

  //@@ Initialize the grid and block dimensions here
  unsigned long long fullGrid =
      ((unsigned long long)inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE;
  int numSMs = 0, blocksPerSM = 0;
  int grid;
  if (variant == V_OPT) {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    numSMs = prop.multiProcessorCount;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, reduction_kernel,
                                                        BLOCK_SIZE, 0));
    unsigned long long cap = (unsigned long long)numSMs * blocksPerSM;
    grid = (int)std::max(1ULL, std::min(fullGrid, cap));
  } else {
    grid = (int)fullGrid;  // one thread per element
  }

  cudaFuncAttributes attr;
  switch (variant) {
    case V_NAIVE:  CHECK(cudaFuncGetAttributes(&attr, reduce_naive_kernel)); break;
    case V_SHARED: CHECK(cudaFuncGetAttributes(&attr, reduce_shared_kernel)); break;
    default:       CHECK(cudaFuncGetAttributes(&attr, reduction_kernel)); break;
  }

  printf("---- Configuration ----\n");
  printf("Kernel variant        : %s\n", variantName(variant));
  printf("Block size            : %d\n", BLOCK_SIZE);
  printf("Grid size             : %d\n", grid);
  if (variant == V_OPT) {
    printf("numSMs                : %d\n", numSMs);
    printf("blocksPerSM (occup.)  : %d\n", blocksPerSM);
    printf("Elements per thread   : %.2f\n",
           (double)inputLength / ((double)grid * BLOCK_SIZE));
  }
  printf("Static smem per block : %zu bytes\n", attr.sharedSizeBytes);
  printf("NUM_RUNS              : %d\n", NUM_RUNS);

  //@@ Launch the GPU Kernel here
  // Untimed warm-up run.
  CHECK(cudaMemset(deviceOutput, 0, sizeof(float)));
  launchReduction(variant, grid, deviceInput, deviceOutput, inputLength);
  CHECK(cudaDeviceSynchronize());

  // (a) Kernel-only time: the output is reset with cudaMemset (not timed),
  //     then only the reduction kernel is timed with CUDA events.
  double kernelTotalMs = 0.0;
  for (int r = 0; r < NUM_RUNS; ++r) {
    CHECK(cudaMemset(deviceOutput, 0, sizeof(float)));
    CHECK(cudaEventRecord(start));
    launchReduction(variant, grid, deviceInput, deviceOutput, inputLength);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    kernelTotalMs += ms;
  }
  double kernelUs = kernelTotalMs * 1000.0 / NUM_RUNS;

  // (b) End-to-end time: H2D copy of the input + memset + kernel + D2H copy of the sum.
  double totalTotalMs = 0.0;
  for (int r = 0; r < NUM_RUNS; ++r) {
    CHECK(cudaEventRecord(start));
    CHECK(cudaMemcpy(deviceInput, hostInput, inputBytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(deviceOutput, 0, sizeof(float)));
    launchReduction(variant, grid, deviceInput, deviceOutput, inputLength);
    CHECK(cudaMemcpy(&hostOutput, deviceOutput, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    totalTotalMs += ms;
  }
  double totalUs = totalTotalMs * 1000.0 / NUM_RUNS;

  //@@ Copy the GPU memory back to the CPU here
  CHECK(cudaMemcpy(&hostOutput, deviceOutput, sizeof(float), cudaMemcpyDeviceToHost));

  //@@ Insert code below to compare the output with the reference
  // PASS is decided against the double-precision sum of the same input: for
  // very large N the sequential float CPU sum itself drifts (each addition is
  // rounded to the ulp of a large running sum), so it is not a good "truth".
  double relErr = fabs((double)hostOutput - (double)resultRef) / fabs((double)resultRef);
  double gpuErrD = fabs((double)hostOutput - refDouble) / refDouble;
  double cpuErrD = fabs((double)resultRef - refDouble) / refDouble;
  bool ok = gpuErrD <= REL_TOL;

  printf("---- Timing (average over %d runs) ----\n", NUM_RUNS);
  printf("CPU reduction         : %.3f us\n", cpuUs);
  printf("GPU kernel only       : %.3f us\n", kernelUs);
  printf("GPU incl. transfers   : %.3f us\n", totalUs);
  printf("---- Result ----\n");
  printf("CPU sum (float)       : %.6f\n", resultRef);
  printf("GPU sum (float)       : %.6f\n", hostOutput);
  printf("Exact sum (double)    : %.6f\n", refDouble);
  printf("Rel. error GPU vs CPU : %.3e\n", relErr);
  printf("Rel. error vs double  : CPU %.3e, GPU %.3e\n", cpuErrD, gpuErrD);
  printf("%s\n", ok ? "PASS" : "FAIL");

  // Machine-readable line for the notebook:
  // CSV,variant,N,grid,cpu_us,gpu_kernel_us,gpu_total_us,cpu_sum,gpu_sum,exact_sum
  printf("CSV,%s,%u,%d,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f\n", variantName(variant),
         inputLength, grid, cpuUs, kernelUs, totalUs, resultRef, hostOutput, refDouble);

  //@@ Free the GPU memory here
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaFree(deviceInput));
  CHECK(cudaFree(deviceOutput));

  //@@ Free the CPU memory here
  free(hostInput);

  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
