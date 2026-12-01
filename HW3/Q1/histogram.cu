// DD2360 HW3 Q1: histogram with shared memory and atomics.
//
// Build (JupyterLab): nvcc -O2 -lineinfo -arch=sm_90 histogram.cu -o histogram
// Usage: ./histogram <inputLength> [uniform|normal] [naive|shared|opt] [--dump <file.csv>]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <sys/time.h>
#include <math.h>
#include <algorithm>
#include <random>

#define NUM_BINS 4096
#define SATURATION 127

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

#ifndef NUM_RUNS
#define NUM_RUNS 100
#endif

// Parameters of the "normal" input distribution (easy to change here).
const double NORMAL_MEAN = NUM_BINS / 2.0;
const double NORMAL_STDDEV = NUM_BINS / 16.0;
const unsigned int RANDOM_SEED = 42;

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

// Check for launch errors right after a kernel launch.
#define CHECK_LAUNCH() CHECK(cudaGetLastError())

// ---------------------------------------------------------------------------
// Kernels. All histogram variants write UNSATURATED counts to global bins.
// num_bins must be <= NUM_BINS (the shared array size is fixed at compile time).
// ---------------------------------------------------------------------------

// Variant "naive": one thread per element, atomics directly on global memory.
__global__ void histogram_naive_kernel(unsigned int *input, unsigned int *bins,
                                       unsigned int num_elements,
                                       unsigned int num_bins) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_elements) {
    atomicAdd(&bins[input[i]], 1);
  }
}

// Variant "shared": privatized histogram in shared memory, one element per
// thread, then the block merges all bins into global memory.
__global__ void histogram_shared_kernel(unsigned int *input, unsigned int *bins,
                                        unsigned int num_elements,
                                        unsigned int num_bins) {
  __shared__ unsigned int s_bins[NUM_BINS];

  // 1) Zero the private histogram cooperatively.
  for (unsigned int b = threadIdx.x; b < num_bins; b += blockDim.x) {
    s_bins[b] = 0;
  }
  __syncthreads();

  // 2) Each thread adds its element to the block's private histogram.
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_elements) {
    atomicAdd(&s_bins[input[i]], 1);
  }
  __syncthreads();

  // 3) Merge every bin into the global histogram.
  for (unsigned int b = threadIdx.x; b < num_bins; b += blockDim.x) {
    atomicAdd(&bins[b], s_bins[b]);
  }
}

// Variant "opt" (template kernel): privatized histogram + grid-stride loop
// over the input with a capped grid, and the merge skips empty bins.
__global__ void histogram_kernel(unsigned int *input, unsigned int *bins,
                                 unsigned int num_elements,
                                 unsigned int num_bins) {

//@@ Insert code below to compute histogram of input using shared memory and atomics
  __shared__ unsigned int s_bins[NUM_BINS];

  // 1) Zero the private histogram cooperatively.
  for (unsigned int b = threadIdx.x; b < num_bins; b += blockDim.x) {
    s_bins[b] = 0;
  }
  __syncthreads();

  // 2) Grid-stride loop: each thread processes several elements.
  //    size_t index so that i + stride cannot wrap around for large inputs.
  size_t stride = (size_t)blockDim.x * gridDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       i < num_elements; i += stride) {
    atomicAdd(&s_bins[input[i]], 1);
  }
  __syncthreads();

  // 3) Merge into the global histogram, skipping bins this block never hit.
  for (unsigned int b = threadIdx.x; b < num_bins; b += blockDim.x) {
    unsigned int c = s_bins[b];
    if (c) atomicAdd(&bins[b], c);
  }
}

__global__ void convert_kernel(unsigned int *bins, unsigned int num_bins) {

//@@ Insert code below to clean up bins that saturate at 127
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_bins) {
    bins[i] = min(bins[i], (unsigned int)SATURATION);
  }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

enum KernelVariant { KERNEL_NAIVE, KERNEL_SHARED, KERNEL_OPT };

static const char *variantName(KernelVariant v) {
  switch (v) {
    case KERNEL_NAIVE:  return "naive";
    case KERNEL_SHARED: return "shared";
    default:            return "opt";
  }
}

static void usage(const char *prog) {
  fprintf(stderr,
          "Usage: %s <inputLength> [uniform|normal] [naive|shared|opt] "
          "[--dump <file.csv>]\n"
          "  inputLength: number of elements, 1 .. %u\n",
          prog, UINT_MAX);
}

// Launch the selected histogram kernel.
static void launchHistogram(KernelVariant v, int grid, unsigned int *dIn,
                            unsigned int *dBins, unsigned int n) {
  switch (v) {
    case KERNEL_NAIVE:
      histogram_naive_kernel<<<grid, BLOCK_SIZE>>>(dIn, dBins, n, NUM_BINS);
      break;
    case KERNEL_SHARED:
      histogram_shared_kernel<<<grid, BLOCK_SIZE>>>(dIn, dBins, n, NUM_BINS);
      break;
    case KERNEL_OPT:
      histogram_kernel<<<grid, BLOCK_SIZE>>>(dIn, dBins, n, NUM_BINS);
      break;
  }
  CHECK_LAUNCH();
}

int main(int argc, char **argv) {

  unsigned int inputLength;
  unsigned int *hostInput;
  unsigned int *hostBins;
  unsigned int *resultRef;
  unsigned int *deviceInput;
  unsigned int *deviceBins;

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

  // Optional arguments: positional distribution and kernel, plus --dump <file>.
  const char *distribution = "uniform";
  KernelVariant variant = KERNEL_OPT;
  const char *dumpFile = NULL;
  int positional = 0;
  for (int a = 2; a < argc; ++a) {
    if (strcmp(argv[a], "--dump") == 0) {
      if (a + 1 >= argc) {
        fprintf(stderr, "--dump needs a file name\n");
        usage(argv[0]);
        return EXIT_FAILURE;
      }
      dumpFile = argv[++a];
    } else if (positional == 0) {
      if (strcmp(argv[a], "uniform") != 0 && strcmp(argv[a], "normal") != 0) {
        fprintf(stderr, "Unknown distribution '%s'\n", argv[a]);
        usage(argv[0]);
        return EXIT_FAILURE;
      }
      distribution = argv[a];
      positional++;
    } else if (positional == 1) {
      if (strcmp(argv[a], "naive") == 0)       variant = KERNEL_NAIVE;
      else if (strcmp(argv[a], "shared") == 0) variant = KERNEL_SHARED;
      else if (strcmp(argv[a], "opt") == 0)    variant = KERNEL_OPT;
      else {
        fprintf(stderr, "Unknown kernel '%s'\n", argv[a]);
        usage(argv[0]);
        return EXIT_FAILURE;
      }
      positional++;
    } else {
      fprintf(stderr, "Unexpected argument '%s'\n", argv[a]);
      usage(argv[0]);
      return EXIT_FAILURE;
    }
  }
  bool useNormal = (strcmp(distribution, "normal") == 0);

  printf("The input length is %u\n", inputLength);

  //@@ Insert code below to allocate Host memory for input and output
  size_t inputBytes = (size_t)inputLength * sizeof(unsigned int);
  size_t binBytes = NUM_BINS * sizeof(unsigned int);
  hostInput = (unsigned int *)malloc(inputBytes);
  hostBins = (unsigned int *)malloc(binBytes);
  resultRef = (unsigned int *)malloc(binBytes);
  unsigned int *rawCounts = (unsigned int *)malloc(binBytes);  // before saturation
  if (!hostInput || !hostBins || !resultRef || !rawCounts) {
    fprintf(stderr, "Host allocation failed\n");
    return EXIT_FAILURE;
  }

  //@@ Insert code below to initialize hostInput to random numbers whose values range from 0 to (NUM_BINS - 1)
  std::mt19937 gen(RANDOM_SEED);  // fixed seed -> reproducible input
  if (useNormal) {
    std::normal_distribution<double> dist(NORMAL_MEAN, NORMAL_STDDEV);
    for (unsigned int i = 0; i < inputLength; ++i) {
      double v = round(dist(gen));
      v = std::max(0.0, std::min(v, (double)(NUM_BINS - 1)));
      hostInput[i] = (unsigned int)v;
    }
  } else {
    std::uniform_int_distribution<unsigned int> dist(0, NUM_BINS - 1);
    for (unsigned int i = 0; i < inputLength; ++i) {
      hostInput[i] = dist(gen);
    }
  }

  //@@ Insert code below to create reference result in CPU
  memset(rawCounts, 0, binBytes);
  for (unsigned int i = 0; i < inputLength; ++i) {
    rawCounts[hostInput[i]]++;
  }
  unsigned int nonEmptyBins = 0, saturatedBins = 0, maxCount = 0;
  for (int b = 0; b < NUM_BINS; ++b) {
    if (rawCounts[b] > 0) nonEmptyBins++;
    if (rawCounts[b] > SATURATION) saturatedBins++;
    maxCount = std::max(maxCount, rawCounts[b]);
    resultRef[b] = std::min(rawCounts[b], (unsigned int)SATURATION);
  }

  //@@ Insert code below to allocate GPU memory here
  CHECK(cudaMalloc(&deviceInput, inputBytes));
  CHECK(cudaMalloc(&deviceBins, binBytes));

  cudaEvent_t start, mid, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&mid));
  CHECK(cudaEventCreate(&stop));

  //@@ Insert code to Copy memory to the GPU here
  float h2dMs = 0.0f;
  CHECK(cudaEventRecord(start));
  CHECK(cudaMemcpy(deviceInput, hostInput, inputBytes, cudaMemcpyHostToDevice));
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  CHECK(cudaEventElapsedTime(&h2dMs, start, stop));

  //@@ Insert code to initialize GPU results
  // Bins are zeroed with cudaMemset before every iteration (see timing loop).

  //@@ Initialize the grid and block dimensions here
  // 64-bit arithmetic so ceil(N / block) cannot overflow for N close to 2^32.
  unsigned long long fullGrid =
      ((unsigned long long)inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE;
  int numSMs = 0, blocksPerSM = 0;
  int histGrid;
  if (variant == KERNEL_OPT) {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    numSMs = prop.multiProcessorCount;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocksPerSM, histogram_kernel, BLOCK_SIZE, 0));
    unsigned long long cap = (unsigned long long)numSMs * blocksPerSM;
    histGrid = (int)std::max(1ULL, std::min(fullGrid, cap));
  } else {
    histGrid = (int)fullGrid;  // one thread per element
  }

  //@@ Initialize the second grid and block dimensions here
  int convGrid = (NUM_BINS + BLOCK_SIZE - 1) / BLOCK_SIZE;

  // Static shared memory of the selected histogram kernel.
  cudaFuncAttributes attr;
  switch (variant) {
    case KERNEL_NAIVE:  CHECK(cudaFuncGetAttributes(&attr, histogram_naive_kernel)); break;
    case KERNEL_SHARED: CHECK(cudaFuncGetAttributes(&attr, histogram_shared_kernel)); break;
    case KERNEL_OPT:    CHECK(cudaFuncGetAttributes(&attr, histogram_kernel)); break;
  }

  printf("---- Configuration ----\n");
  printf("Input length          : %u\n", inputLength);
  printf("Distribution          : %s", distribution);
  if (useNormal) printf(" (mean %.1f, stddev %.1f)", NORMAL_MEAN, NORMAL_STDDEV);
  printf("\n");
  printf("Kernel variant        : %s\n", variantName(variant));
  printf("Block size            : %d\n", BLOCK_SIZE);
  printf("Histogram grid size   : %d\n", histGrid);
  printf("Convert grid size     : %d\n", convGrid);
  if (variant == KERNEL_OPT) {
    printf("numSMs                : %d\n", numSMs);
    printf("blocksPerSM (occup.)  : %d\n", blocksPerSM);
  }
  printf("Static smem per block : %zu bytes\n", attr.sharedSizeBytes);
  printf("NUM_RUNS              : %d\n", NUM_RUNS);

  printf("---- Input statistics (CPU, before saturation) ----\n");
  printf("Non-empty bins        : %u / %d\n", nonEmptyBins, NUM_BINS);
  printf("Saturated bins (>%d) : %u\n", SATURATION, saturatedBins);
  printf("Max bin count         : %u\n", maxCount);

  //@@ Launch the GPU Kernel here
  //@@ Launch the second GPU Kernel here
  // Untimed warm-up iteration.
  CHECK(cudaMemset(deviceBins, 0, binBytes));
  launchHistogram(variant, histGrid, deviceInput, deviceBins, inputLength);
  convert_kernel<<<convGrid, BLOCK_SIZE>>>(deviceBins, NUM_BINS);
  CHECK_LAUNCH();
  CHECK(cudaDeviceSynchronize());

  // Timed iterations: memset (not timed), histogram kernel, convert kernel.
  double histTotalMs = 0.0, convTotalMs = 0.0;
  for (int r = 0; r < NUM_RUNS; ++r) {
    CHECK(cudaMemset(deviceBins, 0, binBytes));
    CHECK(cudaEventRecord(start));
    launchHistogram(variant, histGrid, deviceInput, deviceBins, inputLength);
    CHECK(cudaEventRecord(mid));
    convert_kernel<<<convGrid, BLOCK_SIZE>>>(deviceBins, NUM_BINS);
    CHECK_LAUNCH();
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float histMs = 0.0f, convMs = 0.0f;
    CHECK(cudaEventElapsedTime(&histMs, start, mid));
    CHECK(cudaEventElapsedTime(&convMs, mid, stop));
    histTotalMs += histMs;
    convTotalMs += convMs;
  }
  double histUs = histTotalMs * 1000.0 / NUM_RUNS;
  double convUs = convTotalMs * 1000.0 / NUM_RUNS;

  printf("---- Timing (average over %d runs) ----\n", NUM_RUNS);
  printf("H2D copy (once)       : %.3f us\n", h2dMs * 1000.0);
  printf("Histogram kernel      : %.3f us\n", histUs);
  printf("Convert kernel        : %.3f us\n", convUs);
  printf("Total (hist + convert): %.3f us\n", histUs + convUs);

  //@@ Copy the GPU memory back to the CPU here
  // deviceBins holds the result of the last timed iteration (a full run).
  CHECK(cudaMemcpy(hostBins, deviceBins, binBytes, cudaMemcpyDeviceToHost));

  //@@ Insert code below to compare the output with the reference
  unsigned int mismatches = 0;
  int firstBad = -1;
  for (int b = 0; b < NUM_BINS; ++b) {
    if (hostBins[b] != resultRef[b]) {
      if (firstBad < 0) firstBad = b;
      mismatches++;
    }
  }
  printf("---- Result ----\n");
  if (mismatches == 0) {
    printf("PASS\n");
  } else {
    printf("FAIL: first mismatch at bin %d (expected %u, got %u), %u mismatching bins\n",
           firstBad, resultRef[firstBad], hostBins[firstBad], mismatches);
  }

  // Optional CSV dump of the saturated GPU histogram.
  if (dumpFile) {
    FILE *f = fopen(dumpFile, "w");
    if (!f) {
      fprintf(stderr, "Cannot open dump file '%s'\n", dumpFile);
    } else {
      fprintf(f, "bin,count\n");
      for (int b = 0; b < NUM_BINS; ++b) fprintf(f, "%d,%u\n", b, hostBins[b]);
      fclose(f);
      printf("Histogram written to %s\n", dumpFile);
    }
  }

  //@@ Free the GPU memory here
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(mid));
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaFree(deviceInput));
  CHECK(cudaFree(deviceBins));

  //@@ Free the CPU memory here
  free(hostInput);
  free(hostBins);
  free(resultRef);
  free(rawCounts);

  return mismatches == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
