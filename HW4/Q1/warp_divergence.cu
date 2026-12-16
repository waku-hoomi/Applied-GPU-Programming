// HW4 Q1: count the warps and the divergent warps of PictureKernel.
//
// The kernel below has the same index computation and the same if-condition as
// the PictureKernel in the assignment. In addition, every warp uses __ballot_sync
// to see which of its 32 threads take the if-path. A warp is divergent when some,
// but not all, of its threads take the if-path (0 < popc(mask) < 32).
//
// The same counts are also computed on the CPU (by building the warps from the
// linear thread index, as the hardware does) to check the GPU result.
//
// Build: nvcc -O2 -arch=sm_75 warp_divergence.cu -o warp_divergence
// Run:   ./warp_divergence            (the three cases of Q1.1 - Q1.3)
//        ./warp_divergence X Y        (any other picture size)

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define BLOCK_X 64
#define BLOCK_Y 16
#define WARP 32

#define gpuCheck(stmt)                                                     \
  do {                                                                     \
    cudaError_t err = stmt;                                                \
    if (err != cudaSuccess) {                                              \
      printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, \
             __LINE__);                                                    \
      exit(1);                                                             \
    }                                                                      \
  } while (0)

struct Counters {
  unsigned long long warps;      // all warps
  unsigned long long divergent;  // 0 < active threads < 32
  unsigned long long fullIn;     // all 32 threads take the if-path
  unsigned long long fullOut;    // no thread takes the if-path
};

// PictureKernel from the assignment, plus warp-level counting.
__global__ void PictureKernel(const float* d_Pin, float* d_Pout, int n, int m,
                              Counters* cnt) {
  int Row = blockIdx.y * blockDim.y + threadIdx.y;
  int Col = blockIdx.x * blockDim.x + threadIdx.x;

  bool inside = (Row < m) && (Col < n);

  // Which threads of this warp take the if-path?
  unsigned mask = __ballot_sync(0xffffffffu, inside);
  int lane = (threadIdx.y * blockDim.x + threadIdx.x) % WARP;
  if (lane == 0) {
    int active = __popc(mask);
    atomicAdd(&cnt->warps, 1ULL);
    if (active == WARP)      atomicAdd(&cnt->fullIn, 1ULL);
    else if (active == 0)    atomicAdd(&cnt->fullOut, 1ULL);
    else                     atomicAdd(&cnt->divergent, 1ULL);
  }

  if (inside) {
    d_Pout[Row * n + Col] = 2 * d_Pin[Row * n + Col];
  }
}

// CPU reference: build each warp from 32 consecutive linear thread indices
// (t = threadIdx.y * blockDim.x + threadIdx.x) and check the condition.
Counters countOnCpu(int X, int Y, dim3 grid, dim3 block) {
  Counters c = {0, 0, 0, 0};
  int threadsPerBlock = block.x * block.y;
  for (unsigned by = 0; by < grid.y; ++by)
    for (unsigned bx = 0; bx < grid.x; ++bx)
      for (int w = 0; w < threadsPerBlock / WARP; ++w) {
        int active = 0;
        for (int l = 0; l < WARP; ++l) {
          int t = w * WARP + l;
          int tx = t % block.x, ty = t / block.x;
          int row = by * block.y + ty, col = bx * block.x + tx;
          if (row < Y && col < X) ++active;
        }
        c.warps++;
        if (active == WARP)   c.fullIn++;
        else if (active == 0) c.fullOut++;
        else                  c.divergent++;
      }
  return c;
}

void runCase(int X, int Y) {
  dim3 block(BLOCK_X, BLOCK_Y);
  dim3 grid((X + BLOCK_X - 1) / BLOCK_X, (Y + BLOCK_Y - 1) / BLOCK_Y);

  size_t bytes = (size_t)X * Y * sizeof(float);
  std::vector<float> h_in((size_t)X * Y), h_out((size_t)X * Y);
  for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = (float)(i % 1000);

  float *d_in, *d_out;
  Counters* d_cnt;
  gpuCheck(cudaMalloc(&d_in, bytes));
  gpuCheck(cudaMalloc(&d_out, bytes));
  gpuCheck(cudaMalloc(&d_cnt, sizeof(Counters)));
  gpuCheck(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
  gpuCheck(cudaMemset(d_cnt, 0, sizeof(Counters)));

  PictureKernel<<<grid, block>>>(d_in, d_out, X, Y, d_cnt);
  gpuCheck(cudaGetLastError());
  gpuCheck(cudaDeviceSynchronize());

  Counters g;
  gpuCheck(cudaMemcpy(&g, d_cnt, sizeof(Counters), cudaMemcpyDeviceToHost));
  gpuCheck(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));

  // Check the picture itself.
  size_t wrong = 0;
  for (size_t i = 0; i < h_out.size(); ++i)
    if (h_out[i] != 2 * h_in[i]) ++wrong;

  Counters c = countOnCpu(X, Y, grid, block);
  bool same = g.warps == c.warps && g.divergent == c.divergent &&
              g.fullIn == c.fullIn && g.fullOut == c.fullOut;

  printf("X=%d Y=%d  block=(%d,%d)  grid=(%u,%u) = %u blocks\n", X, Y, BLOCK_X,
         BLOCK_Y, grid.x, grid.y, grid.x * grid.y);
  printf("  GPU: warps=%llu  divergent=%llu  all-in=%llu  all-out=%llu\n",
         g.warps, g.divergent, g.fullIn, g.fullOut);
  printf("  CPU: warps=%llu  divergent=%llu  all-in=%llu  all-out=%llu  -> %s\n",
         c.warps, c.divergent, c.fullIn, c.fullOut, same ? "MATCH" : "MISMATCH");
  printf("  output picture: %s\n\n", wrong == 0 ? "correct" : "WRONG");

  cudaFree(d_in);
  cudaFree(d_out);
  cudaFree(d_cnt);
}

int main(int argc, char** argv) {
  if (argc == 3) {
    runCase(atoi(argv[1]), atoi(argv[2]));
  } else {
    runCase(800, 600);  // Q1.1
    runCase(600, 800);  // Q1.2
    runCase(600, 899);  // Q1.3
  }
  return 0;
}
