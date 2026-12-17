#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>
#include <cuda_runtime.h>

#ifdef USE_FLOAT
typedef float DataType;
#define EPSILON 1e-3f
#else
typedef double DataType;
#define EPSILON 1e-6
#endif

#define BLOCK_SIZE 16

#define CUDA_CHECK(call) do {                                   \
    cudaError_t err = (call);                                   \
    if (err != cudaSuccess) {                                   \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",            \
                __FILE__, __LINE__, cudaGetErrorString(err));   \
        exit(EXIT_FAILURE);                                     \
    }                                                           \
} while (0)

double getTimeSec() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

// A_strip: [tile_r x M], B_strip: [M x tile_c] (compact), C_tile: [tile_r x tile_c] (compact)
__global__ void matrixMulTileKernel(const DataType *A_strip, const DataType *B_strip,
                                    DataType *C_tile, int M, int tile_r, int tile_c) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < tile_r && col < tile_c) {
        DataType sum = 0;
        for (int k = 0; k < M; ++k) {
            sum += A_strip[row * M + k] * B_strip[k * tile_c + col];
        }
        C_tile[row * tile_c + col] = sum;
    }
}

void initMatrix(DataType *mat, int M, unsigned int seed) {
    srand(seed);
    for (size_t i = 0; i < (size_t)M * M; ++i) {
        mat[i] = (DataType)(rand() % 100) / (DataType)100.0;
    }
}

int verifySampled(const DataType *A, const DataType *B, const DataType *C, int M, int samples) {
    srand(123);
    int errs = 0;
    for (int s = 0; s < samples; ++s) {
        int r = rand() % M;
        int c = rand() % M;
        double ref = 0.0;
        for (int k = 0; k < M; ++k) {
            ref += (double)A[(size_t)r * M + k] * (double)B[(size_t)k * M + c];
        }
        if (fabs((double)C[(size_t)r * M + c] - ref) > EPSILON * (M > 1024 ? 10.0 : 1.0)) {
            errs++;
        }
    }
    return errs == 0;
}

int main(int argc, char **argv) {
    // CLI: ./matMul_streams_tile M T num_streams [skip_verify] [csv_mode]
    int M           = (argc > 1) ? atoi(argv[1]) : 1024;
    int T           = (argc > 2) ? atoi(argv[2]) : 256;
    int num_streams = (argc > 3) ? atoi(argv[3]) : 4;
    int skip_verify = (argc > 4) ? atoi(argv[4]) : 0;
    int csv_mode    = (argc > 5) ? atoi(argv[5]) : 0;

    if (T <= 0 || T > M) T = M;
    size_t mat_bytes = (size_t)M * M * sizeof(DataType);

    DataType *h_A, *h_B, *h_C;
    CUDA_CHECK(cudaMallocHost((void **)&h_A, mat_bytes));
    CUDA_CHECK(cudaMallocHost((void **)&h_B, mat_bytes));
    CUDA_CHECK(cudaMallocHost((void **)&h_C, mat_bytes));
    initMatrix(h_A, M, 42);
    initMatrix(h_B, M, 43);

    cudaStream_t *streams = (cudaStream_t *)malloc(num_streams * sizeof(cudaStream_t));
    DataType **d_A_buf = (DataType **)malloc(num_streams * sizeof(DataType *));
    DataType **d_B_buf = (DataType **)malloc(num_streams * sizeof(DataType *));
    DataType **d_C_buf = (DataType **)malloc(num_streams * sizeof(DataType *));

    for (int i = 0; i < num_streams; ++i) {
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
        CUDA_CHECK(cudaMalloc((void **)&d_A_buf[i], (size_t)T * M * sizeof(DataType)));
        CUDA_CHECK(cudaMalloc((void **)&d_B_buf[i], (size_t)M * T * sizeof(DataType)));
        CUDA_CHECK(cudaMalloc((void **)&d_C_buf[i], (size_t)T * T * sizeof(DataType)));
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    double t_start = getTimeSec();

    int num_tiles = (M + T - 1) / T;
    int tile_idx  = 0;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);

    for (int tr = 0; tr < num_tiles; ++tr) {
        int r0     = tr * T;
        int tile_r = (r0 + T <= M) ? T : (M - r0);
        for (int tc = 0; tc < num_tiles; ++tc) {
            int c0     = tc * T;
            int tile_c = (c0 + T <= M) ? T : (M - c0);

            int sid = tile_idx % num_streams;
            cudaStream_t s = streams[sid];
            tile_idx++;

            // H2D A row-strip [tile_r x M] (contiguous)
            CUDA_CHECK(cudaMemcpyAsync(d_A_buf[sid], h_A + (size_t)r0 * M,
                                       (size_t)tile_r * M * sizeof(DataType),
                                       cudaMemcpyHostToDevice, s));

            // H2D B col-strip [M x tile_c] (strided -> compact)
            CUDA_CHECK(cudaMemcpy2DAsync(d_B_buf[sid], (size_t)tile_c * sizeof(DataType),
                                         h_B + c0,     (size_t)M * sizeof(DataType),
                                         (size_t)tile_c * sizeof(DataType), M,
                                         cudaMemcpyHostToDevice, s));

            // Compute C_tile [tile_r x tile_c]
            dim3 grid((tile_c + BLOCK_SIZE - 1) / BLOCK_SIZE,
                      (tile_r + BLOCK_SIZE - 1) / BLOCK_SIZE);
            matrixMulTileKernel<<<grid, block, 0, s>>>(d_A_buf[sid], d_B_buf[sid],
                                                       d_C_buf[sid], M, tile_r, tile_c);

            // D2H C_tile [tile_r x tile_c] (compact -> strided)
            CUDA_CHECK(cudaMemcpy2DAsync(h_C + (size_t)r0 * M + c0, (size_t)M * sizeof(DataType),
                                         d_C_buf[sid],              (size_t)tile_c * sizeof(DataType),
                                         (size_t)tile_c * sizeof(DataType), tile_r,
                                         cudaMemcpyDeviceToHost, s));
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    double t_end = getTimeSec();
    double elapsed_ms = (t_end - t_start) * 1000.0;

    int ok = 1;
    if (!skip_verify) {
        int samples = (M <= 1024) ? 500 : 100;
        ok = verifySampled(h_A, h_B, h_C, M, samples);
    }

    if (csv_mode) {
        printf("%d,%d,%d,%.3f,%d\n", M, T, num_streams, elapsed_ms, ok);
    } else {
        printf("M=%d | Tile=%dx%d | streams=%d | end-to-end=%.3f ms | verify=%s\n",
               M, T, T, num_streams, elapsed_ms,
               skip_verify ? "SKIP" : (ok ? "PASS" : "FAIL"));
    }

    for (int i = 0; i < num_streams; ++i) {
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
        CUDA_CHECK(cudaFree(d_A_buf[i]));
        CUDA_CHECK(cudaFree(d_B_buf[i]));
        CUDA_CHECK(cudaFree(d_C_buf[i]));
    }
    free(streams); free(d_A_buf); free(d_B_buf); free(d_C_buf);
    CUDA_CHECK(cudaFreeHost(h_A));
    CUDA_CHECK(cudaFreeHost(h_B));
    CUDA_CHECK(cudaFreeHost(h_C));
    return ok ? 0 : 1;
}
