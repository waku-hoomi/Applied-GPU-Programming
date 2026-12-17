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

// A_seg: [seg_rows x M], B: [M x M], C_seg: [seg_rows x M]
__global__ void matrixMulRowKernel(const DataType *A, const DataType *B, DataType *C,
                                   int M, int seg_rows) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < seg_rows && col < M) {
        DataType sum = 0;
        for (int k = 0; k < M; ++k) {
            sum += A[row * M + k] * B[k * M + col];
        }
        C[row * M + col] = sum;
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
        double diff = fabs((double)C[(size_t)r * M + c] - ref);
        if (diff > EPSILON * (M > 1024 ? 10.0 : 1.0)) {
            if (errs < 5) {
                fprintf(stderr, "Mismatch at (%d,%d): GPU=%f, CPU=%f, diff=%e\n",
                        r, c, (double)C[(size_t)r * M + c], ref, diff);
            }
            errs++;
        }
    }
    return errs == 0;
}

int main(int argc, char **argv) {
    // CLI: ./matMul_streams_row M S_seg num_streams [skip_verify] [csv_mode]
    int M           = (argc > 1) ? atoi(argv[1]) : 1024;
    int S_seg       = (argc > 2) ? atoi(argv[2]) : 256;
    int num_streams = (argc > 3) ? atoi(argv[3]) : 4;
    int skip_verify = (argc > 4) ? atoi(argv[4]) : 0;
    int csv_mode    = (argc > 5) ? atoi(argv[5]) : 0;

    if (S_seg <= 0 || S_seg > M) S_seg = M;
    size_t mat_bytes = (size_t)M * M * sizeof(DataType);

    DataType *h_A, *h_B, *h_C;
    CUDA_CHECK(cudaMallocHost((void **)&h_A, mat_bytes));
    CUDA_CHECK(cudaMallocHost((void **)&h_B, mat_bytes));
    CUDA_CHECK(cudaMallocHost((void **)&h_C, mat_bytes));
    initMatrix(h_A, M, 42);
    initMatrix(h_B, M, 43);

    DataType *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc((void **)&d_A, mat_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_B, mat_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_C, mat_bytes));

    cudaStream_t *streams = (cudaStream_t *)malloc(num_streams * sizeof(cudaStream_t));
    for (int i = 0; i < num_streams; ++i) {
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    double t_start = getTimeSec();

    // Copy full B once on stream 0, make other streams wait via event
    cudaEvent_t b_ready;
    CUDA_CHECK(cudaEventCreateWithFlags(&b_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaMemcpyAsync(d_B, h_B, mat_bytes, cudaMemcpyHostToDevice, streams[0]));
    CUDA_CHECK(cudaEventRecord(b_ready, streams[0]));
    for (int i = 1; i < num_streams; ++i) {
        CUDA_CHECK(cudaStreamWaitEvent(streams[i], b_ready, 0));
    }

    int num_segs = (M + S_seg - 1) / S_seg;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);

    for (int seg = 0; seg < num_segs; ++seg) {
        int row_start = seg * S_seg;
        int cur_rows  = (row_start + S_seg <= M) ? S_seg : (M - row_start);
        size_t offset = (size_t)row_start * M;
        size_t bytes  = (size_t)cur_rows * M * sizeof(DataType);
        cudaStream_t s = streams[seg % num_streams];

        CUDA_CHECK(cudaMemcpyAsync(d_A + offset, h_A + offset, bytes,
                                   cudaMemcpyHostToDevice, s));

        dim3 grid((M + BLOCK_SIZE - 1) / BLOCK_SIZE,
                  (cur_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        matrixMulRowKernel<<<grid, block, 0, s>>>(d_A + offset, d_B, d_C + offset,
                                                  M, cur_rows);

        CUDA_CHECK(cudaMemcpyAsync(h_C + offset, d_C + offset, bytes,
                                   cudaMemcpyDeviceToHost, s));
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
        printf("%d,%d,%d,%.3f,%d\n", M, S_seg, num_streams, elapsed_ms, ok);
    } else {
        printf("M=%d | S_seg=%d | streams=%d | end-to-end=%.3f ms | verify=%s\n",
               M, S_seg, num_streams, elapsed_ms,
               skip_verify ? "SKIP" : (ok ? "PASS" : "FAIL"));
    }

    CUDA_CHECK(cudaEventDestroy(b_ready));
    for (int i = 0; i < num_streams; ++i) CUDA_CHECK(cudaStreamDestroy(streams[i]));
    free(streams);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFreeHost(h_A));
    CUDA_CHECK(cudaFreeHost(h_B));
    CUDA_CHECK(cudaFreeHost(h_C));
    return ok ? 0 : 1;
}
