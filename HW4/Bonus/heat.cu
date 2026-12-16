// HW4 Bonus: 1D heat equation with cuSPARSE (SpMV), cuBLAS (axpy, nrm2) and Unified Memory.
// Based on hw4-heat-template.cu. Usage: ./heat <dimX> <nsteps> [prefetch=1]
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <cusparse.h>
#include <cublas_v2.h>
#include <thrust/device_ptr.h>
#include <thrust/sequence.h>

#define gpuCheck(stmt)                                               \
  do {                                                               \
      cudaError_t err = stmt;                                        \
      if (err != cudaSuccess) {                                      \
          printf("ERROR. Failed to run stmt %s (%s)\n", #stmt,       \
                 cudaGetErrorString(err));                           \
          exit(EXIT_FAILURE);                                        \
      }                                                              \
  } while (0)

// Macro to check the cuBLAS status
#define cublasCheck(stmt)                                            \
  do {                                                               \
      cublasStatus_t err = stmt;                                     \
      if (err != CUBLAS_STATUS_SUCCESS) {                            \
          printf("ERROR. Failed to run cuBLAS stmt %s\n", #stmt);    \
          exit(EXIT_FAILURE);                                        \
      }                                                              \
  } while (0)

// Macro to check the cuSPARSE status
#define cusparseCheck(stmt)                                          \
  do {                                                               \
      cusparseStatus_t err = stmt;                                   \
      if (err != CUSPARSE_STATUS_SUCCESS) {                          \
          printf("ERROR. Failed to run cuSPARSE stmt %s (%s)\n",     \
                 #stmt, cusparseGetErrorString(err));                \
          exit(EXIT_FAILURE);                                        \
      }                                                              \
  } while (0)


struct timeval t_start, t_end;
void cputimer_start(){
  gettimeofday(&t_start, 0);
}
double cputimer_stop(const char* info){
  gettimeofday(&t_end, 0);
  double time = (1000000.0*(t_end.tv_sec-t_start.tv_sec) + t_end.tv_usec-t_start.tv_usec);
  printf("Timing - %s. \t\tElasped %.0f microseconds \n", info, time);
  return time;
}

// Initialize the sparse matrix needed for the heat time step
void matrixInit(double* A, int* ArowPtr, int* AcolIndx, int dimX,
    double alpha) {
  // Stencil from the finete difference discretization of the equation
  double stencil[] = { 1, -2, 1 };
  // Variable holding the position to insert a new element
  size_t ptr = 0;
  // Row 0 starts at offset 0. The template never set ArowPtr[0], and managed
  // memory is not guaranteed to be zero, so set it explicitly.
  ArowPtr[0] = 0;
  // Insert a row of zeros at the beginning of the matrix
  ArowPtr[1] = ptr;
  // Fill the non zero entries of the matrix
  for (int i = 1; i < (dimX - 1); ++i) {
    // Insert the elements: A[i][i-1], A[i][i], A[i][i+1]
    for (int k = 0; k < 3; ++k) {
      // Set the value for A[i][i+k-1]
      A[ptr] = stencil[k];
      // Set the column index for A[i][i+k-1]
      AcolIndx[ptr++] = i + k - 1;
    }
    // Set the number of newly added elements
    ArowPtr[i + 1] = ptr;
  }
  // Insert a row of zeros at the end of the matrix
  ArowPtr[dimX] = ptr;
}

int main(int argc, char **argv) {
  int device = 0;            // Device to be used
  int dimX;                  // Dimension of the metal rod
  int nsteps;                // Number of time steps to perform
  int usePrefetch = 1;       // 1: prefetch managed memory, 0: rely on page faults
  double alpha = 0.4;        // Diffusion coefficient
  double* temp;              // Array to store the final time step
  double* A;                 // Sparse matrix A values in the CSR format
  int* ARowPtr;              // Sparse matrix A row pointers in the CSR format
  int* AColIndx;             // Sparse matrix A col values in the CSR format
  int nzv;                   // Number of non zero values in the sparse matrix
  double* tmp;               // Temporal array of dimX for computations
  size_t bufferSize = 0;     // Buffer size needed by some routines
  void* buffer = nullptr;    // Buffer used by some routines in the libraries
  int concurrentAccessQ;     // Check if concurrent access flag is set
  double zero = 0;           // Zero constant
  double one = 1;            // One constant
  double norm;               // Variable for norm values
  double error;              // Variable for storing the relative error
  double tempLeft = 200.;    // Left heat source applied to the rod
  double tempRight = 300.;   // Right heat source applied to the rod
  cublasHandle_t cublasHandle;      // cuBLAS handle
  cusparseHandle_t cusparseHandle;  // cuSPARSE handle
  // The template declared the legacy cusparseMatDescr_t. The legacy csrmv
  // routines were removed in CUDA 12, so we use the generic API instead:
  // one sparse matrix descriptor and two dense vector descriptors.
  cusparseSpMatDescr_t Adescriptor; // CSR matrix A
  cusparseDnVecDescr_t tempDescr;   // dense vector temp (SpMV input)
  cusparseDnVecDescr_t tmpDescr;    // dense vector tmp  (SpMV output)

  if (argc < 3) {
    printf("Usage: %s <dimX> <nsteps> [prefetch=1]\n", argv[0]);
    return EXIT_FAILURE;
  }

  // Read the arguments from the command line
  dimX = atoi(argv[1]);
  nsteps = atoi(argv[2]);
  if (argc > 3) usePrefetch = atoi(argv[3]);

  // Print input arguments
  printf("The X dimension of the grid is %d \n", dimX);
  printf("The number of time steps to perform is %d \n", nsteps);
  printf("Prefetching is %s \n", usePrefetch ? "on" : "off");

  // Get if the cudaDevAttrConcurrentManagedAccess flag is set
  gpuCheck(cudaDeviceGetAttribute(&concurrentAccessQ, cudaDevAttrConcurrentManagedAccess, device));
  printf("cudaDevAttrConcurrentManagedAccess = %d \n", concurrentAccessQ);

  // Calculate the number of non zero values in the sparse matrix. This number
  // is known from the structure of the sparse matrix
  nzv = 3 * dimX - 6;

  // Sizes in bytes of every managed array
  size_t tempBytes   = sizeof(double) * dimX;
  size_t valBytes    = sizeof(double) * nzv;
  size_t rowPtrBytes = sizeof(int) * (dimX + 1);
  size_t colIdxBytes = sizeof(int) * nzv;

  // Allocate temp, tmp and the CSR arrays with Unified Memory
  cputimer_start();
  gpuCheck(cudaMallocManaged(&temp, tempBytes));
  gpuCheck(cudaMallocManaged(&tmp, tempBytes));
  gpuCheck(cudaMallocManaged(&A, valBytes));
  gpuCheck(cudaMallocManaged(&ARowPtr, rowPtrBytes));
  gpuCheck(cudaMallocManaged(&AColIndx, colIdxBytes));
  cputimer_stop("Allocating device memory");

  // Check if concurrentAccessQ is non zero in order to prefetch memory
  if (concurrentAccessQ && usePrefetch) {
    cputimer_start();
    // The CPU writes A, its row pointers, column indices and temp next,
    // so bring those pages to the host first.
    gpuCheck(cudaMemPrefetchAsync(A, valBytes, cudaCpuDeviceId));
    gpuCheck(cudaMemPrefetchAsync(ARowPtr, rowPtrBytes, cudaCpuDeviceId));
    gpuCheck(cudaMemPrefetchAsync(AColIndx, colIdxBytes, cudaCpuDeviceId));
    gpuCheck(cudaMemPrefetchAsync(temp, tempBytes, cudaCpuDeviceId));
    gpuCheck(cudaDeviceSynchronize());
    cputimer_stop("Prefetching GPU memory to the host");
  }

  // Initialize the sparse matrix
  cputimer_start();
  matrixInit(A, ARowPtr, AColIndx, dimX, alpha);
  cputimer_stop("Initializing the sparse matrix on the host");

  //Initiliaze the boundary conditions for the heat equation
  cputimer_start();
  memset(temp, 0, sizeof(double) * dimX);
  temp[0] = tempLeft;
  temp[dimX - 1] = tempRight;
  cputimer_stop("Initializing memory on the host");

  if (concurrentAccessQ && usePrefetch) {
    cputimer_start();
    // Everything the GPU reads or writes in the time loop goes to the device:
    // the three CSR arrays, temp (input) and tmp (output).
    gpuCheck(cudaMemPrefetchAsync(A, valBytes, device));
    gpuCheck(cudaMemPrefetchAsync(ARowPtr, rowPtrBytes, device));
    gpuCheck(cudaMemPrefetchAsync(AColIndx, colIdxBytes, device));
    gpuCheck(cudaMemPrefetchAsync(temp, tempBytes, device));
    gpuCheck(cudaMemPrefetchAsync(tmp, tempBytes, device));
    gpuCheck(cudaDeviceSynchronize());
    cputimer_stop("Prefetching GPU memory to the device");
  }

  // Create the cuBLAS handle
  cublasCheck(cublasCreate(&cublasHandle));

  // Create the cuSPARSE handle
  cusparseCheck(cusparseCreate(&cusparseHandle));

  // Scalars (alpha, beta, the norm result) live in host memory for both libraries.
  // cublasDnrm2 then writes into the host variable `norm` and returns only once
  // the result is ready, so it also synchronizes every iteration.
  cublasCheck(cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_HOST));
  cusparseCheck(cusparseSetPointerMode(cusparseHandle, CUSPARSE_POINTER_MODE_HOST));

  // Create the descriptors used by cuSPARSE: A in CSR (32-bit indices, base 0, double)
  cusparseCheck(cusparseCreateCsr(&Adescriptor, dimX, dimX, nzv,
                                  ARowPtr, AColIndx, A,
                                  CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                  CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
  cusparseCheck(cusparseCreateDnVec(&tempDescr, dimX, temp, CUDA_R_64F));
  cusparseCheck(cusparseCreateDnVec(&tmpDescr, dimX, tmp, CUDA_R_64F));

  // Get the buffer size needed by the SpMV routine: tmp = 1 * A * temp + 0 * tmp
  cusparseCheck(cusparseSpMV_bufferSize(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &one, Adescriptor, tempDescr, &zero, tmpDescr,
                                        CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize));

  // Allocate the buffer needed by cuSPARSE (may be 0 bytes)
  gpuCheck(cudaMalloc(&buffer, bufferSize > 0 ? bufferSize : 1));

  // Timers: total SpMV time (events around each SpMV) and the whole time loop.
  cudaEvent_t spmvStart, spmvStop, loopStart, loopStop;
  gpuCheck(cudaEventCreate(&spmvStart));
  gpuCheck(cudaEventCreate(&spmvStop));
  gpuCheck(cudaEventCreate(&loopStart));
  gpuCheck(cudaEventCreate(&loopStop));
  float spmvMsTotal = 0.f, firstSpmvMs = 0.f, ms = 0.f;
  int iters = 0;

  // Perform the time step iterations
  gpuCheck(cudaEventRecord(loopStart));
  for (int it = 0; it < nsteps; ++it) {
    // tmp = A * temp
    gpuCheck(cudaEventRecord(spmvStart));
    cusparseCheck(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                               &one, Adescriptor, tempDescr, &zero, tmpDescr,
                               CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, buffer));
    gpuCheck(cudaEventRecord(spmvStop));

    // temp = alpha * tmp + temp
    cublasCheck(cublasDaxpy(cublasHandle, dimX, &alpha, tmp, 1, temp, 1));

    // norm = ||tmp||. The PDF pseudocode uses vectorNorm(tmp): tmp = A*temp is the
    // update and goes to 0 at steady state, while ||temp|| stays around 200-300
    // and could never fall below 1e-4. (The template comment says ||temp||.)
    cublasCheck(cublasDnrm2(cublasHandle, dimX, tmp, 1, &norm));

    // nrm2 in host pointer mode has finished, so spmvStop has completed too.
    gpuCheck(cudaEventElapsedTime(&ms, spmvStart, spmvStop));
    spmvMsTotal += ms;
    if (it == 0) firstSpmvMs = ms;
    iters = it + 1;

    // If the norm of A*temp is smaller than 10^-4 exit the loop
    if (norm < 1e-4)
      break;
  }
  gpuCheck(cudaEventRecord(loopStop));
  gpuCheck(cudaEventSynchronize(loopStop));
  float loopMs = 0.f;
  gpuCheck(cudaEventElapsedTime(&loopMs, loopStart, loopStop));

  // Calculate the exact solution below to compute the relative error of the approximation
  thrust::device_ptr<double> thrustPtr(tmp);
  thrust::sequence(thrustPtr, thrustPtr + dimX, tempLeft, (tempRight - tempLeft) / (dimX - 1));

  // The PDF defines error = ||temp - exact|| / ||exact||, so take ||exact|| now,
  // before tmp is overwritten by the difference. (The template divided by ||temp||.)
  double exactNorm;
  cublasCheck(cublasDnrm2(cublasHandle, dimX, tmp, 1, &exactNorm));

  // Calculate the relative approximation error:
  one = -1;
  // tmp = -temp + tmp  (= exact - temp)
  cublasCheck(cublasDaxpy(cublasHandle, dimX, &one, temp, 1, tmp, 1));

  // || tmp || = norm of the absolute error
  cublasCheck(cublasDnrm2(cublasHandle, dimX, tmp, 1, &norm));

  error = norm;
  norm = exactNorm;

  // Calculate the relative error
  error = error / norm;
  printf("The relative error of the approximation is %f\n", error);

  // FLOPs of one SpMV: every stored non-zero costs one multiply and one add.
  double flopsPerSpmv = 2.0 * nzv;
  // The first SpMV also pays one-time costs (lazy kernel loading, cuSPARSE setup and,
  // without prefetching, page faults), so the throughput uses the steady-state
  // iterations 2..iters only.
  double steadyMs = spmvMsTotal - firstSpmvMs;
  double gflops = iters > 1 ? flopsPerSpmv * (iters - 1) / (steadyMs * 1e-3) / 1e9 : 0.0;
  printf("Iterations performed: %d, SpMV total %.3f ms (first %.3f ms, avg %.4f ms), loop %.3f ms\n",
         iters, spmvMsTotal, firstSpmvMs, spmvMsTotal / iters, loopMs);
  printf("SpMV: %.0f FLOP per call, %.3f GFLOP/s (steady state, first call excluded)\n", flopsPerSpmv, gflops);
  // One machine-readable line for the scripts
  printf("RESULT,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6e\n",
         dimX, nsteps, iters, usePrefetch && concurrentAccessQ,
         spmvMsTotal, firstSpmvMs, loopMs, gflops, error);

  gpuCheck(cudaEventDestroy(spmvStart));
  gpuCheck(cudaEventDestroy(spmvStop));
  gpuCheck(cudaEventDestroy(loopStart));
  gpuCheck(cudaEventDestroy(loopStop));

  // Destroy the matrix and vector descriptors
  cusparseCheck(cusparseDestroySpMat(Adescriptor));
  cusparseCheck(cusparseDestroyDnVec(tempDescr));
  cusparseCheck(cusparseDestroyDnVec(tmpDescr));

  // Destroy the cuSPARSE handle
  cusparseCheck(cusparseDestroy(cusparseHandle));

  // Destroy the cuBLAS handle
  cublasCheck(cublasDestroy(cublasHandle));

  // Deallocate memory
  gpuCheck(cudaFree(buffer));
  gpuCheck(cudaFree(temp));
  gpuCheck(cudaFree(tmp));
  gpuCheck(cudaFree(A));
  gpuCheck(cudaFree(ARowPtr));
  gpuCheck(cudaFree(AColIndx));

  return 0;
}
