/*
Memory management for train_gpt2_fp32.cu: explicit device memory or Unified Memory.

The mode is read once from the environment variable MEM_MODE, so a single binary
runs every variant and the kernels are identical in all of them:

  explicit     cudaMalloc + cudaMemcpy, the original llm.c behaviour (default)
  um           cudaMallocManaged, no explicit copies, pages migrate on demand
  um_advise    um + cudaMemAdvise hints
  um_prefetch  um_advise + cudaMemPrefetchAsync

Include this file after cudaCheck() has been defined.
*/
#ifndef UNIFIED_MEMORY_H
#define UNIFIED_MEMORY_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { MEM_EXPLICIT = 0, MEM_UM = 1, MEM_UM_ADVISE = 2, MEM_UM_PREFETCH = 3 } MemMode;
static const char* const MEM_MODE_NAMES[] = { "explicit", "um", "um_advise", "um_prefetch" };

static MemMode mem_mode() {
    static int mode = -1; // -1: environment not read yet
    if (mode >= 0) { return (MemMode)mode; }
    const char* name = getenv("MEM_MODE");
    if (name == NULL) { name = "explicit"; }
    for (int i = 0; i < 4; i++) {
        if (strcmp(name, MEM_MODE_NAMES[i]) == 0) { mode = i; }
    }
    if (mode < 0) {
        fprintf(stderr, "Unknown MEM_MODE '%s' (use explicit, um, um_advise or um_prefetch)\n", name);
        exit(EXIT_FAILURE);
    }
    if (mode != MEM_EXPLICIT) {
        // We need on-demand paging: hints and prefetching require it, and so does
        // allocating more managed memory than the GPU has.
        int device, concurrent = 0;
        cudaCheck(cudaGetDevice(&device));
        cudaCheck(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, device));
        if (!concurrent) {
            fprintf(stderr, "MEM_MODE=%s needs cudaDevAttrConcurrentManagedAccess\n", name);
            exit(EXIT_FAILURE);
        }
    }
    return (MemMode)mode;
}

static const char* mem_mode_name() { return MEM_MODE_NAMES[mem_mode()]; }
static bool um_enabled() { return mem_mode() != MEM_EXPLICIT; }

// CUDA 13 changed both calls to take a cudaMemLocation instead of a device id.
static void um_advise(const void* ptr, size_t bytes, cudaMemoryAdvise advice, int device) {
#if CUDART_VERSION >= 13000
    cudaMemLocation location;
    location.type = cudaMemLocationTypeDevice;
    location.id = device;
    cudaCheck(cudaMemAdvise(ptr, bytes, advice, location));
#else
    cudaCheck(cudaMemAdvise(ptr, bytes, advice, device));
#endif
}

static void um_prefetch(const void* ptr, size_t bytes, bool to_gpu) {
    int device;
    cudaCheck(cudaGetDevice(&device));
#if CUDART_VERSION >= 13000
    cudaMemLocation location;
    location.type = to_gpu ? cudaMemLocationTypeDevice : cudaMemLocationTypeHost;
    location.id = to_gpu ? device : 0; // ignored for the host
    cudaCheck(cudaMemPrefetchAsync(ptr, bytes, location, 0));
#else
    cudaCheck(cudaMemPrefetchAsync(ptr, bytes, to_gpu ? device : cudaCpuDeviceId));
#endif
}

// Allocate a large buffer that is used almost only by kernels (parameters,
// gradients, optimizer state, activations).
static void* mem_alloc_gpu_buffer(size_t bytes) {
    void* ptr = NULL;
    if (!um_enabled()) {
        cudaCheck(cudaMalloc(&ptr, bytes));
        return ptr;
    }
    cudaCheck(cudaMallocManaged(&ptr, bytes));
    if (mem_mode() >= MEM_UM_ADVISE) {
        int device;
        cudaCheck(cudaGetDevice(&device));
        um_advise(ptr, bytes, cudaMemAdviseSetPreferredLocation, device);
    }
    return ptr;
}

// Allocate a small buffer that the CPU fills every step and kernels only read
// (input and target tokens).
static void* mem_alloc_input_buffer(size_t bytes) {
    void* ptr = NULL;
    if (!um_enabled()) {
        cudaCheck(cudaMalloc(&ptr, bytes));
        return ptr;
    }
    cudaCheck(cudaMallocManaged(&ptr, bytes));
    if (mem_mode() >= MEM_UM_ADVISE) {
        um_advise(ptr, bytes, cudaMemAdviseSetReadMostly, 0); // device is ignored for this hint
    }
    return ptr;
}

// Populate a whole buffer on the GPU once, right after it is allocated or loaded.
// If it does not fit in the free GPU memory we leave it to demand paging, because
// the prefetch would only evict other managed pages.
static void um_populate_on_gpu(const void* ptr, size_t bytes) {
    if (mem_mode() != MEM_UM_PREFETCH) { return; }
    size_t free_bytes, total_bytes;
    cudaCheck(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (bytes > free_bytes) {
        printf("prefetch skipped: buffer %zu MiB, free GPU memory %zu MiB\n", bytes >> 20, free_bytes >> 20);
        return;
    }
    um_prefetch(ptr, bytes, true);
    // wait, so that the next call sees the correct amount of free memory
    cudaCheck(cudaDeviceSynchronize());
}

// Copy CPU data into an input buffer.
static void mem_write_input(void* dst, const void* src, size_t bytes) {
    if (!um_enabled()) {
        cudaCheck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
        return;
    }
    // cudaMemcpy is ordered after earlier kernels, a plain CPU write is not.
    // Wait until no kernel can still be reading the previous batch.
    cudaCheck(cudaDeviceSynchronize());
    memcpy(dst, src, bytes);
    if (mem_mode() == MEM_UM_PREFETCH) { um_prefetch(dst, bytes, true); }
}

// Make GPU results readable by the CPU. Explicit mode copies them to `staging`;
// UM modes return the managed pointer itself. Call mem_end_host_read() afterwards.
static const float* mem_begin_host_read(const float* src, float* staging, size_t bytes) {
    if (!um_enabled()) {
        cudaCheck(cudaMemcpy(staging, src, bytes, cudaMemcpyDeviceToHost));
        return staging;
    }
    if (mem_mode() == MEM_UM_PREFETCH) { um_prefetch(src, bytes, false); }
    cudaCheck(cudaDeviceSynchronize()); // kernels (and the prefetch) must be done
    return src;
}

// The CPU is done reading: in um_prefetch mode send the pages back, so that the
// next kernel that uses this buffer does not fault.
static void mem_end_host_read(const float* src, size_t bytes) {
    if (mem_mode() == MEM_UM_PREFETCH) { um_prefetch(src, bytes, true); }
}

#endif
