// Just enough of HIP to compile vidstab_sad.hip for the CPU and test the kernels without a GPU.
// Launches run one thread after the other and the "device" is normal memory.
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define __global__ static
#define __device__ static

struct dim3 {
  unsigned int x;
  dim3(unsigned int v) : x(v) {}
};
static dim3 blockIdx(0), blockDim(0), threadIdx(0);

typedef int hipError_t;
typedef void* hipStream_t;
typedef int hipEvent_t;
enum { hipSuccess = 0, hipErrorOutOfMemory = 2 };
enum { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };

// Tests set these to imitate a full or failing GPU.
extern "C" {
size_t shim_memory_limit = (size_t)-1;
int shim_fail_launch = 0;  // 1: the next launch fails
int shim_device = 0;
}
static int shim_error = 0;

static int hipGetLastError() { int e = shim_error; shim_error = 0; return e; }
static int hipGetDevice(int* d) { *d = shim_device; return 0; }
static int hipSetDevice(int d) { shim_device = d; return 0; }
static int hipStreamCreate(hipStream_t* s) { *s = malloc(1); return 0; }
static int hipStreamDestroy(hipStream_t s) { free(s); return 0; }
static int hipStreamSynchronize(hipStream_t) { return 0; }
static int hipMalloc(void** p, size_t n) {
  if (n > shim_memory_limit) return hipErrorOutOfMemory;
  *p = malloc(n);
  return 0;
}
static int hipFree(void* p) { free(p); return 0; }
static int hipEventCreate(hipEvent_t*) { return 0; }
static int hipEventDestroy(hipEvent_t) { return 0; }
static int hipEventRecord(hipEvent_t, hipStream_t) { return 0; }
static int hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) { *ms = 0; return 0; }
static int hipMemcpyAsync(void* d, const void* s, size_t n, int, hipStream_t) { memcpy(d, s, n); return 0; }
static int hipMemsetAsync(void* d, int v, size_t n, hipStream_t) { memset(d, v, n); return 0; }

template <class Kernel, class... Args>
static void shim_launch(Kernel kernel, dim3 grid, dim3 block, Args... args) {
  if (shim_fail_launch) { shim_fail_launch = 0; shim_error = 1; return; }
  blockDim = block;
  for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x)
    for (threadIdx.x = 0; threadIdx.x < block.x; ++threadIdx.x) kernel(args...);
}
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) shim_launch(kernel, grid, block, __VA_ARGS__)
