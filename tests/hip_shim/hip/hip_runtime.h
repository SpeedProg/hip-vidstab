// Just enough of HIP to compile vidstab_sad.hip for the CPU and test the kernels without a GPU.
// Launches run one thread after the other and the "device" is normal memory.
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>

#define __global__ static
#define __device__ static

struct dim3 {
  unsigned int x;
  dim3(unsigned int v) : x(v) {}
};
static unsigned int atomicMin(unsigned int* p, unsigned int v) {
  unsigned int old = *p;
  if (v < old) *p = v;
  return old;
}
static dim3 blockIdx(0), blockDim(0), threadIdx(0);

typedef void* hipStream_t;
typedef void* hipEvent_t;
enum hipError_t { hipSuccess = 0, hipErrorInvalidValue = 1, hipErrorOutOfMemory = 2 };
enum { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };

// Tests set these to imitate a full or failing GPU.
extern "C" {
size_t shim_memory_limit = (size_t)-1;  // for all buffers together
int shim_fail_launch = 0;  // the next launch fails with this error
int shim_device = 0;
}
static hipError_t shim_error = hipSuccess;
static std::map<void*, size_t> shim_buffers;

static hipError_t hipGetLastError() { hipError_t e = shim_error; shim_error = hipSuccess; return e; }
static hipError_t hipGetDevice(int* d) { *d = shim_device; return hipSuccess; }
static hipError_t hipSetDevice(int d) { shim_device = d; return hipSuccess; }
static hipError_t hipStreamCreate(hipStream_t* s) { *s = malloc(1); return hipSuccess; }
static hipError_t hipStreamDestroy(hipStream_t s) { free(s); return hipSuccess; }
static hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
static hipError_t hipMalloc(void** p, size_t n) {
  size_t used = n;
  for (auto& b : shim_buffers) used += b.second;
  if (used > shim_memory_limit) return hipErrorOutOfMemory;
  *p = malloc(n);
  shim_buffers[*p] = n;
  return hipSuccess;
}
static hipError_t hipFree(void* p) { shim_buffers.erase(p); free(p); return hipSuccess; }
static hipError_t hipHostMalloc(void** p, size_t n, unsigned) { *p = malloc(n); return hipSuccess; }
static hipError_t hipHostFree(void* p) { free(p); return hipSuccess; }
static hipError_t hipEventCreate(hipEvent_t* e) { *e = malloc(1); return hipSuccess; }
static hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
static hipError_t hipEventDestroy(hipEvent_t e) { free(e); return hipSuccess; }
static hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
static hipError_t hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) { *ms = 0; return hipSuccess; }
static hipError_t hipMemcpyAsync(void* d, const void* s, size_t n, int, hipStream_t) { memcpy(d, s, n); return hipSuccess; }
static hipError_t hipMemsetAsync(void* d, int v, size_t n, hipStream_t) { memset(d, v, n); return hipSuccess; }

template <class Kernel, class... Args>
static void shim_launch(Kernel kernel, dim3 grid, dim3 block, Args... args) {
  if (shim_fail_launch) { shim_error = (hipError_t)shim_fail_launch; shim_fail_launch = 0; return; }
  blockDim = block;
  for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x)
    for (threadIdx.x = 0; threadIdx.x < block.x; ++threadIdx.x) kernel(args...);
}
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) shim_launch(kernel, grid, block, __VA_ARGS__)
