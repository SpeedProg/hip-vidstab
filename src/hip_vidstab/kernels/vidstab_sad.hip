// HIP kernels for camera-jitter measurement.
//
// Search semantics mirror the vid.stab reference (motiondetect.c): integer
// SAD on box-blurred frames, step-6 coarse lattice with the (0,0) seed
// prepended, strict-< winner scan, step-halving refine around the winner.
// No early-exit (SPMD-friendly). Deterministic: ties keep the first candidate.
//
// Build: ./build.sh -> libvidstab_sad_hip.so
//
// Cross-pair batching: one thread per (row x candidate), where each row is
// one (frame-pair x field). The whole chunk runs in a handful of launches.
// The full SAD matrix never leaves the device; only per-row winners do.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// ---- Packed byte arithmetic --------------------------------------------

__device__ inline unsigned int load4(const unsigned char* p) {
  unsigned int v;
  memcpy(&v, p, 4);  // unaligned
  return v;
}

// acc + sum of |a - b| over the four bytes
__device__ inline unsigned int sad4(unsigned int a, unsigned int b, unsigned int acc) {
#if defined(__AMDGCN__)
  return __builtin_amdgcn_sad_u8(a, b, acc);
#else
  for (int i = 0; i < 32; i += 8) {
    int d = (int)((a >> i) & 255u) - (int)((b >> i) & 255u);
    acc += (unsigned int)(d < 0 ? -d : d);
  }
  return acc;
#endif
}

struct Bytes16 {
  unsigned int w[4];
};
__device__ inline Bytes16 load16(const unsigned char* p) {
  Bytes16 v;
  memcpy(&v, p, 16);  // unaligned
  return v;
}

__device__ inline int clamp_shift(int v, int ms) { return v > ms ? ms : (v < -ms ? -ms : v); }

// ---- SAD + per-row winners ---------------------------------------------
//
// A row is one field of one pair. Field sizes are multiples of 16, so rows of
// pixels are compared 16 at a time.

// Error of a field against the previous frame, shifted by (dx, dy). Sums only
// grow: above `stop` the exact value does not matter any more. Patches outside
// the frame (the caller leaves enough margin; kept as defense) never win.
__device__ inline unsigned int field_error(
    const unsigned char* curr, const unsigned char* prev, int fx, int fy, int size,
    int dx, int dy, int W, int H, unsigned int stop) {
  int c0x = fx - size / 2, c0y = fy - size / 2;
  int x0 = c0x + dx, y0 = c0y + dy;
  if (c0x < 0 || c0y < 0 || c0x + size > W || c0y + size > H ||
      x0 < 0 || y0 < 0 || x0 + size > W || y0 + size > H)
    return 0xFFFFFFFFu;
  unsigned int sum = 0u;
  for (int y = 0; y < size; ++y) {
    if ((y & 3) == 0 && sum > stop) break;
    const unsigned char* r0 = curr + (size_t)(c0y + y) * W + c0x;
    const unsigned char* r1 = prev + (size_t)(y0 + y) * W + x0;
    for (int x = 0; x < size; x += 16) {
      Bytes16 a = load16(r0 + x), b = load16(r1 + x);
      for (int i = 0; i < 4; ++i) sum = sad4(a.w[i], b.w[i], sum);
    }
  }
  return sum;
}

// Errors of every field_step-th field at center[row] + base[c], clamped to +-ms.
// Gives up on positions that are worse than bound[row], the error of a position
// that is among the candidates. Column 0 is the center.
__global__ void sad_kernel(
    const unsigned char* frames, const int* curr_idx, const int* prev_idx,
    const int* fx, const int* fy, const int* fsize,
    const int* cx, const int* cy,
    const int* base_dx, const int* base_dy,
    const unsigned int* bound, const double* contrast, double min_contrast, unsigned int* sad,
    int W, int H, int ms, int num_pairs, int num_fields, int field_step, int num_cand) {
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  int used = (num_fields + field_step - 1) / field_step;
  if (gid >= (long long)num_pairs * used * num_cand) return;
  int i = (int)(gid / num_cand), c = (int)(gid % num_cand);
  int p = i / used, f = i % used * field_step;
  int row = p * num_fields + f;
  if (contrast[row] < min_contrast) {  // never selected
    sad[gid] = 0xFFFFFFFFu;
    return;
  }
  size_t frame = (size_t)W * (size_t)H;
  sad[gid] = field_error(
      frames + (size_t)curr_idx[p] * frame, frames + (size_t)prev_idx[p] * frame, fx[f], fy[f], fsize[f],
      clamp_shift(cx[row] + base_dx[c], ms), clamp_shift(cy[row] + base_dy[c], ms), W, H, bound[row]);
}

// Lowers bound[row] to the error at the shifts that other fields of the pair have:
// when the camera moves, most fields move alike.
__global__ void hint_kernel(
    const unsigned char* frames, const int* curr_idx, const int* prev_idx,
    const int* fx, const int* fy, const int* fsize,
    const int* hint_x, const int* hint_y,
    unsigned int* bound, const double* contrast, double min_contrast,
    int W, int H, int num_pairs, int num_fields, int num_hints) {
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (long long)num_pairs * num_fields * num_hints) return;
  int row = (int)(gid / num_hints), h = (int)(gid % num_hints);
  if (contrast[row] < min_contrast) return;
  int p = row / num_fields, f = row % num_fields;
  size_t frame = (size_t)W * (size_t)H;
  atomicMin(&bound[row], field_error(
      frames + (size_t)curr_idx[p] * frame, frames + (size_t)prev_idx[p] * frame, fx[f], fy[f], fsize[f],
      hint_x[p * num_hints + h], hint_y[p * num_hints + h], W, H, bound[row]));
}

// Reads the centers and replaces them with the winners (tx/ty in, tx/ty out).
__global__ void win_kernel(
    const unsigned int* sad,
    const int* base_dx, const int* base_dy,
    int* tx, int* ty, unsigned int* out_best,
    int ms, int num_rows, int num_cand) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= num_rows) return;
  const unsigned int* s = sad + (size_t)row * num_cand;
  int win = 0;
  for (int c = 1; c < num_cand; ++c)
    if (s[c] < s[win]) win = c;
  out_best[row] = s[win];
  tx[row] = clamp_shift(tx[row] + base_dx[win], ms);
  ty[row] = clamp_shift(ty[row] + base_dy[win], ms);
}

// ---- Blur + contrast ----------------------------------------------------
//
// Motion is estimated on box-blurred frames, like vid.stab (integer
// round-half-up, reflect101 borders like cv2).

// One thread blurs BLUR_RUN pixels of a row: it adds up the columns around
// them first, and then slides over these sums.
const int BLUR_RUN = 8;
const int BLUR_RADIUS = 3;

__device__ inline int reflect(int v, int size) { return v < 0 ? -v : (v >= size ? 2 * size - v - 2 : v); }

__global__ void blur_kernel(const unsigned char* src_all, unsigned char* dst_all, int W, int H, int num_frames) {
  const int R = BLUR_RADIUS, K = 2 * R + 1;
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  int runs = (W + BLUR_RUN - 1) / BLUR_RUN;
  if (gid >= (long long)num_frames * H * runs) return;
  size_t offset = (size_t)(gid / ((long long)H * runs)) * W * H;
  int rem = (int)(gid % ((long long)H * runs));
  int y = rem / runs, x = rem % runs * BLUR_RUN;
  const unsigned char* src = src_all + offset;
  unsigned char* dst = dst_all + offset + (size_t)y * W + x;
  unsigned int column[16];  // of x - R and the following
  if (x >= R && x - R + 16 <= W) {
    unsigned int even[4] = {0, 0, 0, 0}, odd[4] = {0, 0, 0, 0};  // two 16-bit sums each
    for (int dy = -R; dy <= R; ++dy) {
      Bytes16 v = load16(src + (size_t)reflect(y + dy, H) * W + x - R);
      for (int i = 0; i < 4; ++i) {
        even[i] += v.w[i] & 0x00FF00FFu;
        odd[i] += (v.w[i] >> 8) & 0x00FF00FFu;
      }
    }
    for (int i = 0; i < 4; ++i) {
      column[4 * i] = even[i] & 0xFFFFu;
      column[4 * i + 1] = odd[i] & 0xFFFFu;
      column[4 * i + 2] = even[i] >> 16;
      column[4 * i + 3] = odd[i] >> 16;
    }
  } else {
    for (int i = 0; i < BLUR_RUN + 2 * R; ++i) {
      column[i] = 0;
      if (x + i - R >= W + R) continue;
      for (int dy = -R; dy <= R; ++dy) column[i] += src[(size_t)reflect(y + dy, H) * W + reflect(x + i - R, W)];
    }
  }
  unsigned int sum = 0;
  for (int i = 0; i < K - 1; ++i) sum += column[i];
  unsigned char out[BLUR_RUN];
  for (int i = 0; i < BLUR_RUN; ++i) {
    sum += column[i + K - 1];
    out[i] = (unsigned char)((sum + K * K / 2) / (K * K));
    sum -= column[i];
  }
  if (x + BLUR_RUN <= W) memcpy(dst, out, BLUR_RUN);
  else for (int i = 0; x + i < W; ++i) dst[i] = out[i];
}

// Michelson contrast of each field of the current frame.
__global__ void contrast_kernel(
    const unsigned char* frames, const int* curr_idx,
    const int* fx, const int* fy, const int* fsize,
    double* out,
    int W, int H, int num_pairs, int num_fields) {
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)num_pairs * num_fields;
  if (gid >= total) return;
  int p = (int)(gid / num_fields);
  int f = (int)(gid % num_fields);
  const unsigned char* img = frames + (size_t)curr_idx[p] * (size_t)W * (size_t)H;
  int cx = fx[f], cy = fy[f], sz = fsize[f];
  int s2 = sz / 2;
  int mini = 255, maxi = 0;
  for (int y = cy - s2; y < cy + s2; ++y) {
    for (int x = cx - s2; x < cx + s2; ++x) {
      int v = img[y * W + x];
      if (v < mini) mini = v;
      if (v > maxi) maxi = v;
    }
  }
  double dmin = (double)mini, dmax = (double)maxi;
  out[gid] = (dmax - dmin) / (dmax + dmin + 0.1);
}

// ---- Entry points --------------------------------------------------------
//
// Device buffers persist across calls and grow on demand. NOT thread-safe:
// buffers and the stream are process-global; the Python side serializes calls.

namespace {
struct Buffer {
  void* ptr = nullptr;
  size_t cap = 0;
  bool grow(size_t need) {
    if (need <= cap) return true;
    release();
    if (hipMalloc(&ptr, need) != hipSuccess) { ptr = nullptr; return false; }
    cap = need;
    return true;
  }
  void release() {
    if (ptr) (void)hipFree(ptr);
    ptr = nullptr;
    cap = 0;
  }
};

// Page-locked host memory: the GPU reads it directly, without another copy by the driver.
struct HostBuffer {
  void* ptr = nullptr;
  size_t cap = 0;
  hipEvent_t sent = nullptr;  // the last upload from this buffer
  bool grow(size_t need) {
    if (!sent && hipEventCreate(&sent) != hipSuccess) { sent = nullptr; return false; }
    if (need <= cap) return true;
    if (ptr) (void)hipHostFree(ptr);
    cap = 0;
    if (hipHostMalloc(&ptr, need, 0) != hipSuccess) { ptr = nullptr; return false; }
    cap = need;
    return true;
  }
  void release() {
    if (ptr) (void)hipHostFree(ptr);
    if (sent) (void)hipEventDestroy(sent);
    ptr = nullptr;
    sent = nullptr;
    cap = 0;
  }
};

const int HINT_STEP = 32;  // every n-th field is searched first
const size_t UPLOAD_BYTES = (size_t)16 << 20;  // per host buffer, unless one frame is larger

struct State {
  hipStream_t stream = nullptr;
  int device = -1;
  Buffer raw, blur, tables, rows, sad;
  HostBuffer upload[2];
  size_t bytes() const { return raw.cap + blur.cap + tables.cap + rows.cap + sad.cap; }
  void release() {
    for (Buffer* b : {&raw, &blur, &tables, &rows, &sad}) b->release();
    for (HostBuffer& b : upload) b.release();
    if (stream) (void)hipStreamDestroy(stream);
    stream = nullptr;
    device = -1;
  }
} state;

// Buffers and stream belong to one device. Move when the caller selected another one.
bool use_current_device() {
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) return false;
  if (state.device != device) {
    if (state.device >= 0) {
      (void)hipSetDevice(state.device);
      state.release();
      (void)hipSetDevice(device);
    }
    if (hipStreamCreate(&state.stream) != hipSuccess) { state.stream = nullptr; return false; }
    state.device = device;
  }
  return true;
}

// Copy the frames to the device: one host buffer is filled while the other one is sent.
hipError_t upload_frames(const unsigned char* const* frames, size_t count, size_t frame, unsigned char* target) {
  size_t batch = UPLOAD_BYTES / frame ? UPLOAD_BYTES / frame : 1;
  if (batch > count) batch = count;
  for (size_t at = 0, turn = 0; at < count; at += batch, ++turn) {
    HostBuffer& host = state.upload[turn % 2];
    size_t n = count - at < batch ? count - at : batch;
    if (!host.grow(batch * frame)) return hipErrorOutOfMemory;
    hipError_t e = turn < 2 ? hipSuccess : hipEventSynchronize(host.sent);
    if (e != hipSuccess) return e;
    for (size_t i = 0; i < n; ++i) memcpy((unsigned char*)host.ptr + i * frame, frames[at + i], frame);
    e = hipMemcpyAsync(target + at * frame, host.ptr, n * frame, hipMemcpyHostToDevice, state.stream);
    if (e == hipSuccess) e = hipEventRecord(host.sent, state.stream);
    if (e != hipSuccess) return e;
  }
  return hipSuccess;
}
}  // namespace

// Free all memory of this library.
extern "C" void hip_release() {
  int device = 0;
  if (state.device < 0 || hipGetDevice(&device) != hipSuccess) return;
  (void)hipSetDevice(state.device);
  state.release();
  (void)hipSetDevice(device);
}

// Device memory held for the next call.
extern "C" size_t hip_cached_bytes() { return state.bytes(); }

// Returns 0, -2 if device memory ran out, or another negative number.
// frames: num_frames pointers to gray frames of W x H without gaps; pair p compares curr_idx[p] with prev_idx[p].
// out_stats: upload + compute ms, download ms.
extern "C" int hip_process(
    const unsigned char* const* frames, int num_frames, const int* curr_idx, const int* prev_idx,
    const int* fx, const int* fy, const int* fsize,
    int* out_tx, int* out_ty, unsigned int* out_best, double* out_contrast,
    double* out_stats,
    int W, int H, int ms, int step_coarse,
    int num_pairs, int num_fields, double min_contrast) {
  const int OOM = -2;
  const int block = 256;
  size_t P = (size_t)num_pairs, F = (size_t)num_fields, N = (size_t)num_frames;
  const int num_hints = (num_fields + HINT_STEP - 1) / HINT_STEP;  // per pair
  size_t rows = P * F, hints = P * (size_t)num_hints, pixels = N * (size_t)W * (size_t)H;
  if (!use_current_device()) return -200;

  // Search offsets of the coarse round and the two refine rounds (vid.stab's
  // halving schedule for step 6), each with the center first.
  const int radius[3] = {ms, 3, 2}, step[3] = {step_coarse, 3, 1};
  int first[4] = {0, 0, 0, 0};
  for (int r = 0; r < 3; ++r) {
    int side = 2 * radius[r] / step[r] + 1;
    first[r + 1] = first[r] + side * side + 1;  // upper bound: the center may be on the lattice
  }
  int cands[3];
  size_t num_off = (size_t)first[3];
  size_t table_ints = 3 * F + 2 * P + 2 * num_off;
  int* table = (int*)malloc(table_ints * sizeof(int));
  if (!table) return -201;
  memcpy(table, fx, F * sizeof(int));
  memcpy(table + F, fy, F * sizeof(int));
  memcpy(table + 2 * F, fsize, F * sizeof(int));
  memcpy(table + 3 * F, curr_idx, P * sizeof(int));
  memcpy(table + 3 * F + P, prev_idx, P * sizeof(int));
  int *h_dx = table + 3 * F + 2 * P, *h_dy = h_dx + num_off;
  memset(h_dx, 0, 2 * num_off * sizeof(int));
  for (int r = 0; r < 3; ++r) {
    int n = first[r] + 1;
    for (int y = -radius[r]; y <= radius[r]; y += step[r])
      for (int x = -radius[r]; x <= radius[r]; x += step[r])
        if (x != 0 || y != 0) { h_dx[n] = x; h_dy[n] = y; ++n; }
    cands[r] = n - first[r];
  }

  // HIP counts the threads of a launch in 32 bits
  size_t sads = rows * (size_t)cands[0];
  if (pixels >= (size_t)1 << 31 || sads >= (size_t)1 << 31) { free(table); return -202; }
  if (!state.raw.grow(pixels) || !state.blur.grow(pixels) || !state.tables.grow(table_ints * sizeof(int)) ||
      !state.rows.grow(rows * (sizeof(double) + 3 * sizeof(int)) + hints * 3 * sizeof(int)) ||
      !state.sad.grow(sads * sizeof(unsigned int))) {
    free(table);
    return OOM;
  }
  unsigned char *d_raw = (unsigned char*)state.raw.ptr, *d_blur = (unsigned char*)state.blur.ptr;
  const int* d_table = (const int*)state.tables.ptr;
  const int *d_fx = d_table, *d_fy = d_fx + F, *d_fs = d_fy + F, *d_curr = d_fs + F, *d_prev = d_curr + P;
  const int *d_dx = d_prev + P, *d_dy = d_dx + num_off;
  double* d_contrast = (double*)state.rows.ptr;
  int *d_tx = (int*)(d_contrast + rows), *d_ty = d_tx + rows;
  unsigned int *d_best = (unsigned int*)(d_ty + rows), *d_sad = (unsigned int*)state.sad.ptr;
  int *d_hint_x = (int*)(d_best + rows), *d_hint_y = d_hint_x + hints;
  unsigned int* d_hint_best = (unsigned int*)(d_hint_y + hints);

  hipStream_t st = state.stream;
  hipEvent_t e0, e1, e2;
  if (hipEventCreate(&e0) != hipSuccess) { free(table); return -203; }
  if (hipEventCreate(&e1) != hipSuccess) { (void)hipEventDestroy(e0); free(table); return -203; }
  if (hipEventCreate(&e2) != hipSuccess) { (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); free(table); return -203; }
  int rc = 0;
  auto groups = [&](size_t threads) { return dim3((unsigned int)((threads + block - 1) / block)); };
  auto failed = [&](hipError_t e, int code) {
    if (rc == 0 && e != hipSuccess) rc = e == hipErrorOutOfMemory ? OOM : code;
  };
#define CHECK(call, code) do { if (rc == 0) failed(call, code); } while (0)
#define LAUNCH(code, kernel, threads, ...) do { if (rc == 0) { \
    hipLaunchKernelGGL(kernel, groups(threads), dim3(block), 0, st, __VA_ARGS__); \
    failed(hipGetLastError(), code); } } while (0)
  (void)hipGetLastError();  // forget errors from before this call
  CHECK(hipEventRecord(e0, st), -210);
  CHECK(upload_frames(frames, N, (size_t)W * (size_t)H, d_raw), -211);
  CHECK(hipMemcpyAsync((void*)d_table, table, table_ints * sizeof(int), hipMemcpyHostToDevice, st), -212);
  CHECK(hipMemsetAsync(d_tx, 0, 2 * rows * sizeof(int), st), -213);
  CHECK(hipMemsetAsync(d_best, 0xFF, rows * sizeof(unsigned int), st), -214);
  LAUNCH(-220, blur_kernel, N * H * ((W + BLUR_RUN - 1) / BLUR_RUN), d_raw, d_blur, W, H, num_frames);
  LAUNCH(-227, contrast_kernel, rows, d_blur, d_curr, d_fx, d_fy, d_fs, d_contrast, W, H, num_pairs, num_fields);
#define SEARCH(code, r, count, field_step, limit, x, y, error) \
  LAUNCH(code, sad_kernel, (count) * (size_t)cands[r], d_blur, d_curr, d_prev, d_fx, d_fy, d_fs, d_tx, d_ty, \
         d_dx + first[r], d_dy + first[r], limit, d_contrast, min_contrast, d_sad, \
         W, H, ms, num_pairs, num_fields, field_step, cands[r]); \
  LAUNCH(code - 10, win_kernel, count, d_sad, d_dx + first[r], d_dy + first[r], x, y, error, ms, (int)(count), cands[r])
  // Find good bounds for the coarse round: the error without movement, then at
  // the shifts of some fields. They do not change which position wins.
  CHECK(hipMemsetAsync(d_hint_x, 0, 2 * hints * sizeof(int), st), -216);
  LAUNCH(-217, hint_kernel, rows, d_blur, d_curr, d_prev, d_fx, d_fy, d_fs, d_hint_x, d_hint_y,
         d_best, d_contrast, min_contrast, W, H, num_pairs, num_fields, 1);
  SEARCH(-221, 0, hints, HINT_STEP, d_best, d_hint_x, d_hint_y, d_hint_best);
  LAUNCH(-218, hint_kernel, rows * num_hints, d_blur, d_curr, d_prev, d_fx, d_fy, d_fs, d_hint_x, d_hint_y,
         d_best, d_contrast, min_contrast, W, H, num_pairs, num_fields, num_hints);
  for (int r = 0; r < 3; ++r) { SEARCH(-222 - r, r, rows, 1, d_best, d_tx, d_ty, d_best); }
#undef SEARCH
  CHECK(hipEventRecord(e1, st), -240);
  CHECK(hipMemcpyAsync(out_tx, d_tx, rows * sizeof(int), hipMemcpyDeviceToHost, st), -241);
  CHECK(hipMemcpyAsync(out_ty, d_ty, rows * sizeof(int), hipMemcpyDeviceToHost, st), -242);
  CHECK(hipMemcpyAsync(out_best, d_best, rows * sizeof(unsigned int), hipMemcpyDeviceToHost, st), -243);
  CHECK(hipMemcpyAsync(out_contrast, d_contrast, rows * sizeof(double), hipMemcpyDeviceToHost, st), -244);
  CHECK(hipEventRecord(e2, st), -245);
  // Always wait: queued copies still use the host buffers, also after an error.
  failed(hipStreamSynchronize(st), -250);
#undef CHECK
#undef LAUNCH
  float compute = 0, download = 0;
  if (rc == 0) {
    (void)hipEventElapsedTime(&compute, e0, e1);
    (void)hipEventElapsedTime(&download, e1, e2);
  }
  out_stats[0] = compute;
  out_stats[1] = download;
  (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); (void)hipEventDestroy(e2);
  free(table);
  return rc;
}
