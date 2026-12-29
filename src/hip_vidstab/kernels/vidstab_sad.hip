// HIP native SAD kernels for camera-jitter measurement (production).
//
// Search semantics mirror the vid.stab reference (motiondetect.c): integer
// SAD, step-6 coarse lattice with the (0,0) seed prepended, strict-< winner
// scan, step-halving refine around the winner. No early-exit (SPMD-friendly).
// Deterministic: ties keep the first candidate.
//
// Build: ./build.sh -> libvidstab_sad_hip.so
//
// The .so exposes one entry point:
//   int hip_process(const void* curr_ptr, const void* prev_ptr, ...);
//
// Cross-pair batching: one thread per (row x candidate), where each row is
// one (frame-pair x field). The whole chunk (all pairs x all fields) runs
// in a handful of launches (coarse + 2 refines + blur + contrast),
// amortizing launch + memcpy. The full SAD matrix never leaves the device;
// only per-row winners are downloaded.
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstdio>

// (Retired experiment entries removed; cross-pair SAD kernels below are the
// production compute path shared by the hip_process entry point.)

// ---- SAD + fused per-row winners --------------------------------------
//
// cand = center[row] + base[c], clamped to +-ms. The full SAD matrix never
// leaves the device: win_kernel reduces each row with seed-col-0,
// strict-< scan semantics, so D2H shrinks from rows*cands uints to
// 3 uints/int per row. Out-of-bounds patches (cannot happen given field
// margins + clamp; kept as defense) write UINT32_MAX and can never win.
// Refine rounds include the previous center as col 0 (recomputed SAD equals
// the seeded best, so the scan outcome is identical to seeding + skipping).

__global__ void sad_kernel(
    const unsigned char* curr_all, const unsigned char* prev_all,
    const int* fx, const int* fy, const int* fsize,
    const int* pidx, const int* fidx,
    const int* cx, const int* cy,
    const int* base_dx, const int* base_dy,
    unsigned int* sad,
    int W, int H, int ms, int num_rows, int num_cand) {
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)num_rows * num_cand;
  if (gid >= total) return;
  int row = (int)(gid / num_cand);
  int c = (int)(gid % num_cand);
  size_t frame = (size_t)W * (size_t)H;
  int p = pidx[row];
  int f = fidx[row];
  const unsigned char* curr = curr_all + (size_t)p * frame;
  const unsigned char* prev = prev_all + (size_t)p * frame;
  int fxx = fx[f], fyy = fy[f], sz = fsize[f];
  int dx = cx[row] + base_dx[c];
  int dy = cy[row] + base_dy[c];
  if (dx > ms) dx = ms; else if (dx < -ms) dx = -ms;
  if (dy > ms) dy = ms; else if (dy < -ms) dy = -ms;
  int s2 = sz / 2;
  int c0x = fxx - s2, c0y = fyy - s2;   // curr patch origin (in-bounds by placement)
  int x0 = c0x + dx, y0 = c0y + dy;     // prev patch origin
  if (x0 < 0 || y0 < 0 || x0 + sz > W || y0 + sz > H) {
    sad[gid] = 0xFFFFFFFFu;
    return;
  }
  unsigned int sum = 0u;
  for (int y = 0; y < sz; ++y) {
    const unsigned char* r0 = curr + (c0y + y) * W + c0x;
    const unsigned char* r1 = prev + (y0 + y) * W + x0;
    #pragma unroll 4
    for (int x = 0; x < sz; ++x) {
      int a = r0[x];
      int b = r1[x];
      sum += (unsigned int)(a > b ? a - b : b - a);
    }
  }
  sad[gid] = sum;
}

__global__ void win_kernel(
    const unsigned int* sad,
    const int* cx, const int* cy,
    const int* base_dx, const int* base_dy,
    int* out_tx, int* out_ty, unsigned int* out_best,
    int ms, int num_rows, int num_cand) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= num_rows) return;
  const unsigned int* s = sad + (size_t)row * num_cand;
  int ccx = cx[row], ccy = cy[row];
  // col 0 is the seed; clamp formula identical to sad_kernel
  int bx = ccx + base_dx[0], by = ccy + base_dy[0];
  if (bx > ms) bx = ms; else if (bx < -ms) bx = -ms;
  if (by > ms) by = ms; else if (by < -ms) by = -ms;
  unsigned int best = s[0];
  for (int c = 1; c < num_cand; ++c) {
    unsigned int v = s[c];
    if (v < best) {
      best = v;
      int dx = ccx + base_dx[c], dy = ccy + base_dy[c];
      if (dx > ms) dx = ms; else if (dx < -ms) dx = -ms;
      if (dy > ms) dy = ms; else if (dy < -ms) dy = -ms;
      bx = dx; by = dy;
    }
  }
  out_tx[row] = bx;
  out_ty[row] = by;
  out_best[row] = best;
}

// (Retired experiment entries removed.)

// ---- Device blur + fused contrast --------------------------------------
//
// Motion is estimated on box-blurred frames (NOT raw), matching vid.stab.
// - blur_kernel materializes blurred curr+prev (integer round-half-up,
//   reflect101 borders like cv2; may differ from cv2 by +-1 LSB -- negligible
//   for scores, and internal results stay deterministic).
// - sad_kernel is reused unchanged on the blurred buffers.
// - contrast_kernel computes double Michelson contrast per (pair, field) with
//   the exact CPU formula, so selection on device contrasts is bit-identical
//   to CPU selection given identical blurred inputs.
// - SAD runs on ALL fields (no pre-selection); the host selects winners from
//   contrasts afterwards. +25% SAD threads, zero selection passes.

__global__ void blur_kernel(
    const unsigned char* src_all, unsigned char* dst_all,
    int W, int H, int num_frames, int radius) {
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)num_frames * W * H;
  if (gid >= total) return;
  size_t frame = (size_t)W * (size_t)H;
  int p = (int)(gid / frame);
  int rem = (int)(gid % frame);
  int y = rem / W, x = rem % W;
  const unsigned char* src = src_all + (size_t)p * frame;
  int K = 2 * radius + 1;
  int sum = 0;
  for (int dy = -radius; dy <= radius; ++dy) {
    int yy = y + dy;
    if (yy < 0) yy = -yy; else if (yy >= H) yy = 2 * H - yy - 2;  // reflect101
    for (int dx = -radius; dx <= radius; ++dx) {
      int xx = x + dx;
      if (xx < 0) xx = -xx; else if (xx >= W) xx = 2 * W - xx - 2;
      sum += src[yy * W + xx];
    }
  }
  dst_all[gid] = (unsigned char)((sum + K * K / 2) / (K * K));
}

__global__ void contrast_kernel(
    const unsigned char* blur_all,
    const int* fx, const int* fy, const int* fsize,
    double* out,
    int W, int H, int num_pairs, int num_fields) {
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)num_pairs * num_fields;
  if (gid >= total) return;
  int p = (int)(gid / num_fields);
  int f = (int)(gid % num_fields);
  const unsigned char* img = blur_all + (size_t)p * (size_t)W * (size_t)H;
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

// ---- Production entry point: persistent buffers + async transfers -------
//
// - Device buffers persist across calls (grown on demand); no malloc/free
//   per batch. hipMalloc/hipFree are blocking calls.
// - Host buffers are page-locked via hipHostRegister and copied with
//   hipMemcpyAsync on a dedicated stream. Falls back to sync copies if
//   registration fails.
// - Inputs pass as pointers+sizes (no host-side bulk copies).
// - out_stats[3] reports h2d_ms, kernel_ms, d2h_ms (hipEvents).
// NOT thread-safe: buffers and the stream are process-global; the host
// pipeline serializes calls under a process-wide lock.

namespace {
struct HipState {
  hipStream_t stream = nullptr;
  // device buffers + current capacities (bytes)
  unsigned char *raw_c = nullptr, *raw_p = nullptr;
  unsigned char *blur_c = nullptr, *blur_p = nullptr;
  int *fx = nullptr, *fy = nullptr, *fs = nullptr;
  int *pidx = nullptr, *fidx = nullptr, *cx = nullptr, *cy = nullptr;
  int *bdx = nullptr, *bdy = nullptr;
  int *tx = nullptr, *ty = nullptr;
  unsigned int *sad = nullptr, *best = nullptr;
  double *contrast = nullptr;
  size_t cap_frames = 0, cap_rows = 0, cap_cands = 0, cap_fields = 0;
  bool inited = false;
};
HipState hip_state;

bool hip_ensure_stream() {
  if (!hip_state.inited) {
    if (hipStreamCreate(&hip_state.stream) != hipSuccess) return false;
    hip_state.inited = true;
  }
  return true;
}
bool hip_grow_uchar(unsigned char** p, size_t* cap, size_t need) {
  if (need <= *cap) return true;
  if (*p) hipFree(*p);
  if (hipMalloc(p, need) != hipSuccess) { *p = nullptr; *cap = 0; return false; }
  *cap = need;
  return true;
}
bool hip_grow_int(int** p, size_t* cap_elems, size_t need_elems) {
  if (need_elems <= *cap_elems) return true;
  if (*p) hipFree(*p);
  if (hipMalloc(p, need_elems * sizeof(int)) != hipSuccess) { *p = nullptr; *cap_elems = 0; return false; }
  *cap_elems = need_elems;
  return true;
}
bool hip_grow_uint(unsigned int** p, size_t* cap_elems, size_t need_elems) {
  if (need_elems <= *cap_elems) return true;
  if (*p) hipFree(*p);
  if (hipMalloc(p, need_elems * sizeof(unsigned int)) != hipSuccess) { *p = nullptr; *cap_elems = 0; return false; }
  *cap_elems = need_elems;
  return true;
}
bool hip_grow_double(double** p, size_t* cap_elems, size_t need_elems) {
  if (need_elems <= *cap_elems) return true;
  if (*p) hipFree(*p);
  if (hipMalloc(p, need_elems * sizeof(double)) != hipSuccess) { *p = nullptr; *cap_elems = 0; return false; }
  *cap_elems = need_elems;
  return true;
}
}  // namespace

extern "C" int hip_process(
    const void* curr_ptr, const void* prev_ptr, size_t frames_bytes,
    const int* fx, const int* fy, const int* fsize,
    int* out_tx, int* out_ty, unsigned int* out_best, double* out_contrast,
    double* out_stats,
    int W, int H, int ms, int step_coarse, int blur_radius,
    int num_pairs, int num_fields, int host_registered) {
  if (!hip_ensure_stream()) return -200;
  size_t frame = (size_t)W * (size_t)H;
  size_t P = (size_t)num_pairs, F = (size_t)num_fields;
  size_t nr = P * F;
  size_t need_f = P * frame;
  int nc = 1;
  for (int y = -ms; y <= ms; y += step_coarse)
    for (int x = -ms; x <= ms; x += step_coarse) nc++;
  // frame buffers (byte capacities tracked per buffer)
  if (!hip_grow_uchar(&hip_state.raw_c, &hip_state.cap_frames, need_f)) return -201;
  static size_t cap_rawp = 0, cap_blurc = 0, cap_blurp = 0;
  if (!hip_grow_uchar(&hip_state.raw_p, &cap_rawp, need_f)) return -202;
  if (!hip_grow_uchar(&hip_state.blur_c, &cap_blurc, need_f)) return -203;
  if (!hip_grow_uchar(&hip_state.blur_p, &cap_blurp, need_f)) return -204;
  // table + row buffers (grow on demand)
  static size_t cap_tab = 0, cap_row = 0, cap_win = 0, cap_con = 0;
  if (!hip_grow_int(&hip_state.fx, &cap_tab, F)) return -205;
  // fx/fy/fs share the table allocation pattern; grow each
  static size_t cap_fy = 0, cap_fs = 0;
  if (!hip_grow_int(&hip_state.fy, &cap_fy, F)) return -206;
  if (!hip_grow_int(&hip_state.fs, &cap_fs, F)) return -207;
  if (!hip_grow_int(&hip_state.pidx, &cap_row, nr)) return -208;
  static size_t cap_fidx = 0, cap_cx = 0, cap_cy = 0, cap_tx = 0, cap_ty = 0;
  if (!hip_grow_int(&hip_state.fidx, &cap_fidx, nr)) return -209;
  if (!hip_grow_int(&hip_state.cx, &cap_cx, nr)) return -210;
  if (!hip_grow_int(&hip_state.cy, &cap_cy, nr)) return -211;
  if (!hip_grow_int(&hip_state.tx, &cap_tx, nr)) return -212;
  if (!hip_grow_int(&hip_state.ty, &cap_ty, nr)) return -213;
  if (!hip_grow_uint(&hip_state.best, &cap_win, nr)) return -214;
  if (!hip_grow_double(&hip_state.contrast, &cap_con, nr)) return -215;
  static size_t cap_bxy = 0;  // base-lattice buffer (coarse nc is the max)
  if (!hip_grow_int(&hip_state.bdx, &cap_bxy, (size_t)nc)) return -216;
  static size_t cap_bdy = 0;
  if (!hip_grow_int(&hip_state.bdy, &cap_bdy, (size_t)nc)) return -217;
  // SAD matrix sized for coarse nc; refine reuses it (brc <= nc)
  static size_t cap_sad = 0;
  if (!hip_grow_uint(&hip_state.sad, &cap_sad, nr * (size_t)nc)) return -218;

  // host index tables (small, malloc per call is fine)
  int *h_pidx = (int*)malloc(nr * sizeof(int));
  int *h_fidx = (int*)malloc(nr * sizeof(int));
  int *h_bdx = (int*)malloc((size_t)nc * sizeof(int));
  int *h_bdy = (int*)malloc((size_t)nc * sizeof(int));
  if (!h_pidx || !h_fidx || !h_bdx || !h_bdy) return -220;
  for (size_t p = 0; p < P; ++p)
    for (size_t f = 0; f < F; ++f) {
      h_pidx[p * F + f] = (int)p;
      h_fidx[p * F + f] = (int)f;
    }
  int bnc = 0;
  h_bdx[bnc] = 0; h_bdy[bnc] = 0; bnc++;
  for (int y = -ms; y <= ms; y += step_coarse)
    for (int x = -ms; x <= ms; x += step_coarse) {
      if (x == 0 && y == 0) continue;
      h_bdx[bnc] = x; h_bdy[bnc] = y; bnc++;
    }

  hipEvent_t e0, e1, e2, e3;
  hipEventCreate(&e0); hipEventCreate(&e1); hipEventCreate(&e2); hipEventCreate(&e3);
  int rc = -1;
  // If the caller pre-registered (pinned) all host buffers, use async DMA
  // throughout and skip (un)registration. Otherwise register here with
  // sync-copy fallback as before.
  bool reg_in = false, reg_out = false;
  if (host_registered) {
    reg_in = reg_out = true;
  } else {
    reg_in = (hipHostRegister((void*)curr_ptr, frames_bytes, hipHostRegisterDefault) == hipSuccess) &&
             (hipHostRegister((void*)prev_ptr, frames_bytes, hipHostRegisterDefault) == hipSuccess);
    size_t out_w_sz = nr * sizeof(int), out_b_sz = nr * sizeof(unsigned int),
           out_c_sz = nr * sizeof(double);
    reg_out = (hipHostRegister(out_tx, out_w_sz, hipHostRegisterDefault) == hipSuccess) &&
              (hipHostRegister(out_ty, out_w_sz, hipHostRegisterDefault) == hipSuccess) &&
              (hipHostRegister(out_best, out_b_sz, hipHostRegisterDefault) == hipSuccess) &&
              (hipHostRegister(out_contrast, out_c_sz, hipHostRegisterDefault) == hipSuccess);
  }
  hipStream_t st = hip_state.stream;
#define HIPA(dst, src, n) \
  (reg_in ? hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, st) \
          : hipMemcpy(dst, src, n, hipMemcpyHostToDevice))
  hipEventRecord(e0, st);
  if (HIPA(hip_state.raw_c, curr_ptr, P * frame) != hipSuccess) { rc = -230; goto hip_out; }
  if (HIPA(hip_state.raw_p, prev_ptr, P * frame) != hipSuccess) { rc = -231; goto hip_out; }
  if (hipMemcpy(hip_state.fx, fx, F * sizeof(int), hipMemcpyHostToDevice) != hipSuccess) { rc = -232; goto hip_out; }
  if (hipMemcpy(hip_state.fy, fy, F * sizeof(int), hipMemcpyHostToDevice) != hipSuccess) { rc = -233; goto hip_out; }
  if (hipMemcpy(hip_state.fs, fsize, F * sizeof(int), hipMemcpyHostToDevice) != hipSuccess) { rc = -234; goto hip_out; }
  if (hipMemcpy(hip_state.pidx, h_pidx, nr * sizeof(int), hipMemcpyHostToDevice) != hipSuccess) { rc = -235; goto hip_out; }
  if (hipMemcpy(hip_state.fidx, h_fidx, nr * sizeof(int), hipMemcpyHostToDevice) != hipSuccess) { rc = -236; goto hip_out; }
  if (hipMemcpy(hip_state.bdx, h_bdx, (size_t)bnc * sizeof(int), hipMemcpyHostToDevice) != hipSuccess) { rc = -237; goto hip_out; }
  if (hipMemcpy(hip_state.bdy, h_bdy, (size_t)bnc * sizeof(int), hipMemcpyHostToDevice) != hipSuccess) { rc = -238; goto hip_out; }
  hipMemsetAsync(hip_state.cx, 0, nr * sizeof(int), st);
  hipMemsetAsync(hip_state.cy, 0, nr * sizeof(int), st);
  {
    int block = 256;
    long long total = (long long)2 * P * W * H;
    int grid = (int)((total + block - 1) / block);
    hipLaunchKernelGGL(blur_kernel, dim3(grid / 2 + 1), dim3(block), 0, st,
        hip_state.raw_c, hip_state.blur_c, W, H, num_pairs, blur_radius);
    hipLaunchKernelGGL(blur_kernel, dim3(grid / 2 + 1), dim3(block), 0, st,
        hip_state.raw_p, hip_state.blur_p, W, H, num_pairs, blur_radius);
    long long st2 = nr * (long long)bnc;
    int grid2 = (int)((st2 + block - 1) / block);
    hipLaunchKernelGGL(sad_kernel, dim3(grid2), dim3(block), 0, st,
        hip_state.blur_c, hip_state.blur_p, hip_state.fx, hip_state.fy, hip_state.fs, hip_state.pidx, hip_state.fidx, hip_state.cx, hip_state.cy,
        hip_state.bdx, hip_state.bdy, hip_state.sad, W, H, ms, (int)nr, bnc);
    int wgrid = (int)((nr + block - 1) / block);
    hipLaunchKernelGGL(win_kernel, dim3(wgrid), dim3(block), 0, st,
        hip_state.sad, hip_state.cx, hip_state.cy, hip_state.bdx, hip_state.bdy, hip_state.tx, hip_state.ty, hip_state.best, ms, (int)nr, bnc);
    const int sched[2][2] = {{3, 3}, {2, 1}};
    for (int round = 0; round < 2; ++round) {
      int r = sched[round][0], ns = sched[round][1];
      int bcap = 1;
      for (int y = -r; y <= r; y += ns)
        for (int x = -r; x <= r; x += ns) bcap++;
      int *h_rdx = (int*)malloc((size_t)bcap * sizeof(int));
      int *h_rdy = (int*)malloc((size_t)bcap * sizeof(int));
      int brc = 0;
      h_rdx[brc] = 0; h_rdy[brc] = 0; brc++;
      for (int y = -r; y <= r; y += ns)
        for (int x = -r; x <= r; x += ns) {
          if (x == 0 && y == 0) continue;
          h_rdx[brc] = x; h_rdy[brc] = y; brc++;
        }
      hipMemcpyAsync(hip_state.cx, hip_state.tx, nr * sizeof(int), hipMemcpyDeviceToDevice, st);
      hipMemcpyAsync(hip_state.cy, hip_state.ty, nr * sizeof(int), hipMemcpyDeviceToDevice, st);
      hipMemcpy(hip_state.bdx, h_rdx, (size_t)brc * sizeof(int), hipMemcpyHostToDevice);
      hipMemcpy(hip_state.bdy, h_rdy, (size_t)brc * sizeof(int), hipMemcpyHostToDevice);
      long long t3 = nr * (long long)brc;
      int grid3 = (int)((t3 + block - 1) / block);
      hipLaunchKernelGGL(sad_kernel, dim3(grid3), dim3(block), 0, st,
          hip_state.blur_c, hip_state.blur_p, hip_state.fx, hip_state.fy, hip_state.fs, hip_state.pidx, hip_state.fidx, hip_state.cx, hip_state.cy,
          hip_state.bdx, hip_state.bdy, hip_state.sad, W, H, ms, (int)nr, brc);
      hipLaunchKernelGGL(win_kernel, dim3(wgrid), dim3(block), 0, st,
          hip_state.sad, hip_state.cx, hip_state.cy, hip_state.bdx, hip_state.bdy, hip_state.tx, hip_state.ty, hip_state.best, ms, (int)nr, brc);
      free(h_rdx); free(h_rdy);
    }
    hipLaunchKernelGGL(contrast_kernel, dim3(wgrid), dim3(block), 0, st,
        hip_state.blur_c, hip_state.fx, hip_state.fy, hip_state.fs, hip_state.contrast, W, H, num_pairs, num_fields);
  }
  hipEventRecord(e1, st);
#define HIPD(dst, src, n) \
  (reg_out ? hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToHost, st) \
           : hipMemcpy(dst, src, n, hipMemcpyDeviceToHost))
  if (HIPD(out_tx, hip_state.tx, nr * sizeof(int)) != hipSuccess) { rc = -240; goto hip_out; }
  if (HIPD(out_ty, hip_state.ty, nr * sizeof(int)) != hipSuccess) { rc = -241; goto hip_out; }
  if (HIPD(out_best, hip_state.best, nr * sizeof(unsigned int)) != hipSuccess) { rc = -242; goto hip_out; }
  if (HIPD(out_contrast, hip_state.contrast, nr * sizeof(double)) != hipSuccess) { rc = -243; goto hip_out; }
  hipEventRecord(e2, st);
  hipEventSynchronize(e2);
  {
    // e0->e1 covers uploads + all kernels (queued in order); e1->e2 the
    // downloads. Fine-grained kernel timing would need per-launch events.
    float up_comp = 0, down = 0;
    hipEventElapsedTime(&up_comp, e0, e1);
    hipEventElapsedTime(&down, e1, e2);
    out_stats[0] = (double)up_comp;
    out_stats[1] = (double)down;
    out_stats[2] = (double)(reg_in && reg_out ? 1.0 : 0.0);  // async path taken
  }
  rc = 0;
hip_out:
  if (!host_registered) {
    if (reg_in) {
      hipHostUnregister((void*)curr_ptr);
      hipHostUnregister((void*)prev_ptr);
    }
    if (reg_out) {
      hipHostUnregister(out_tx);
      hipHostUnregister(out_ty);
      hipHostUnregister(out_best);
      hipHostUnregister(out_contrast);
    }
  }
  hipEventDestroy(e0); hipEventDestroy(e1); hipEventDestroy(e2); hipEventDestroy(e3);
  free(h_pidx); free(h_fidx); free(h_bdx); free(h_bdy);
  return rc;
}
#undef HIPA
#undef HIPD
