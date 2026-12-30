// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// handoff.cu: producer / consumer handoff between warps of one CTA on sm_120: named barrier (bar.arrive / bar.sync with
// an ID) against mbarrier (arrive + try_wait.parity loop). Side A signals, then waits for B; side B waits, then signals.
//   group 1: one warp per side        group 4: four warps per side
//   named:    barriers 1 (A->B) and 2 (B->A), count = threads of both sides
//   mb-warp:  mbarrier, lane 0 of each signalling warp arrives after __syncwarp (count = warps per side)
//   mb-thr:   mbarrier, every signalling thread arrives (count = threads per side)
// Background: none, or 8 warps running mma.sync FP8 with f16 accumulators (4 cycles per MMA per SM) until side A ends.
// One handoff = half a round trip. Also: cost of one slot of a TMA ring with a trivial consumer (wait, read one word,
// fence, release, refill), which bounds how small a copy per handoff can be.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o handoff handoff.cu
#include "micro.cuh"
constexpr int WARM = 64, ROUNDS = 2048;

__global__ void __launch_bounds__(512, 1) k_handoff(long long* out, int method, int side, int bg, const uint32_t* src) {
  __shared__ uint64_t mb[2];
  __shared__ volatile int stop;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) { const int n = method == 1 ? side : side * 32; mbar_init(&mb[0], n); mbar_init(&mb[1], n); stop = 0; fence_barrier_init(); }
  __syncthreads();
  const bool A = warp < side, B = warp >= 4 && warp < 4 + side;
  if (warp >= 8 && bg) {
    uint32_t a[4][4], b[4][2], c[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int r = 0; r < 4; ++r) { a[j][r] = src[threadIdx.x * 24 + j * 6 + r]; c[j][r] = 0; }
      b[j][0] = src[threadIdx.x * 24 + j * 6 + 4]; b[j][1] = src[threadIdx.x * 24 + j * 6 + 5];
    }
    long long n = 0; const long long t0 = clock64();
    while (!stop) {
#pragma unroll
      for (int u = 0; u < 8; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_op<E4M3_ACC16>(c[j], a[j], b[j]);
      n += 32;
    }
    uint32_t x = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) x ^= c[j][0] ^ c[j][1];
    const long long t1 = clock64();
    if (x == 0x12345678u) out[9] = x;
    if (threadIdx.x == 256) { out[1] = t1 - t0; out[2] = n * 8; }
  } else if (A || B) {
    uint32_t pa = 0, pb = 0; long long t0 = 0;
    auto sig = [&](uint64_t* m) { if (method == 1) { __syncwarp(); if (lane == 0) mbar_arrive(m); } else mbar_arrive(m); };
    for (int r = 0; r < WARM + ROUNDS; ++r) {
      if (r == WARM) { __syncwarp(); t0 = clock64(); }
      if (A) {
        if (method == 0) { named_bar_arrive(1, side * 64); named_bar_sync(2, side * 64); }
        else { sig(&mb[0]); mbar_wait(&mb[1], pb); pb ^= 1; }
      } else {
        if (method == 0) { named_bar_sync(1, side * 64); named_bar_arrive(2, side * 64); }
        else { mbar_wait(&mb[0], pa); pa ^= 1; sig(&mb[1]); }
      }
    }
    __syncwarp();
    if (threadIdx.x == 0) { out[0] = clock64() - t0; stop = 1; }
  }
  __syncthreads();
}

// TMA ring: warp 4 issues, warps 0-3 consume. RD: 0 nothing, 1 one 16-byte load per thread, 2 the whole slot.
// FENCE 0 only shows the fence's cost: without it the reads may race with the refill.
template <int RD, bool FENCE>
__global__ void __launch_bounds__(160, 1) k_ring(const uint8_t* src, uint32_t slot, int slots, int n, uint32_t wrap, long long* out, uint32_t* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t *full = (uint64_t*)(sm + slot * slots), *empty = full + slots;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) { for (int s = 0; s < slots; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); } fence_barrier_init(); }
  __syncthreads();
  const long long t0 = clock64();
  uint32_t acc = 0, ph = 0; int s = 0;
  if (warp == 4) {
    uint32_t off = 0;
    for (int j = 0; j < n; ++j) {
      if (j >= slots) mbar_wait(&empty[s], ph ^ 1);
      if (elect_one()) { mbar_arrive_expect_tx(&full[s], slot); bulk_g2s(sm + s * slot, src + off, slot, &full[s]); }
      __syncwarp();
      off += slot; if (off >= wrap) off = 0;
      if (++s == slots) { s = 0; ph ^= 1; }
    }
  } else {
    const uint32_t base = smem_u32(sm);
    for (int j = 0; j < n; ++j) {
      mbar_wait(&full[s], ph);
      if (RD) {
        const uint32_t lim = RD == 2 ? slot : 2048;
#pragma unroll 1
        for (uint32_t o = threadIdx.x * 16; o < lim; o += 2048) {
          uint32_t r[4];
          asm volatile("ld.volatile.shared.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(base + s * slot + (o & (slot - 1))) : "memory");
          acc ^= r[0] ^ r[1] ^ r[2] ^ r[3];
        }
      }
      if (FENCE) fence_proxy_async_smem();
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
      if (++s == slots) { s = 0; ph ^= 1; }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) out[0] = clock64() - t0;
  if (acc == 0x12345678u) sink[0] = acc;
}
// One copy at a time: expect_tx + bulk copy, then the issuing warp waits. Latency from issue to the wait's return.
__global__ void k_tma_latency(const uint8_t* src, uint32_t bytes, int n, uint32_t wrap, long long* out) {
  __shared__ __align__(1024) uint8_t sm[16384];
  __shared__ uint64_t bar;
  if (threadIdx.x == 0) { mbar_init(&bar, 1); fence_barrier_init(); }
  __syncwarp();
  uint32_t off = 0;
  const long long t0 = clock64();
  for (int i = 0; i < n; ++i) {
    if (threadIdx.x == 0) { mbar_arrive_expect_tx(&bar, bytes); bulk_g2s(sm, src + off, bytes, &bar); }
    mbar_wait(&bar, i & 1);
    off += 16384; if (off >= wrap) off = 0;
  }
  if (threadIdx.x == 0) out[0] = clock64() - t0;
}
static long long* d; static uint32_t *sink, *src;
template <int RD, bool F> double ring(uint32_t slot, int slots) {
  const int n = 2048, sm = slot * slots + 16 * slots; std::vector<double> v; long long h;
  CK(cudaFuncSetAttribute(k_ring<RD, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  for (int r = 0; r < 7; ++r) { k_ring<RD, F><<<1, 160, sm>>>((uint8_t*)src, slot, slots, n, 1 << 20, d, sink); CK(cudaGetLastError()); CK(cudaMemcpy(&h, d, 8, cudaMemcpyDeviceToHost)); v.push_back((double)h / n); }
  return stat_of(v).med;
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("handoff");
  CK(cudaMalloc(&d, 128)); CK(cudaMalloc(&sink, 64)); CK(cudaMalloc(&src, 1 << 20)); CK(cudaMemset(src, 0x3c, 1 << 20));
  const char* mn[3] = {"named barrier", "mbarrier, 1 arrive per warp", "mbarrier, 1 arrive per thread"};
  for (int bg : {0, 1}) for (int side : {1, 4}) for (int m = 0; m < 3; ++m) {
    std::vector<double> v, q; long long h[3];
    for (int r = 0; r < 7; ++r) {
      k_handoff<<<1, 512>>>(d, m, side, bg, src); CK(cudaGetLastError()); CK(cudaMemcpy(h, d, 24, cudaMemcpyDeviceToHost));
      v.push_back(h[0] / (2.0 * ROUNDS)); if (bg) q.push_back((double)h[1] / h[2]);
    }
    printf("handoff %d warp%s per side, %-29s %s: %6.1f cycles [%.1f-%.1f]", side, side > 1 ? "s" : " ", mn[m], bg ? "beside MMA" : "alone     ", stat_of(v).med, stat_of(v).lo, stat_of(v).hi);
    if (bg) printf(" | background %.2f cycles per MMA", stat_of(q).med);
    printf("\n");
  }
  uint8_t* big; CK(cudaMalloc(&big, 1ull << 30)); CK(cudaMemset(big, 1, 1ull << 30));
  for (uint32_t bytes : {16u, 128u, 1024u, 4096u, 16384u}) {
    double t[2]; long long h;
    for (int dram : {0, 1}) { std::vector<double> v; for (int r = 0; r < 7; ++r) { if (dram) CK(cudaMemset(big + (512u << 20), r, 512u << 20)); k_tma_latency<<<1, 32>>>(dram ? big : (uint8_t*)src, bytes, 2048, dram ? 256u << 20 : 1u << 20, d); CK(cudaGetLastError()); CK(cudaMemcpy(&h, d, 8, cudaMemcpyDeviceToHost)); if (r) v.push_back(h / 2048.0); } t[dram] = stat_of(v).med; }
    printf("bulk copy of %5u B, one at a time, issue to wait: %5.0f cycles from L2, %5.0f from DRAM\n", bytes, t[0], t[1]);
  }
  printf("ring: cycles per slot, L2-resident source, 4 consumer warps\n");
  for (int slots : {2, 4, 8, 16}) for (uint32_t slot : {1024u, 2048u, 4096u, 8192u, 16384u}) {
    if (slot * slots > 98304) continue;
    const double none = ring<0, true>(slot, slots), nof = ring<1, false>(slot, slots), one = ring<1, true>(slot, slots), all = ring<2, true>(slot, slots);
    printf("ring %5u B x %2d: consumers read nothing %5.0f | 16 B per thread %5.0f (without the fence %5.0f) | whole slot %5.0f = %5.1f B/clk\n", slot, slots, none, one, nof, all, slot / all);
  }
  return 0;
}
