// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// stage_release.cu: may a TMA-filled shared-memory stage be released right after its last ldmatrix was issued?
// One producer warp refills a ring of SLOTS stages by bulk copy; consumer warps read each stage with ldmatrix.x4 into
// registers, release it (mbarrier arrive), and only then use the registers, as a GEMM main loop with register double
// buffering does. Word w of tile t holds fmix(t) + w, so a stage overwritten too early shows as words of tile t + SLOTS.
// The checks depend on a zero read after the release; without that ptxas may use the registers above the arrive, which
// makes it wait for the loads and hides the race (seen with syncwarp).
//   release  EARLY:    positive control: the release comes before the loads; the test must report stale words
//            bare:     arrive directly after the loads were issued (every consumer thread arrives)
//            syncwarp: __syncwarp(), then lane 0 arrives (one arrive per warp), no fence
//            named:    a named barrier over the consumer warps, then every thread arrives, no fence (CUTLASS 4.9 main loops)
//            producer: as bare, but the producer runs fence.proxy.async.shared::cta after its wait for the empty stage
//            fence:    fence.proxy.async.shared::cta in every reading thread, __syncwarp(), lane 0 arrives
//            rel-cta:  fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster in every reading thread, which then arrives
//            read:     fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster (PTX 9.4, CUDA 13.4) in every
//                      reading thread, which then arrives. ptxas 13.4 and 13.5 make it a NOP that waits for all scoreboards, but a
//                      stage load has none if a later shared-memory load covers it, as the zero read after the release does here
//            read-own: the same, but the zero comes from global memory, so the stage loads keep a scoreboard of their own
//            pair:     as read, and the producer runs fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster
//                      after its wait for the empty stage (FlashInfer #11055). ptxas 13.5 makes that acquire a NOP as well
//   rows     16:  linear 16-byte rows (no bank conflict); 128: linear 128-byte rows (8-way conflict, 8 passes per ldmatrix)
//   noise    0 or N other warps of the CTA stream ldmatrix (same row layout) to keep the shared-memory port busy; a second stream can add load
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o stage_release stage_release.cu
//        (read and read-own are compiled in from CUDA 13.4; -DREAD_FENCE=1 forces them)
// Usage: ./stage_release [seconds per variant, default 2] [0 | 1: half of the variants]
#include "micro.cuh"
#include <chrono>
#ifndef READ_FENCE
#define READ_FENCE (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#endif
enum { EARLY = 0, BARE, SYNCWARP, NAMED, PRODUCER, FENCE, RELCTA, READ, READOWN, PAIR, RELEASES };
static const char* const kR[RELEASES] = {"EARLY", "bare", "syncwarp", "named", "producer", "fence", "rel-cta", "read", "read-own", "pair"};
constexpr int CONS = 4, STAGE = 8192;   // consumer warps; bytes per stage (each consumer warp reads 2 KB: 4 x ldmatrix.x4)
__host__ __device__ __forceinline__ uint32_t fmix(uint32_t h) { h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; return (h ^ (h >> 16)) & 0xFFFFE000u; }

template <int REL, int SLOTS, int NOISE, int ROWS>
__global__ void __launch_bounds__((CONS + 1 + NOISE) * 32, 1) k_litmus(const uint8_t* src, uint32_t tiles, uint32_t laps, unsigned long long* res) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t *full = (uint64_t*)(sm + STAGE * SLOTS), *empty = full + SLOTS;
  volatile uint32_t* stop = (volatile uint32_t*)(empty + SLOTS);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) { for (int s = 0; s < SLOTS; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], REL == SYNCWARP || REL == FENCE ? CONS : CONS * 32); } stop[0] = stop[1] = 0; fence_barrier_init(); }
  __syncthreads();
  const uint32_t n = tiles * laps, base = smem_u32(sm);
  if (warp == CONS) {                                    // producer
    uint32_t t = 0, ph = 0; int s = 0;
    for (uint32_t j = 0; j < n; ++j) {
      if (j >= (uint32_t)SLOTS) {
        mbar_wait(&empty[s], ph ^ 1);
        if (REL == PRODUCER) fence_proxy_async_smem();
        if (REL == PAIR) asm volatile("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
      }
      if (lane == 0) { mbar_arrive_expect_tx(&full[s], STAGE); bulk_g2s(sm + s * STAGE, src + (size_t)t * STAGE, STAGE, &full[s]); }
      if (++t == tiles) t = 0;
      if (++s == SLOTS) { s = 0; ph ^= 1; }
    }
  } else if (warp < CONS) {
    uint32_t t = 0, ph = 0; unsigned long long stale = 0, other = 0; int s = 0;
    for (uint32_t j = 0; j < n; ++j) {
      mbar_wait(&full[s], ph);
      const uint32_t a = base + s * STAGE;
      // byte offset in the stage of 16-byte row i of load k of this warp
      auto off = [&](uint32_t k, uint32_t i) { const uint32_t l = warp * 4 + k; return ROWS == 16 ? l * 512 + i * 16 : ((l >> 1) * 8 + (i & 7)) * 128 + ((l & 1) * 4 + (i >> 3)) * 16; };
      if (REL == EARLY) mbar_arrive(&empty[s]);
      uint32_t r[4][4];
#pragma unroll
      for (int k = 0; k < 4; ++k) ldm_x4(a + off(k, lane), r[k]);
      if (REL == FENCE) fence_proxy_async_smem();
      if (REL == RELCTA) asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;" ::: "memory");
#if READ_FENCE
      if (REL == READ || REL == READOWN || REL == PAIR) asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;" ::: "memory");
#endif
      if (REL == NAMED) asm volatile("bar.sync 1, %0;" ::"r"(CONS * 32) : "memory");
      if (REL == SYNCWARP || REL == FENCE) { __syncwarp(); if (lane == 0) mbar_arrive(&empty[s]); }
      else if (REL != EARLY) mbar_arrive(&empty[s]);
      uint32_t zero;                                       // always 0, read after the release
      if (REL == READOWN) asm volatile("ld.volatile.global.b32 %0, [%1];" : "=r"(zero) : "l"(res + 3) : "memory");
      else asm volatile("ld.volatile.shared.b32 %0, [%1];" : "=r"(zero) : "r"(smem_u32((const void*)stop) + 4) : "memory");
      // use the registers after the release: register q of lane L is word (lane & 3) of row (q * 8 + lane / 4)
      const uint32_t want = fmix(t), nt = t + SLOTS >= tiles ? t + SLOTS - tiles : t + SLOTS, next = fmix(nt);
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint32_t w = off(k, q * 8 + (lane >> 2)) / 4 + (lane & 3);
          const uint32_t v = r[k][q] ^ zero;   // the dependency keeps ptxas from using the registers above the release
          if (v != want + w) { if (v == next + w) ++stale; else ++other; }
        }
      if (++t == tiles) t = 0;
      if (++s == SLOTS) { s = 0; ph ^= 1; }
    }
    if (stale) atomicAdd(&res[0], stale);
    if (other) atomicAdd(&res[1], other);
    __syncwarp();
    if (lane == 0) atomicAdd((uint32_t*)stop, 1);
  } else {                                               // noise: keep the shared-memory port busy
    uint32_t acc = 0;
    while (*stop < CONS)
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        uint32_t r[4];
        if (ROWS == 16) ldm_x4(base + ((threadIdx.x * 16 + u * 512) & (STAGE * SLOTS - 1)), r);
        else ldm_x4(base + ((((warp + u) * 8 + (lane & 7)) * 128 + (lane >> 3) * 16) & (STAGE * SLOTS - 1)), r);
        acc ^= r[0] ^ r[3];
      }
    if (acc == 0x12345678u) res[2] = acc;
  }
}
__global__ void k_fillt(uint32_t* p, uint32_t tiles) { for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)tiles * STAGE / 4; i += (size_t)gridDim.x * blockDim.x) p[i] = fmix(i / (STAGE / 4)) + (uint32_t)(i % (STAGE / 4)); }
// second stream: FFMA + global reads on every SM
__global__ void k_load(float* p, size_t n, int iters) {
  float a = threadIdx.x; size_t i = (blockIdx.x * 7919ull + threadIdx.x * 13ull) % n;
  for (int k = 0; k < iters; ++k) { a = fmaf(a, 1.0001f, p[i]); i += 4099; if (i >= n) i -= n; }
  if (a == 1.2345f) p[0] = a;
}
static uint32_t* d_src; static unsigned long long* d_res; static float* d_big; static int nsm; static double secs = 2;
template <int REL, int SLOTS, int NOISE, int ROWS> void go(bool second) {
  const uint32_t tiles = 1021, laps = 64; const int sm = STAGE * SLOTS + 16 * SLOTS + 16;
  auto k = k_litmus<REL, SLOTS, NOISE, ROWS>; CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm)); CK(cudaMemset(d_res, 0, 32));
  cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2));
  size_t launches = 0; const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
    if (second) k_load<<<nsm * 2, 256, 0, s2>>>(d_big, (256u << 20) / 4, 2000);
    k<<<nsm, (CONS + 1 + NOISE) * 32, sm, s1>>>((const uint8_t*)d_src, tiles, laps, d_res); CK(cudaGetLastError()); CK(cudaStreamSynchronize(s1)); ++launches;
  }
  CK(cudaDeviceSynchronize()); unsigned long long h[2]; CK(cudaMemcpy(h, d_res, 16, cudaMemcpyDeviceToHost));
  const double stages = (double)launches * nsm * tiles * laps;
  printf("release %-8s rows %3d, stages %d x %d B, %2d noise warps, second stream %-3s: %11llu words of the next lap, %llu other wrong words in %.2e stage reads (%zu launches)\n", kR[REL], ROWS, SLOTS, STAGE, NOISE, second ? "yes" : "no", h[0], h[1], stages * CONS, launches);
  fflush(stdout); CK(cudaStreamDestroy(s1)); CK(cudaStreamDestroy(s2));
}
int main(int argc, char** argv) {
  if (argc > 1) secs = atof(argv[1]);
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  nsm = print_env("stage_release");
  CK(cudaMalloc(&d_src, (size_t)1021 * STAGE)); CK(cudaMalloc(&d_res, 32)); CK(cudaMalloc(&d_big, 256u << 20)); CK(cudaMemset(d_big, 0, 256u << 20));
  k_fillt<<<nsm, 512>>>(d_src, 1021); CK(cudaDeviceSynchronize());
  const int part = argc > 2 ? atoi(argv[2]) : -1;   // split over GPUs: 0, 1, or everything
  if (part != 1) {
    go<EARLY, 2, 0, 16>(false); go<EARLY, 2, 11, 128>(false);
    go<BARE, 2, 11, 16>(true); go<BARE, 2, 0, 128>(false); go<BARE, 2, 11, 128>(false); go<BARE, 2, 11, 128>(true); go<BARE, 4, 11, 128>(true);
    go<SYNCWARP, 2, 0, 128>(false); go<SYNCWARP, 2, 11, 128>(false); go<SYNCWARP, 2, 11, 128>(true);
    go<NAMED, 2, 0, 128>(false); go<NAMED, 2, 11, 128>(false); go<NAMED, 2, 11, 128>(true);
  }
  if (part != 0) {
    go<PRODUCER, 2, 0, 128>(false); go<PRODUCER, 2, 11, 128>(false); go<PRODUCER, 2, 11, 128>(true);
    go<FENCE, 2, 0, 128>(false); go<FENCE, 2, 11, 128>(false); go<FENCE, 2, 11, 128>(true);
    go<RELCTA, 2, 0, 128>(false); go<RELCTA, 2, 11, 128>(false); go<RELCTA, 2, 11, 128>(true);
#if READ_FENCE
    go<READ, 2, 0, 128>(false); go<READ, 2, 11, 128>(false); go<READ, 2, 11, 128>(true);
    go<READOWN, 2, 0, 128>(false); go<READOWN, 2, 11, 128>(false); go<READOWN, 2, 11, 128>(true);
    go<PAIR, 2, 0, 128>(false); go<PAIR, 2, 11, 128>(false); go<PAIR, 2, 11, 128>(true);
#endif
  }
  return 0;
}
