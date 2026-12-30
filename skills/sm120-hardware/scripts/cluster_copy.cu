// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cluster_copy.cu: latency of one copy whose destination is shared memory of a cluster CTA on sm_120, and how the waiting
// thread learns of its completion. Cluster of 2; CTA 0 issues, the destination CTA waits.
//   path  g2own: cp.async.bulk global -> own shared::cta      g2clu: the same copy written as shared::cluster (own address)
//         s2own: shared::cta -> shared::cluster, own address  s2nbr: shared::cta -> the neighbor's shared memory
//         g2nbr: global -> the neighbor's shared memory (unicast)   mcast: global -> both CTAs (.multicast::cluster)    stasync: st.async of 4 bytes to the neighbor
//   (a round = the copy plus an acknowledging remote arrive and its wait)
//   wait  try:   mbarrier.try_wait.parity with the default suspend time   try-short: suspend time 32 cycles
//         test:  mbarrier.test_wait.parity polling
// One copy at a time, `bytes` each; cycles per copy seen by the destination CTA (it echoes with a remote arrive).
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o cluster_copy cluster_copy.cu
#include "micro.cuh"
DEVI uint32_t mapa(uint32_t a, uint32_t cta) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(cta)); return r; }
DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
enum { G2OWN = 0, G2CLU, S2OWN, S2NBR, MCAST, STASYNC, G2NBR, PATHS };
static const char* const kP[PATHS] = {"g2own", "g2clu", "s2own", "s2nbr", "mcast", "stasync", "g2nbr"};
enum { TRY = 0, TRYSHORT, TEST, WAITS };
static const char* const kW[WAITS] = {"try_wait", "try_wait 32 cycles", "test_wait"};
template <int W> DEVI void wait(uint32_t bar, uint32_t ph) {
  if (W == TRY) asm volatile("{ .reg .pred p; L_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra L_%=; }" ::"r"(bar), "r"(ph) : "memory");
  if (W == TRYSHORT) asm volatile("{ .reg .pred p; L_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 32; @!p bra L_%=; }" ::"r"(bar), "r"(ph) : "memory");
  if (W == TEST) asm volatile("{ .reg .pred p; L_%=: mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra L_%=; }" ::"r"(bar), "r"(ph) : "memory");
}
template <int P, int W>
__global__ void k_copy1(const uint8_t* src, uint32_t bytes, int n, long long* out, uint32_t* errs) {
  __shared__ __align__(1024) uint8_t sm[32768];
  __shared__ uint64_t bars[2];  // full (this CTA's data), ack (CTA 0 only)
  const uint32_t rank = cluster_rank(), me = smem_u32(sm), fb = smem_u32(&bars[0]), ab = smem_u32(&bars[1]);
  const int dstrank = P == S2NBR || P == STASYNC || P == G2NBR ? 1 : 0, ndst = P == MCAST ? 2 : 1;
  for (int i = threadIdx.x; i < 4096; i += 32) { ((uint32_t*)sm)[i] = 0; ((uint32_t*)sm)[4096 + i] = 0xA5A50000u + i; }
  if (threadIdx.x == 0) { mbar_init(&bars[0], 1); mbar_init(&bars[1], ndst); fence_barrier_init(); }
  fence_proxy_async_smem();
  cluster_sync();
  const long long t0 = clock64();
  if (threadIdx.x == 0) {
    const uint32_t d = mapa(me, dstrank), b = mapa(fb, dstrank), ack = mapa(ab, 0);
    for (int i = 0; i < n; ++i) {
      if (rank == dstrank || P == MCAST) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(fb), "r"(P == STASYNC ? 4 : bytes) : "memory");
      if (rank == 0) {
        if (P == G2OWN) asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(me), "l"(src), "r"(bytes), "r"(fb) : "memory");
        if (P == G2CLU || P == G2NBR) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(d), "l"(src), "r"(bytes), "r"(b) : "memory");
        if (P == S2OWN || P == S2NBR) asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(d), "r"(me + 16384), "r"(bytes), "r"(b) : "memory");
        if (P == MCAST) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;" ::"r"(me), "l"(src), "r"(bytes), "r"(fb), "h"((uint16_t)3) : "memory");
        if (P == STASYNC) asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(d), "r"(0xA5A50000u), "r"(b) : "memory");
      }
      if (rank == dstrank || P == MCAST) { wait<W>(fb, i & 1); asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(ack) : "memory"); }
      if (rank == 0) wait<W>(ab, i & 1);
    }
    const long long t1 = clock64();
    if (rank == 0) out[0] = t1 - t0;
    if (rank == dstrank || P == MCAST) {
      const uint32_t words = P == STASYNC ? 1 : bytes / 4; uint32_t bad = 0;
      for (uint32_t i = 0; i < words; ++i) bad += ((volatile uint32_t*)sm)[i] != ((P == G2OWN || P == G2CLU || P == G2NBR || P == MCAST) ? i : 0xA5A50000u + i);
      if (bad) atomicAdd(errs, bad);
    }
  }
  __syncthreads();
  cluster_sync();
}
__global__ void k_iota(uint32_t* p, int n) { for (int i = threadIdx.x; i < n; i += blockDim.x) p[i] = i; }
static long long* d_o; static uint32_t *d_e, *d_src;
template <int P, int W> void one(uint32_t bytes) {
  std::vector<double> v; long long h; uint32_t e; const int n = P == G2OWN ? 512 : 64;
  CK(cudaMemset(d_e, 0, 4));
  for (int r = 0; r < 5; ++r) {
    cudaLaunchConfig_t c = {}; c.gridDim = dim3(2); c.blockDim = dim3(32);
    cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributeClusterDimension; a[0].val.clusterDim.x = 2; a[0].val.clusterDim.y = a[0].val.clusterDim.z = 1; c.attrs = a; c.numAttrs = 1;
    CK(cudaLaunchKernelEx(&c, k_copy1<P, W>, (const uint8_t*)d_src, bytes, n, d_o, d_e)); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&h, d_o, 8, cudaMemcpyDeviceToHost)); if (r) v.push_back((double)h / n);
  }
  CK(cudaMemcpy(&e, d_e, 4, cudaMemcpyDeviceToHost));
  printf(" %s %8.0f%s |", kW[W], stat_of(v).med, e ? " WRONG DATA" : "");
}
template <int P> void path() {
  for (uint32_t bytes : {16u, 1024u, 16384u}) { if (P == STASYNC && bytes != 16) continue; printf("%-7s %5u B: cycles per copy |", kP[P], P == STASYNC ? 4 : bytes); one<P, TRY>(bytes); one<P, TRYSHORT>(bytes); one<P, TEST>(bytes); printf("\n"); fflush(stdout); }
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("cluster_copy");
  CK(cudaMalloc(&d_o, 64)); CK(cudaMalloc(&d_e, 4)); CK(cudaMalloc(&d_src, 1 << 20)); k_iota<<<1, 1024>>>(d_src, 1 << 18);
  path<G2OWN>(); path<G2CLU>(); path<G2NBR>(); path<S2OWN>(); path<S2NBR>(); path<MCAST>(); path<STASYNC>();
  printf("SM clock %.0f MHz\n", measure_mhz());
  return 0;
}
