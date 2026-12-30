// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cluster.cu: thread block clusters and distributed shared memory (DSMEM) on sm_120.
//   occ:   cudaOccupancyMaxActiveClusters by cluster size and shared memory per CTA
//   place: %smid of every CTA of a cluster grid that keeps all CTAs resident: CTAs of a cluster per SM, SMs used
//   dsmem: a CTA reads / receives the shared memory of its neighbor: ld.shared through mapa (latency, 8 warps bandwidth),
//          cp.async.bulk shared::cta -> shared::cluster (4 KB pieces); compared with the CTA's own shared memory
//   mcast: a stream of 16 KB bulk copies (1 GiB; 8 tiles per cluster for multicast): every CTA loads its own copy of the same bytes, or CTA 0 of the cluster
//          multicasts it to all; delivered bytes per second and SM
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o cluster cluster.cu
#include "micro.cuh"
#include <set>

DEVI uint32_t mapa(uint32_t a, uint32_t cta) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(cta)); return r; }
DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI uint32_t cluster_size() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_nctaid.x;" : "=r"(r)); return r; }
DEVI void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }

__global__ void __launch_bounds__(256, 1) k_place(int* sm_of, long long spin) {
  extern __shared__ char sp_[]; sp_[0] = 0;
  cluster_sync();
  const long long c0 = clock64(); while (clock64() - c0 < spin) {}
  if (threadIdx.x == 0) sm_of[blockIdx.x] = smid();
}

// mode 0: own shared memory; 1: neighbor's through mapa. chase: pointer chain (latency); else 8 warps of LDS.128.
template <bool REMOTE, bool CHASE>
__global__ void __launch_bounds__(256, 1) k_lds(long long* out, uint32_t* sink, int n) {
  extern __shared__ __align__(1024) uint32_t sl_[]; uint32_t* s = sl_;
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) s[i] = CHASE ? (uint32_t)((i * 4 + 68) & 32764) : i;
  cluster_sync();
  const uint32_t me = smem_u32(s), base = REMOTE ? mapa(me, (cluster_rank() + 1) % cluster_size()) : me;
  uint32_t x = 0, acc = 0;
  const long long t0 = clock64();
  if (CHASE) {
    if (threadIdx.x == 0) {
#pragma unroll 1
      for (int i = 0; i < n; ++i) { if (REMOTE) asm volatile("ld.volatile.shared::cluster.b32 %0,[%1];" : "=r"(x) : "r"(base + x) : "memory"); else asm volatile("ld.volatile.shared.b32 %0,[%1];" : "=r"(x) : "r"(base + x) : "memory"); }
    }
  } else {
#pragma unroll 1
    for (int i = 0; i < n; ++i)
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        uint32_t r[4]; const uint32_t a = base + ((threadIdx.x * 16 + u * 4096) & 32767);
        if (REMOTE) asm volatile("ld.volatile.shared::cluster.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
        else asm volatile("ld.volatile.shared.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
        acc ^= r[0] ^ r[1]; acc ^= r[2] ^ r[3];
      }
  }
  acc ^= x;
  if (acc == 0x12345678u) sink[0] = acc;
  __syncthreads();
  const long long t1 = clock64();
  cluster_sync();
  if (threadIdx.x == 0) { out[2 * blockIdx.x] = t1 - t0; out[2 * blockIdx.x + 1] = smid(); }
}
// Bulk copies of 4 KB from own shared memory into the neighbor's (or own), 8 in flight, n rounds.
template <bool REMOTE>
__global__ void __launch_bounds__(256, 1) k_bulk(long long* out, uint32_t* errs, int n) {
  extern __shared__ __align__(1024) uint8_t sb_[]; uint8_t* s = sb_;  // 32 KB source | 32 KB destination | barrier
  uint32_t *src = (uint32_t*)s, *dst = src + 8192; uint64_t* bar = (uint64_t*)(dst + 8192);
  const uint32_t rank = cluster_rank(), size = cluster_size(), to = REMOTE ? (rank + 1) % size : rank, from = REMOTE ? (rank + size - 1) % size : rank;
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) { src[i] = i * 2654435761u + rank * 97 + blockIdx.x; dst[i] = 0; }
  if (threadIdx.x == 0) { mbar_init(bar, 1); fence_barrier_init(); }
  fence_proxy_async_smem();
  cluster_sync();
  const long long t0 = clock64();
  if (threadIdx.x == 0) {
    const uint32_t d = REMOTE ? mapa(smem_u32(dst), to) : smem_u32(dst), b = REMOTE ? mapa(smem_u32(bar), to) : smem_u32(bar);
    for (int i = 0; i < n; ++i) {
      mbar_arrive_expect_tx(bar, 32768);
#pragma unroll
      for (int u = 0; u < 8; ++u)
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], 4096, [%2];" ::"r"(d + u * 4096), "r"(smem_u32(s) + u * 4096), "r"(b) : "memory");
      mbar_wait(bar, i & 1);
    }
  }
  __syncthreads();
  const long long t1 = clock64();
  uint32_t bad = 0; const uint32_t fb = REMOTE ? (blockIdx.x - rank + from) : blockIdx.x;
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) bad += dst[i] != i * 2654435761u + from * 97 + fb;
  if (bad) atomicAdd(errs, bad);
  cluster_sync();
  if (threadIdx.x == 0) { out[2 * blockIdx.x] = t1 - t0; out[2 * blockIdx.x + 1] = smid(); }
}
// 16 KB tiles of a stream; MC: rank 0 multicasts to the cluster, else every CTA loads the same tiles itself.
template <bool MC>
__global__ void __launch_bounds__(256, 1) k_mcast(const uint8_t* src, size_t bytes, unsigned long long* tm, uint32_t* errs) {
  extern __shared__ __align__(1024) uint8_t sm_[]; uint8_t* s = sm_;
  constexpr uint32_t SLOT = 16384; constexpr int SLOTS = 4;
  uint64_t *full = (uint64_t*)(s + SLOT * SLOTS), *empty = full + SLOTS;
  const uint32_t rank = cluster_rank(), size = cluster_size(), nclus = gridDim.x / size, clus = blockIdx.x / size;
  if (threadIdx.x == 0) { for (int i = 0; i < SLOTS; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], MC ? size : 1); } fence_barrier_init(); }
  cluster_sync();
  const uint64_t t0 = gtimer();
  const uint32_t n = bytes / SLOT / nclus; const size_t step = (size_t)nclus * SLOT;
  const uint8_t* p = src + (size_t)clus * SLOT; uint32_t bad = 0;
  const uint16_t mask = (uint16_t)((1u << size) - 1);
  int si = 0; uint32_t ph = 0;
  for (uint32_t j = 0; j < n + SLOTS; ++j) {        // issue tile j, consume tile j - SLOTS + 1 ... one loop, warp 0 issues
    if (j < n && threadIdx.x == 0) {
      if (!MC || rank == 0) { if (j >= (uint32_t)SLOTS) mbar_wait(&empty[si], ph ^ 1); }
      mbar_arrive_expect_tx(&full[si], SLOT);
      if (!MC) bulk_g2s(s + si * SLOT, p, SLOT, &full[si]);
      else if (rank == 0) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;" ::"r"(smem_u32(s) + si * SLOT), "l"(p), "r"(SLOT), "r"(smem_u32(&full[si])), "h"(mask) : "memory");
    }
    p += step;
    if (++si == SLOTS) { si = 0; ph ^= 1; }
    if (j >= (uint32_t)SLOTS - 1 && j - (SLOTS - 1) < n) {     // consume tile c = j - SLOTS + 1 in slot si
      const uint32_t c = j - (SLOTS - 1); const uint32_t cph = (c / SLOTS) & 1;
      mbar_wait(&full[si], cph);
      const uint32_t* w = (const uint32_t*)(s + si * SLOT); const uint32_t want = (uint32_t)(((size_t)c * nclus + clus) * (SLOT / 4));
      for (uint32_t i = threadIdx.x; i < SLOT / 4; i += blockDim.x * 4) bad += w[i] != want + i;
      fence_proxy_async_smem();
      __syncthreads();
      if (threadIdx.x == 0) { const uint32_t e = MC ? mapa(smem_u32(&empty[si]), 0) : smem_u32(&empty[si]); asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(e) : "memory"); }
    }
  }
  cluster_sync();
  if (bad) atomicAdd(errs, bad);
  if (threadIdx.x == 0) { atomicMin(&tm[0], (unsigned long long)t0); atomicMax(&tm[1], (unsigned long long)gtimer()); }
}
__global__ void k_iota(uint32_t* p, size_t n) { for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = (uint32_t)i; }

template <class... A> cudaError_t launch(void (*k)(A...), int grid, int thr, int smem, int cs, A... a) {
  cudaLaunchConfig_t c = {}; c.gridDim = dim3(grid); c.blockDim = dim3(thr); c.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = at[0].val.clusterDim.z = 1;
  c.attrs = at; c.numAttrs = 1;
  return cudaLaunchKernelEx(&c, k, a...);
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  const int nsm = print_env("cluster");
  for (auto f : {(const void*)k_place}) CK(cudaFuncSetAttribute(f, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  for (int smem : {40 * 1024, 98 * 1024}) {
    CK(cudaFuncSetAttribute(k_place, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    printf("occ: %d KB per CTA, max active clusters (CTAs):", smem >> 10);
    for (int cs : {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16}) {
      cudaLaunchConfig_t c = {}; c.gridDim = dim3(cs * 16); c.blockDim = dim3(256); c.dynamicSmemBytes = smem;
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = at[0].val.clusterDim.z = 1; c.attrs = at; c.numAttrs = 1;
      int n = 0; const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, k_place, &c);
      if (e == cudaSuccess) printf(" %d:%d(%d)", cs, n, n * cs); else printf(" %d:%s", cs, cudaGetErrorName(e));
      cudaGetLastError();
    }
    printf("\n");
  }
  int* d_sm; CK(cudaMalloc(&d_sm, 4 * 4096));
  long long* d_out; CK(cudaMalloc(&d_out, 16 * 4096)); uint32_t* d_s; CK(cudaMalloc(&d_s, 64)); unsigned long long* d_tm; CK(cudaMalloc(&d_tm, 16));
  for (int smem : {40 * 1024, 98 * 1024}) for (int cs : {1, 2, 4, 8, 16}) {
    CK(cudaFuncSetAttribute(k_place, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    cudaLaunchConfig_t c = {}; c.gridDim = dim3(cs); c.blockDim = dim3(256); c.dynamicSmemBytes = smem; cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = at[0].val.clusterDim.z = 1; c.attrs = at; c.numAttrs = 1;
    int n = 0; if (cudaOccupancyMaxActiveClusters(&n, k_place, &c) != cudaSuccess || n == 0) { cudaGetLastError(); printf("place: %2d KB, cluster %2d: not launchable\n", smem >> 10, cs); continue; }
    const int grid = n * cs;
    const cudaError_t e = launch(k_place, grid, 256, smem, cs, d_sm, 20000LL);
    if (e != cudaSuccess) { printf("place: cluster %d: %s\n", cs, cudaGetErrorString(e)); cudaGetLastError(); continue; }
    CK(cudaDeviceSynchronize());
    std::vector<int> h(grid); CK(cudaMemcpy(h.data(), d_sm, 4 * grid, cudaMemcpyDeviceToHost));
    std::set<int> used(h.begin(), h.end()); int shared = 0; double sms = 0;
    for (int k = 0; k < n; ++k) { std::set<int> u(h.begin() + k * cs, h.begin() + (k + 1) * cs); sms += u.size(); shared += u.size() < (size_t)cs; }
    printf("place: %2d KB, cluster %2d: %3d clusters resident, %3zu of %d SMs used, SMs per cluster %.2f, clusters with two CTAs on one SM: %d\n", smem >> 10, cs, n, used.size(), nsm, sms / n, shared);
  }
  const double mhz = measure_mhz();
  const int smem = 80 * 1024;
#define SM_(k) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem))
  SM_((k_lds<false, true>)); SM_((k_lds<true, true>)); SM_((k_lds<false, false>)); SM_((k_lds<true, false>)); SM_((k_bulk<false>)); SM_((k_bulk<true>)); SM_((k_mcast<false>)); SM_((k_mcast<true>));
  auto med = [&](auto k, int grid, int cs, int n, auto sinkp) { std::vector<double> v; std::vector<long long> h(2 * grid);
    for (int r = 0; r < 7; ++r) { CK(launch(k, grid, 256, smem, cs, d_out, sinkp, n)); CK(cudaMemcpy(h.data(), d_out, 16 * grid, cudaMemcpyDeviceToHost)); double m = 0; for (int i = 0; i < grid; ++i) m = std::max(m, (double)h[2 * i]); v.push_back(m); } return stat_of(v).med; };
  CK(cudaMemset(d_s, 0, 64));
  const int full = nsm / 2 * 2;
  printf("dsmem: load latency own %.0f, neighbor %.0f cycles\n", (med(k_lds<false, true>, 2, 2, 768, d_s) - med(k_lds<false, true>, 2, 2, 256, d_s)) / 512, (med(k_lds<true, true>, 2, 2, 768, d_s) - med(k_lds<true, true>, 2, 2, 256, d_s)) / 512);
  for (int grid : {2, full}) {
    auto lds = [&](auto k) { return 512.0 * 256 * 128 / (med(k, grid, 2, 768, d_s) - med(k, grid, 2, 256, d_s)) * 1; };
    auto blk = [&](auto k) { return 512.0 * 32768 / (med(k, grid, 2, 768, d_s + 1) - med(k, grid, 2, 256, d_s + 1)); };
    printf("dsmem: %3d CTAs in pairs, B/clk per reading CTA: LDS.128 own %.1f, neighbor %.1f | bulk 4 KB own %.1f, neighbor %.1f\n", grid, lds(k_lds<false, false>), lds(k_lds<true, false>), blk(k_bulk<false>), blk(k_bulk<true>));
  }
  uint32_t errs[2]; CK(cudaMemcpy(errs, d_s, 8, cudaMemcpyDeviceToHost)); printf("dsmem: bulk copy check: %u wrong words\n", errs[1]);
  const size_t B = 1ull << 30; uint32_t* buf; CK(cudaMalloc(&buf, B)); k_iota<<<nsm * 8, 256>>>(buf, B / 4);
  char* fl; CK(cudaMalloc(&fl, 512 << 20));
  for (int cs : {2, 4}) for (int mc : {0, 1}) {
    std::vector<double> v; const int grid = nsm / cs * cs; CK(cudaMemset(d_s, 0, 64));
    const size_t bytes = (size_t)(grid / cs) * 16384 * (mc ? 8 : B / (grid / cs) / 16384);
    for (int r = 0; r < 6; ++r) {
      unsigned long long tm[2] = {~0ull, 0}; CK(cudaMemset(fl, r, 512 << 20)); CK(cudaMemcpy(d_tm, tm, 16, cudaMemcpyHostToDevice));
      CK(mc ? launch(k_mcast<true>, grid, 256, smem, cs, (const uint8_t*)buf, bytes, d_tm, d_s) : launch(k_mcast<false>, grid, 256, smem, cs, (const uint8_t*)buf, bytes, d_tm, d_s));
      CK(cudaDeviceSynchronize()); CK(cudaMemcpy(tm, d_tm, 16, cudaMemcpyDeviceToHost)); if (r) v.push_back((double)bytes / (tm[1] - tm[0]) / 1e3);
    }
    CK(cudaMemcpy(errs, d_s, 4, cudaMemcpyDeviceToHost));
    printf("mcast: cluster %d, %s: stream %.2f TB/s, delivered %.2f TB/s, wrong words %u\n", cs, mc ? "one load multicast to all  " : "every CTA loads the same   ", stat_of(v).med, stat_of(v).med * cs, errs[0]);
  }
  printf("SM clock %.0f MHz\n", mhz);
  return 0;
}
