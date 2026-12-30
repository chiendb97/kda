// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// clc.cu: cluster launch control (clusterlaunchcontrol.try_cancel) on sm_120: the grid lists the tiles, a running CTA takes
// further tiles from it instead of ending.
//   once:  every tile of the grid is processed exactly once, for grids from 1 to 100,000 CTAs
//   cost:  try_cancel to a visible response, cycles, one CTA per SM; idle GPU
//   work:  tiles of equal and of uneven length, 60 KB of shared memory per CTA so that one CTA fits an SM in every mode:
//          one CTA per tile, static round robin over a persistent grid, and CLC with the next tile requested while the
//          current one runs (one ahead). The tile is a spin, so the difference is scheduling only
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o clc clc.cu
#include "micro.cuh"

DEVI void try_cancel(uint4* rsp, uint64_t* bar) {
  asm volatile("clusterlaunchcontrol.try_cancel.async.mbarrier::complete_tx::bytes.b128 [%0], [%1];" ::"r"(smem_u32(rsp)), "r"(smem_u32(bar)) : "memory");
}
// Response to block index, or -1 when no CTA was left to cancel
DEVI int canceled_ctaid(const uint4* rsp) {
  int x;
  asm volatile("{ .reg .b128 h; .reg .pred p; ld.shared.b128 h, [%1]; clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, h;"
               " mov.b32 %0, -1; @p clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, _, _, _}, h; }" : "=r"(x) : "r"(smem_u32(rsp)) : "memory");
  return x;
}
DEVI void spin(long long c) { const long long t = clock64(); while (clock64() - t < c) {} }
// length of tile i: equal, or 1 / 4 / 16 units mixed
DEVI long long len(int i, int uneven, int unit) { return !uneven ? unit : (long long)unit * ((i * 2654435761u >> 30) == 0 ? 16 : (i & 1) ? 1 : 4); }

__global__ void __launch_bounds__(256, 1) k_clc(int* count, unsigned long long* lat, unsigned long long* tm, int uneven, int unit) {
  __shared__ __align__(16) uint4 rsp[2];
  __shared__ uint64_t bar[2];
  const bool lead = threadIdx.x == 0;
  if (lead) { mbar_init(&bar[0], 1); mbar_init(&bar[1], 1); fence_barrier_init(); atomicMin(&tm[0], (unsigned long long)gtimer()); }
  __syncthreads();
  int tile = blockIdx.x; long long t0 = 0; uint32_t s = 0;
  if (lead) { mbar_arrive_expect_tx(&bar[0], 16); t0 = clock64(); try_cancel(&rsp[0], &bar[0]); }
  while (tile >= 0) {
    if (lead) atomicAdd(&count[tile], 1);
    if (unit) spin(len(tile, uneven, unit));
    mbar_wait(&bar[s & 1], (s >> 1) & 1);          // response requested one tile earlier
    if (lead && s == 0) { atomicAdd(&lat[0], (unsigned long long)(clock64() - t0)); atomicAdd(&lat[1], 1ull); }
    tile = canceled_ctaid(&rsp[s & 1]);
    fence_proxy_async_smem();                       // the read above before the next asynchronous write of this slot
    __syncthreads();
    ++s;
    if (lead && tile >= 0) { mbar_arrive_expect_tx(&bar[s & 1], 16); try_cancel(&rsp[s & 1], &bar[s & 1]); }   // never after a failed response
  }
  if (lead) atomicMax(&tm[1], (unsigned long long)gtimer());
}
__global__ void __launch_bounds__(256, 1) k_static(int* count, unsigned long long* tm, int tiles, int uneven, int unit) {
  if (threadIdx.x == 0) atomicMin(&tm[0], (unsigned long long)gtimer());
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    if (threadIdx.x == 0) atomicAdd(&count[tile], 1);
    spin(len(tile, uneven, unit)); __syncthreads();
  }
  if (threadIdx.x == 0) atomicMax(&tm[1], (unsigned long long)gtimer());
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  const int nsm = print_env("clc");
  int* cnt; unsigned long long *lat, *tm;
  CK(cudaMalloc(&cnt, 4 << 20)); CK(cudaMalloc(&lat, 16)); CK(cudaMalloc(&tm, 16));
  CK(cudaFuncSetAttribute(k_static, cudaFuncAttributeMaxDynamicSharedMemorySize, 61440)); CK(cudaFuncSetAttribute(k_clc, cudaFuncAttributeMaxDynamicSharedMemorySize, 61440));
  auto run = [&](int mode, int tiles, int uneven, int unit, long long* l) {
    const unsigned long long z[2] = {~0ull, 0}; CK(cudaMemset(cnt, 0, 4ull * tiles)); CK(cudaMemset(lat, 0, 16)); CK(cudaMemcpy(tm, z, 16, cudaMemcpyHostToDevice));
    const size_t sm = 60 * 1024;
    if (mode == 0) k_static<<<tiles, 256, sm>>>(cnt, tm, tiles, uneven, unit); else if (mode == 1) k_static<<<std::min(nsm, tiles), 256, sm>>>(cnt, tm, tiles, uneven, unit);
    else k_clc<<<tiles, 256, sm>>>(cnt, lat, tm, uneven, unit);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<int> h(tiles); CK(cudaMemcpy(h.data(), cnt, 4ull * tiles, cudaMemcpyDeviceToHost)); for (int x : h) if (x != 1) { printf("FAIL: a tile was processed %d times\n", x); exit(2); }
    if (l) CK(cudaMemcpy(l, lat, 16, cudaMemcpyDeviceToHost));
    unsigned long long e[2]; CK(cudaMemcpy(e, tm, 16, cudaMemcpyDeviceToHost)); return (double)(e[1] - e[0]) / 1e3;
  };
  for (int tiles : {1, 100, nsm, nsm + 1, 1000, 100000}) { for (int r = 0; r < 20; ++r) run(2, tiles, r & 1, 0, nullptr); printf("once: grid of %6d CTAs, 20 launches: every tile processed exactly once\n", tiles); }
  std::vector<double> c; for (int r = 0; r < 21; ++r) { long long l[2]; run(2, 4 * nsm, 0, 0, l); c.push_back((double)l[0] / l[1]); }
  printf("cost: first try_cancel to visible response, mean over %d SMs asking at once: %.0f cycles [%.0f, %.0f]\n", nsm, stat_of(c).med, stat_of(c).lo, stat_of(c).hi);
  const char* what[3] = {"one CTA per tile", "persistent, round robin", "CLC, one tile ahead"};
  for (int uneven : {0, 1}) for (int unit : {2000, 10000}) {
    const int tiles = 20 * nsm; printf("work: %d tiles, %s of %5d cycles:", tiles, uneven ? "lengths 1 / 4 / 16 units" : "equal length", unit);
    for (int m = 0; m < 3; ++m) { std::vector<double> v; for (int r = 0; r < 9; ++r) { const double us = run(m, tiles, uneven, unit, nullptr); if (r) v.push_back(us); } printf("  %s %.1f us", what[m], stat_of(v).med); }
    printf("\n");
  }
  return 0;
}
