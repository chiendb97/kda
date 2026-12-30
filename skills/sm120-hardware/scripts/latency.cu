// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// latency.cu: unloaded latencies on sm_120 in SM cycles: dependent chains run by one warp (or one CTA), clock64 around
// the chain, the loop included.
//   chase:  one thread follows p = *p through a random cycle of 128-byte lines; the working set selects the level
//           (16 KB L1, 8 MB L2, 1 GB DRAM; DRAM with sets above ~2 GB would add address-translation misses).
//   sync:   bar.sync over 1..16 warps, shfl, vote, redux, elect, shared-memory atomic, global atomics, st + ld of shared memory.
//   gpu:    memory clock and SM clock during the run.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o latency latency.cu
#include "micro.cuh"
#include <random>

__global__ void k_chase(uint64_t* p, int warm, int n, long long* out) {
  if (threadIdx.x) return;
  uint64_t* q = p;
  for (int i = 0; i < warm; ++i) q = (uint64_t*)*(volatile uint64_t*)q;
  const long long t0 = clock64();
  for (int i = 0; i < n; ++i) asm volatile("ld.global.b64 %0,[%1];" : "=l"(q) : "l"(q) : "memory");
  const long long t1 = clock64();
  out[0] = t1 - t0; out[1] = (long long)q;
}
enum { BAR = 0, SHFL, VOTE, REDUX, ELECT, SATOM, GATOM, GATOM_ACQREL, GCAS, STLD, MEMBAR_GL, OPSN };
static const char* const kName[OPSN] = {"bar.sync", "shfl.sync", "vote.ballot + popc", "redux.sync.add.s32", "elect.sync", "atom.shared.add", "atom.global.add relaxed", "atom.global.add acq_rel.gpu", "atom.global.cas relaxed", "st.shared + ld.shared", "fence.acq_rel.gpu"};
template <int OP> __global__ void k_op(int n, long long* out, int* g) {
  __shared__ int sm[256];
  sm[threadIdx.x & 255] = 0;
  __syncthreads();
  uint32_t x = threadIdx.x & 31;
  const long long t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (OP == BAR) __syncthreads();
      if (OP == SHFL) x = __shfl_sync(~0u, x, (x + 1) & 31);
      if (OP == VOTE) x = (x + __popc(__ballot_sync(~0u, x & 1))) & 31;
      if (OP == REDUX) asm volatile("redux.sync.add.s32 %0, %0, 0xffffffff;" : "+r"(x));
      if (OP == ELECT) x += elect_one();
      if (OP == SATOM) { int o = 0; if (threadIdx.x == 0) asm volatile("atom.shared.add.s32 %0, [%1], 1;" : "=r"(o) : "r"(smem_u32(&sm[x & 7])) : "memory"); x = __shfl_sync(~0u, o, 0) & 7; }
      if (OP == GATOM) { int o = 0; if (threadIdx.x == 0) asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(o) : "l"(g + (x & 7) * 32) : "memory"); x = __shfl_sync(~0u, o, 0) & 7; }
      if (OP == GATOM_ACQREL) { int o = 0; if (threadIdx.x == 0) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(o) : "l"(g + (x & 7) * 32) : "memory"); x = __shfl_sync(~0u, o, 0) & 7; }
      if (OP == GCAS) { int o = 0; if (threadIdx.x == 0) asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, 1;" : "=r"(o) : "l"(g + (x & 7) * 32), "r"(x) : "memory"); x = __shfl_sync(~0u, o, 0) & 7; }
      if (OP == STLD) { asm volatile("st.volatile.shared.b32 [%0], %1;" ::"r"(smem_u32(&sm[threadIdx.x & 31])), "r"(x) : "memory"); asm volatile("ld.volatile.shared.b32 %0, [%1];" : "=r"(x) : "r"(smem_u32(&sm[(threadIdx.x + 1) & 31])) : "memory"); }
      if (OP == MEMBAR_GL) asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
  }
  const long long t1 = clock64();
  if (threadIdx.x == 0) { out[0] = t1 - t0; out[1] = x; }
}
static long long* d_out;
template <int OP> void op(int* g, std::initializer_list<int> warps) {
  printf("%-30s", kName[OP]);
  for (int w : warps) {
    std::vector<double> v; long long h[2];
    for (int r = 0; r < 7; ++r) {
      long long a, b;
      k_op<OP><<<1, w * 32>>>(16, d_out, g); CK(cudaMemcpy(h, d_out, 16, cudaMemcpyDeviceToHost)); a = h[0];
      k_op<OP><<<1, w * 32>>>(48, d_out, g); CK(cudaMemcpy(h, d_out, 16, cudaMemcpyDeviceToHost)); b = h[0];
      v.push_back((b - a) / (32.0 * 8));
    }
    printf(" %2d warps %7.1f", w, stat_of(v).med);
  }
  printf("  cycles\n");
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("latency");
  CK(cudaMalloc(&d_out, 16));
  int* g; CK(cudaMalloc(&g, 4096)); CK(cudaMemset(g, 0, 4096));
  const double mhz = measure_mhz();
  std::mt19937_64 rng(1);
  for (size_t bytes : {size_t(16) << 10, size_t(64) << 10, size_t(1) << 20, size_t(8) << 20, size_t(64) << 20, size_t(1) << 30, size_t(8) << 30}) {
    const size_t lines = bytes / 128;
    uint64_t* d; CK(cudaMalloc(&d, bytes));
    std::vector<uint64_t> h(bytes / 8, 0);
    // one random cycle over at most 2^18 lines spread over the whole range
    const size_t n = std::min(lines, size_t(1) << 18), gap = lines / n;
    std::vector<uint32_t> perm(n); for (size_t i = 0; i < n; ++i) perm[i] = i; std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < n; ++i) h[perm[i] * gap * 16] = (uint64_t)(d + (size_t)perm[(i + 1) % n] * gap * 16);
    CK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
    if (bytes > (96u << 20)) { char* f; CK(cudaMalloc(&f, 512 << 20)); CK(cudaMemset(f, 0, 512 << 20)); CK(cudaFree(f)); }
    std::vector<double> v; long long o[2];
    const int steps = 2048, warm = bytes <= (1u << 20) ? (int)n * 2 : 0;
    for (int r = 0; r < 5; ++r) { k_chase<<<1, 1>>>(d + perm[(r * 997) % n] * gap * 16, warm, steps, d_out); CK(cudaGetLastError()); CK(cudaMemcpy(o, d_out, 16, cudaMemcpyDeviceToHost)); v.push_back((double)o[0] / steps); }
    printf("chase %8.2f MB: %6.0f cycles = %5.0f ns\n", bytes / 1048576.0, stat_of(v).med, stat_of(v).med * 1e3 / mhz);
    CK(cudaFree(d));
  }
  op<BAR>(g, {1, 2, 4, 8, 16, 32}); op<SHFL>(g, {1}); op<VOTE>(g, {1}); op<REDUX>(g, {1}); op<ELECT>(g, {1});
  op<SATOM>(g, {1}); op<GATOM>(g, {1}); op<GATOM_ACQREL>(g, {1}); op<GCAS>(g, {1}); op<STLD>(g, {1}); op<MEMBAR_GL>(g, {1});
  printf("SM clock %.0f MHz before, %.0f MHz after\n", mhz, measure_mhz());
  return 0;
}
