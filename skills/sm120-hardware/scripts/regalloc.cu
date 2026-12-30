// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// regalloc.cu: does setmaxnreg move registers between warps on sm_120a? One CTA of 12 warps (384 threads, at most
// 65,536 / 384 = 170 registers each, 168 with the granularity of 8). Eight consumer warps keep LIVE values live in a loop;
// four producer warps idle on few registers.
//   fixed:  every thread has 168 registers, so ptxas spills the consumers' values to local memory
//   moved:  producers run setmaxnreg.dec 40, consumers setmaxnreg.inc 232 (4 x 40 + 8 x 232 = 12 x 168)
//   k_reg1: the same with __launch_bounds__(384) alone (is setmaxnreg kept? see cuobjdump)
// The result must be bitwise equal in both; the time shows the spill. SASS check: cuobjdump -sass | grep -c "STL\|LDL".
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o regalloc regalloc.cu
#include "micro.cuh"
constexpr int LIVE = 208;
template <bool MOVE> DEVI void body(uint32_t* out, long long* span, int iters, uint32_t p) {
  const int warp = threadIdx.x >> 5;
  if (warp >= 8) {
    if (MOVE) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    __barrier_sync(0);                                   // the roles meet at two call sites: the non-aligned barrier.sync
  } else {
    if (MOVE) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    uint32_t x[LIVE];
#pragma unroll
    for (int j = 0; j < LIVE; ++j) x[j] = threadIdx.x * 2654435761u + j * p;
    __syncwarp();
    const long long t0 = clock64();
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
      const uint32_t first = x[0];
#pragma unroll
      for (int j = 0; j < LIVE - 1; ++j) x[j] = x[j] * p + x[j + 1];
      x[LIVE - 1] = x[LIVE - 1] * p + first;
    }
    __syncwarp();
    const long long t1 = clock64();
    uint32_t h = 0;
#pragma unroll
    for (int j = 0; j < LIVE; ++j) h = h * 31 + x[j];
    out[threadIdx.x] = h;
    if (threadIdx.x == 0) *span = t1 - t0;
    __barrier_sync(0);
  }
}
template <bool MOVE> __global__ void __launch_bounds__(384, 1) k_reg(uint32_t* out, long long* span, int iters, uint32_t p) { body<MOVE>(out, span, iters, p); }
// one launch bound only: the register limit per thread is then not known to ptxas
__global__ void __launch_bounds__(384) k_reg1(uint32_t* out, long long* span, int iters, uint32_t p) { body<true>(out, span, iters, p); }
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("regalloc");
  uint32_t* d; long long* s; CK(cudaMalloc(&d, 2048)); CK(cudaMalloc(&s, 8));
  std::vector<uint32_t> h[2]; const int iters = 2000; const uint32_t p = 1664525u;
  for (int m : {0, 1}) {
    std::vector<double> v; h[m].resize(256);
    for (int r = 0; r < 5; ++r) {
      if (m) k_reg<true><<<1, 384>>>(d, s, iters, p); else k_reg<false><<<1, 384>>>(d, s, iters, p);
      CK(cudaGetLastError()); long long t; CK(cudaMemcpy(&t, s, 8, cudaMemcpyDeviceToHost)); v.push_back((double)t / iters);
    }
    CK(cudaMemcpy(h[m].data(), d, 1024, cudaMemcpyDeviceToHost));
    printf("%s: %7.1f cycles per iteration of %d IMADs in 8 warps (2 warp IMADs per clock would give %.0f)\n", m ? "setmaxnreg 232 / 40  " : "168 for every thread ", stat_of(v).med, LIVE, LIVE * 8 / 2.0);
  }
  // reference on the host for thread 5
  std::vector<uint32_t> x(LIVE); for (int j = 0; j < LIVE; ++j) x[j] = 5 * 2654435761u + j * p;
  for (int i = 0; i < iters; ++i) { const uint32_t f = x[0]; for (int j = 0; j < LIVE - 1; ++j) x[j] = x[j] * p + x[j + 1]; x[LIVE - 1] = x[LIVE - 1] * p + f; }
  uint32_t r = 0; for (int j = 0; j < LIVE; ++j) r = r * 31 + x[j];
  printf("results: both variants %s, thread 5 against the host %s\n", h[0] == h[1] ? "bitwise equal" : "DIFFER", h[1][5] == r ? "equal" : "DIFFERS");
  return 0;
}
