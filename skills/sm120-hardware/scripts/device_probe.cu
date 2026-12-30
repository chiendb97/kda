// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// device_probe.cu: what the driver reports for this board, and the shared-memory limits a kernel really gets.
//   device:  SMs, clocks, L2, memory, shared memory and registers, thread and CTA limits, largest cluster.
//   static:  a __shared__ array of 101,376 B (99 KB) without any opt-in: accepted by the a targets only.
//   dynamic: launches at the opt-in limit and 4 B above it. Every word is written and read back by another thread.
//   share:   how many one-warp CTAs of a given dynamic size are resident on one SM at the same time.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o device_probe device_probe.cu
#include "micro.cuh"

constexpr int STATIC = 101376;
__global__ void k_static(uint32_t* bad) {
  __shared__ uint32_t a[STATIC / 4];
  const uint32_t n = STATIC / 4;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) a[i] = i * 2654435761u + blockIdx.x;
  __syncthreads();
  for (uint32_t i = (threadIdx.x * 7) % blockDim.x; i < n; i += blockDim.x) if (a[i] != i * 2654435761u + blockIdx.x) atomicAdd(bad, 1);
}
__global__ void k_dynamic(uint32_t* bad, uint32_t n) {
  extern __shared__ uint32_t a[];
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) a[i] = i * 2654435761u + blockIdx.x;
  __syncthreads();
  for (uint32_t i = (threadIdx.x * 7) % blockDim.x; i < n; i += blockDim.x) if (a[i] != i * 2654435761u + blockIdx.x) atomicAdd(bad, 1);
}
__global__ void k_share(int* cur, int* top) {
  extern __shared__ uint32_t a[];
  uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  a[threadIdx.x] = 1;
  if (threadIdx.x == 0) {
    atomicMax(&top[sm], atomicAdd(&cur[sm], 1) + 1);
    const long long t = clock64();
    while (clock64() - t < 300000) {}
    atomicSub(&cur[sm], 1);
  }
}
static int attr(cudaDeviceAttr a) { int v = 0, d = 0; cudaGetDevice(&d); return cudaDeviceGetAttribute(&v, a, d) == cudaSuccess ? v : -1; }
int main() {
  const int nsm = print_env("device_probe"); int dev; CK(cudaGetDevice(&dev));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
  printf("SM clock %d MHz max, memory clock %d MHz, bus %d bit, memory %.2f GB, L2 %d B, FP32:FP64 %d\n", attr(cudaDevAttrClockRate) / 1000, attr(cudaDevAttrMemoryClockRate) / 1000,
         attr(cudaDevAttrGlobalMemoryBusWidth), p.totalGlobalMem / 1e9, p.l2CacheSize, attr(cudaDevAttrSingleToDoublePrecisionPerfRatio));
  printf("shared memory per CTA %zu B, with opt-in %zu B, per SM %zu B; registers per CTA %d, per SM %d; threads per SM %d, CTAs per SM %d\n", p.sharedMemPerBlock, p.sharedMemPerBlockOptin,
         p.sharedMemPerMultiprocessor, attr(cudaDevAttrMaxRegistersPerBlock), attr(cudaDevAttrMaxRegistersPerMultiprocessor), attr(cudaDevAttrMaxThreadsPerMultiProcessor), attr(cudaDevAttrMaxBlocksPerMultiprocessor));
  uint32_t *bad, h = 0; CK(cudaMalloc(&bad, 4)); CK(cudaMemset(bad, 0, 4));
  k_static<<<nsm * 4, 256>>>(bad); cudaError_t e = cudaGetLastError(); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h, bad, 4, cudaMemcpyDeviceToHost));
  printf("static  %6d B, no opt-in: %s, %u wrong words\n", STATIC, cudaGetErrorString(e), h);
  k_dynamic<<<nsm, 256, 49152 + 4>>>(bad, 12288); printf("dynamic %6d B, no opt-in: %s\n", 49156, cudaGetErrorString(cudaGetLastError()));
  for (int v : {101376, 101380}) {
    e = cudaFuncSetAttribute(k_dynamic, cudaFuncAttributeMaxDynamicSharedMemorySize, v);
    printf("dynamic %6d B, opt-in: %s", v, cudaGetErrorString(e));
    if (e == cudaSuccess) {
      CK(cudaMemset(bad, 0, 4)); k_dynamic<<<nsm * 4, 256, v>>>(bad, v / 4); e = cudaGetLastError(); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h, bad, 4, cudaMemcpyDeviceToHost));
      printf("; launch: %s, %u wrong words", cudaGetErrorString(e), h);
    }
    printf("\n");
  }
  int *cur, *top; CK(cudaMalloc(&cur, 1024 * 4)); CK(cudaMalloc(&top, 1024 * 4)); CK(cudaFuncSetAttribute(k_share, cudaFuncAttributeMaxDynamicSharedMemorySize, 101376));
  for (int b : {1024, 7168, 15360, 24064, 32256, 50176, 50688, 65536, 101376}) {
    CK(cudaMemset(cur, 0, 4096)); CK(cudaMemset(top, 0, 4096)); k_share<<<nsm * 48, 32, (size_t)b>>>(cur, top); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    int m[1024], hi = 0; CK(cudaMemcpy(m, top, 4096, cudaMemcpyDeviceToHost)); for (int v : m) hi = std::max(hi, v);
    printf("share   %6d B of dynamic shared memory per CTA: at most %2d CTAs resident on an SM\n", b, hi);
  }
  int cl = 0; cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(nsm); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 1024;
  CK(cudaFuncSetAttribute(k_dynamic, cudaFuncAttributeNonPortableClusterSizeAllowed, 1)); e = cudaOccupancyMaxPotentialClusterSize(&cl, k_dynamic, &cfg);
  printf("largest cluster with 1 KB per CTA: %d (%s)\n", cl, cudaGetErrorString(e));
  return 0;
}
