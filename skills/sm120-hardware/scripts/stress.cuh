// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// stress.cuh: replay a kernel in a CUDA graph, thousands of times, and compare every output bitwise with a quiet run, alone
// and beside a second stream that keeps the memory system and the other SMs busy. For any kernel:
//   stress("name", out, words, seconds, [&](cudaStream_t s) { kernel<<<grid, threads, smem, s>>>(...); });
// out: the buffer the launch writes; words: its size in 32-bit words, all of which the launch has to write.
// A test that cannot fail proves nothing. Build the program again with the fault you are afraid of and see whether it is
// noticed: -DUNFENCED turns every fence_proxy_async_smem() below this line into nothing (contract 6).
// With -DRACECHECK stress() launches the kernel once and compares nothing: a program to run under
//   compute-sanitizer --tool racecheck
// (CUDA 13.5 or newer; tensor_g2s() then uses plain copies, which racecheck can follow). Keep the shape at a few tiles.
#pragma once
#include <chrono>
#include "micro.cuh"
#ifdef UNFENCED
#define fence_proxy_async_smem() ((void)0)
static const char kBuild[] = "NO FENCE";
#else
static const char kBuild[] = "fenced";
#endif

// counts: replays, replays with a wrong word, wrong words, wrong words of the current replay
__global__ void compare(const uint32_t* a, const uint32_t* ref, size_t n, unsigned long long* counts) {
  unsigned long long bad = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) bad += a[i] != ref[i];
  if (bad) atomicAdd(counts + 3, bad);
}
__global__ void finish(unsigned long long* c) { c[0] += 1; c[1] += c[3] != 0; c[2] += c[3]; c[3] = 0; }
// Load for the second stream: every warp hammers shared memory with conflicting rows, and global memory now and then
__global__ void __launch_bounds__(256) noise(uint32_t* sink, const uint32_t* src, int iters) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t acc = 0; const uint32_t base = smem_u32(sm);
  for (int i = 0; i < iters; ++i) {
    uint32_t r[4];
    ldm_x4(base + (threadIdx.x & 7) * 128 + (threadIdx.x >> 3 & 3) * 32 + (i & 7) * 1024 % 8192, r);
    acc += r[0] ^ r[1] ^ r[2] ^ r[3];
    if ((i & 63) == 0) acc += src[(blockIdx.x * 7919u + threadIdx.x * 64u + i * 4096u) & ((1u << 26) - 1)];
  }
  if (acc == 0x12345678u) sink[0] = acc;
}

// Returns the number of replays with a wrong word
template <class Launch> unsigned long long stress(const char* name, void* out, size_t words, double seconds, Launch launch) {
#ifdef RACECHECK
  launch((cudaStream_t)0); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  printf("%-8s %s: launched once\n", kBuild, name); fflush(stdout);
  return 0;
#endif
  uint32_t *ref, *big, *sink; unsigned long long *counts, wrong = 0;
  const size_t big_bytes = 256u << 20;
  CK(cudaMalloc(&ref, words * 4)); CK(cudaMalloc(&big, 2 * big_bytes)); CK(cudaMalloc(&sink, 64)); CK(cudaMalloc(&counts, 32));
  CK(cudaMemset(big, 1, 2 * big_bytes));
  launch((cudaStream_t)0); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());   // quiet reference
  CK(cudaMemcpy(ref, out, words * 4, cudaMemcpyDeviceToDevice));
  cudaStream_t main_s, side;                                                  // not the default stream: it waits for ordinary streams
  CK(cudaStreamCreateWithFlags(&main_s, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
  cudaGraph_t g; cudaGraphExec_t ge;
  CK(cudaStreamBeginCapture(main_s, cudaStreamCaptureModeThreadLocal));
  for (int r = 0; r < 4; ++r) {
    CK(cudaMemsetAsync(out, 0xFF, words * 4, main_s));                        // canary: an unwritten tile must not pass
    launch(main_s); CK(cudaGetLastError());
    compare<<<256, 256, 0, main_s>>>((uint32_t*)out, ref, words, counts); CK(cudaGetLastError());
    finish<<<1, 1, 0, main_s>>>(counts); CK(cudaGetLastError());
  }
  CK(cudaStreamEndCapture(main_s, &g)); CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
  cudaDeviceProp prop; int dev; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&prop, dev));
  auto side_round = [&] {
    noise<<<prop.multiProcessorCount / 2, 256, 16384, side>>>(sink, big, 4000); CK(cudaGetLastError());
    CK(cudaMemcpyAsync(big, (char*)big + big_bytes, big_bytes, cudaMemcpyDeviceToDevice, side));
  };
  side_round(); CK(cudaGraphLaunch(ge, main_s)); CK(cudaDeviceSynchronize());  // load every kernel once: the first launch synchronizes
  for (int busy = 0; busy < 2; ++busy) {
    CK(cudaMemset(counts, 0, 32));
    const auto t0 = std::chrono::steady_clock::now(); double dt = 0;
    while (dt < seconds) {
      for (int i = 0; i < 8; ++i) { if (busy) side_round(); for (int j = 0; j < 4; ++j) CK(cudaGraphLaunch(ge, main_s)); }
      CK(cudaStreamSynchronize(main_s));
      dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    CK(cudaDeviceSynchronize());
    unsigned long long h[4]; CK(cudaMemcpy(h, counts, 32, cudaMemcpyDeviceToHost)); wrong += h[1];
    printf("%-8s %s, %-15s %6llu replays, %5llu wrong, %llu wrong words\n", kBuild, name, busy ? "beside a stream" : "quiet", h[0], h[1], h[2]);
    fflush(stdout);
  }
  CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(main_s)); CK(cudaStreamDestroy(side));
  for (void* q : {(void*)ref, (void*)big, (void*)sink, (void*)counts}) CK(cudaFree(q));
  return wrong;
}
