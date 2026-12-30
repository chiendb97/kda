// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// sustained.cu: SM clock, board power and MMA rate under a load held for several seconds, per mma.sync kind, on register
// operands (tensor cores alone) and with every SM also streaming DRAM by bulk copies (closer to a GEMM).
// Power, temperature and clock come from nvidia-smi in the last second of each phase; the clock also from
// clock64 / %globaltimer inside the kernels.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o sustained sustained.cu
// Usage: ./sustained [seconds per phase, default 4]
#include "micro.cuh"
#include <chrono>
#include <string>
template <int KIND, bool DRAM>
__global__ void __launch_bounds__(544, 1) k_load(int iters, const uint32_t* src, const uint8_t* big, size_t bytes, unsigned long long* tm, uint32_t* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ volatile int stop;
  uint64_t* full = (uint64_t*)(sm + 65536);
  const int warp = threadIdx.x >> 5;
  if (threadIdx.x == 0) { stop = 0; for (int s = 0; s < 4; ++s) mbar_init(&full[s], 1); fence_barrier_init(); }
  __syncthreads();
  const uint64_t g0 = gtimer(); const long long c0 = clock64();
  if (warp == 16) {
    if (DRAM && threadIdx.x == 512) {   // TMA engine alone: refill a slot as soon as it lands (nobody reads the data)
      size_t off = (size_t)blockIdx.x * 16384, n = 0; const size_t step = (size_t)gridDim.x * 16384;
      uint32_t ph = 0; int s = 0;
      while (!stop) {
        if (n >= 4) mbar_wait(&full[s], ph ^ 1);
        mbar_arrive_expect_tx(&full[s], 16384); bulk_g2s(sm + s * 16384, big + off, 16384, &full[s]);
        off += step; if (off + 16384 > bytes) off = (size_t)blockIdx.x * 16384;
        ++n; if (++s == 4) { s = 0; ph ^= 1; }
      }
      const size_t left = n < 4 ? n : 4;   // the last `left` copies are still in flight: wait for them before exit
      for (size_t k = 0; k < left; ++k) { const size_t j = n - left + k; mbar_wait(&full[j & 3], (uint32_t)(j >> 2) & 1); }
      atomicAdd(&tm[2], (unsigned long long)n * 16384);
    }
  } else {
    uint32_t a[4][4], b[4][2], c[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int r = 0; r < 4; ++r) { a[j][r] = src[(threadIdx.x * 24 + j * 6 + r) & 16383]; c[j][r] = 0; }
      b[j][0] = src[(threadIdx.x * 24 + j * 6 + 4) & 16383]; b[j][1] = src[(threadIdx.x * 24 + j * 6 + 5) & 16383];
    }
    const uint32_t one = KIND == NVF4 ? 0x38383838u : 0x7F7F7F7Fu;
#pragma unroll 1
    for (int i = 0; i < iters; ++i)
#pragma unroll
      for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_op<KIND>(c[j], a[j], b[j], one, one);
    uint32_t x = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) x ^= c[j][0] ^ c[j][1] ^ c[j][2] ^ c[j][3];
    if (x == 0x12345678u) sink[0] = x;
    __syncwarp();
    if (threadIdx.x == 0) { const long long c1 = clock64(); const uint64_t g1 = gtimer(); atomicMin(&tm[0], (unsigned long long)g0); atomicMax(&tm[1], (unsigned long long)g1); if (blockIdx.x == 0) tm[3] = (unsigned long long)((c1 - c0) * 1000.0 / (g1 - g0)); }
    if (threadIdx.x == 0) stop = 1;
  }
}
static uint32_t *d_src, *d_sink; static uint8_t* d_big; static unsigned long long* d_tm; static int nsm; static double secs = 4;
static const size_t kBig = 4ull << 30;
template <int KIND, bool DRAM> void phase() {
  auto k = k_load<KIND, DRAM>; const int sm = 65536 + 64; CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  const int iters = 20000; std::string smi; double tb = 0, mm = 0, ns = 0, mhz = 0; int n = 0; bool asked = false;
  const auto t0 = std::chrono::steady_clock::now(); double el = 0;
  FILE* f = nullptr; int dev = 0; char bus[32]; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetPCIBusId(bus, 32, dev));
  while (el < secs) {
    unsigned long long tm[4] = {~0ull, 0, 0, 0}; CK(cudaMemcpy(d_tm, tm, 32, cudaMemcpyHostToDevice));
    k<<<nsm, 544, sm>>>(iters, d_src, d_big, kBig, d_tm, d_sink); CK(cudaGetLastError());
    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (el > secs - 1 && !asked) { asked = true; f = popen((std::string("nvidia-smi -i ") + bus + " --query-gpu=power.draw.instant,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader").c_str(), "r"); }
    CK(cudaDeviceSynchronize()); CK(cudaMemcpy(tm, d_tm, 32, cudaMemcpyDeviceToHost));
    if (el > secs - 1.5) { const double dt = double(tm[1] - tm[0]); mm += iters * 16.0 * 16 * nsm; tb += tm[2]; ns += dt; mhz += tm[3]; ++n; }
  }
  if (f) { char l[256]; if (fgets(l, 256, f)) smi = l; pclose(f); while (!smi.empty() && smi.back() == '\n') smi.pop_back(); }
  printf("%-22s %-14s: %4.0f MHz in the kernel, %6.0f T%s, DRAM %4.2f TB/s | nvidia-smi: %s\n", kKindName[KIND], DRAM ? "+ DRAM stream" : "registers only", mhz / n,
         2.0 * 128 * kind_k(KIND) * mm / ns / 1e3, KIND == I8 ? "OPS  " : "FLOPS", tb / ns / 1e3, smi.c_str());
  fflush(stdout);
}
int main(int argc, char** argv) {
  if (argc > 1) secs = atof(argv[1]);
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  nsm = print_env("sustained");
  CK(cudaMalloc(&d_src, 65536)); CK(cudaMalloc(&d_sink, 64)); CK(cudaMalloc(&d_tm, 64)); CK(cudaMalloc(&d_big, kBig)); CK(cudaMemset(d_big, 0x3c, kBig));
  std::vector<uint32_t> s(16384); uint32_t x = 1; for (auto& v : s) { x = x * 1664525u + 1013904223u; v = (x & 0xBFFFBFFFu); v = (x >> 3) ^ (x << 7); v &= 0x3F7F3F7Fu; }
  CK(cudaMemcpy(d_src, s.data(), 65536, cudaMemcpyHostToDevice));
  phase<BF16, false>(); phase<BF16, true>(); phase<E4M3_ACC16, true>(); phase<MXF8, false>(); phase<MXF8, true>(); phase<NVF4, false>(); phase<NVF4, true>(); phase<I8, true>();
  return 0;
}
