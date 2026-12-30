// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// w4a16.cu: the price of dequantizing 4-bit weights to BF16 inside the MMA loop.
// One CTA of 8 warps runs m16n8k16 MMAs with all other operands in registers. Every B fragment (8 columns x 16 K) is rebuilt
// from a packed 4-bit word per lane, by one of the routes below, and then used by R row tiles of 16.
// The BF16 MMA takes 8 cycles on GeForce; the FP16 MMA with FP16 accumulators takes 4 and stands in for boards on which both do.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o w4a16 w4a16.cu        (CUDA >= 13.2)
#include "micro.cuh"

enum Route { NONE, INT4_BITS, FP4_BITS, MXFP4_CVT, NVFP4_CVT, ROUTES };
static const char* const kRoute[ROUTES] = {"none (B in registers)", "INT4: mask, or, fma.bf16x2", "FP4: shift, mask, mul.bf16x2",
                                           "MXFP4: scaled cvt", "NVFP4: cvt, mul.bf16x2"};
DEVI uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t r; asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }

// Eight values of one lane (two K steps of 16) from word w; s: the packed scale of the block
template <int ROUTE> DEVI void dequant(uint32_t w, uint32_t s, uint32_t (&b)[4]) {
  if constexpr (ROUTE == NONE) {
    b[0] = b[1] = b[2] = b[3] = w;
  } else if constexpr (ROUTE == INT4_BITS) {  // 0x43xx is 128 + x in BF16; subtract 128 + zero point, times the scale
#pragma unroll
    for (int i = 0; i < 4; ++i)
      asm volatile("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(b[i]) : "r"((w >> 4 * i & 0x000F000Fu) | 0x43004300u), "r"(s), "r"(s ^ 0x80008000u));
  } else if constexpr (ROUTE == FP4_BITS) {  // sign to bit 15, exponent and mantissa to bits 8..6; the scale carries 2^126
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = hmul2((w << 4 * i & 0x80008000u) | ((w << 4 * i) >> 6 & 0x01C001C0u), s);
  } else if constexpr (ROUTE == MXFP4_CVT) {  // one UE8M0 byte per 32 values of K
    asm volatile("{ .reg .b8 q0, q1, q2, q3; .reg .b16 f, u; .reg .b32 d; mov.b32 {q0, q1, q2, q3}, %4; prmt.b32 d, %5, 0, 0x0000; mov.b32 {f, u}, d;"
                 "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0, q0, f; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %1, q1, f;"
                 "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %2, q2, f; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %3, q3, f; }"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(w), "r"(s));
  } else {  // NVFP4: one E4M3 byte per 16 values of K, exact in BF16
    uint32_t v[4], f[2];
    asm volatile("{ .reg .b8 q0, q1, q2, q3; mov.b32 {q0, q1, q2, q3}, %4; cvt.rn.bf16x2.e2m1x2 %0, q0; cvt.rn.bf16x2.e2m1x2 %1, q1;"
                 "cvt.rn.bf16x2.e2m1x2 %2, q2; cvt.rn.bf16x2.e2m1x2 %3, q3; }" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(w));
    asm volatile("{ .reg .b16 f0, f1; .reg .b32 d; prmt.b32 d, %2, 0, 0x1100; mov.b32 {f0, f1}, d; cvt.rn.bf16x2.e4m3x2 %0, f0; cvt.rn.bf16x2.e4m3x2 %1, f1; }"
                 : "=r"(f[0]), "=r"(f[1]) : "r"(s));
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = hmul2(v[i], f[i >> 1]);
  }
}

template <int KIND, int ROUTE, int R> __global__ void __launch_bounds__(256, 1) k(long long* out, uint32_t* sink, const uint32_t* src, int iters) {
  uint32_t q[4], sc[4], a[R][2][4], c[R][4][4], acc = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) { q[j] = src[threadIdx.x * 8 + j]; sc[j] = src[threadIdx.x * 8 + 4 + j]; }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      a[r][0][i] = src[threadIdx.x + r * 8 + i]; a[r][1][i] = src[threadIdx.x + r * 8 + 4 + i];
#pragma unroll
      for (int j = 0; j < 4; ++j) c[r][j][i] = 0;
    }
  __syncthreads();
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it)
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // four tiles of 8 columns
      uint32_t b[4];
      dequant<ROUTE>(q[j], sc[j], b);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint32_t bk[2] = {b[2 * kk], b[2 * kk + 1]};
#pragma unroll
        for (int r = 0; r < R; ++r) mma_op<KIND>(c[r][j], a[r][kk], bk);
      }
      q[j] += 0x9E3779B9u; sc[j] += 0x01010101u;  // the next word and scale, so that nothing can be moved out of the loop
    }
  __syncthreads();
  const long long t1 = clock64();
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc ^= c[r][j][i];
  if (acc == 0x12345678u) sink[0] = acc;
  if (threadIdx.x == 0) out[0] = t1 - t0;
}

template <int KIND, int ROUTE, int R> double cycles_per_mma(long long* d, uint32_t* sink, const uint32_t* src) {
  const int iters = 20000 / R;
  long long best = 1LL << 60, h;
  for (int rep = 0; rep < 5; ++rep) {
    k<KIND, ROUTE, R><<<1, 256>>>(d, sink, src, iters);
    CK(cudaGetLastError());
    CK(cudaMemcpy(&h, d, sizeof h, cudaMemcpyDeviceToHost));
    best = std::min(best, h);
  }
  return (double)best / ((double)iters * 4 * 2 * R * 8);
}
template <int KIND, int ROUTE> void row(long long* d, uint32_t* sink, const uint32_t* src, double (&base)[3]) {
  const double v[3] = {cycles_per_mma<KIND, ROUTE, 1>(d, sink, src), cycles_per_mma<KIND, ROUTE, 2>(d, sink, src), cycles_per_mma<KIND, ROUTE, 4>(d, sink, src)};
  if (ROUTE == NONE) for (int i = 0; i < 3; ++i) base[i] = v[i];
  printf("%-16s %-30s %5.2f (x%.2f) | %5.2f (x%.2f) | %5.2f (x%.2f)\n", kKindName[KIND], kRoute[ROUTE], v[0], v[0] / base[0], v[1], v[1] / base[1], v[2], v[2] / base[2]);
}
template <int KIND> void table(long long* d, uint32_t* sink, const uint32_t* src) {
  double base[3];
  row<KIND, NONE>(d, sink, src, base); row<KIND, INT4_BITS>(d, sink, src, base); row<KIND, FP4_BITS>(d, sink, src, base);
  row<KIND, MXFP4_CVT>(d, sink, src, base); row<KIND, NVFP4_CVT>(d, sink, src, base);
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("w4a16");
  long long* d; uint32_t *sink, *src;
  CK(cudaMalloc(&d, 64)); CK(cudaMalloc(&sink, 64)); CK(cudaMalloc(&src, 16384 * 4));
  std::vector<uint32_t> h(16384); for (auto& x : h) x = rand() * 2654435761u;
  CK(cudaMemcpy(src, h.data(), 16384 * 4, cudaMemcpyHostToDevice));
  printf("cycles per m16n8k16 MMA per SM (against no dequantization); one B fragment used by 1 | 2 | 4 row tiles of 16\n");
  table<BF16>(d, sink, src);
  table<F16_ACC16>(d, sink, src);
  return 0;
}
