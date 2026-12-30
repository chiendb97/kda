// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// op_rates.cu: throughput and dependent latency of CUDA-core instructions on one sm_120 SM.
//   rate:    8 warps, 8 interleaved chains x[j] = op(x[j], x[j + 1], p), lane operations per clock per SM (32 = one warp
//            instruction per clock); latency: one warp, one chain, cycles per dependent instruction (loop included).
// Each op is inline PTX; `./op_rates` prints the PTX, and the SASS opcode per kernel comes from cuobjdump.
//   ops 46-48: MXINT8 (S2F6: int8 / 64) conversions, sm_120a and sm_121a only.
//   ops 50-52: packed two-wide FP32 (PTX 8.6, "sm_100 or higher"): two FP32 operations per lane instruction. sm_120 has no
//              FADD2 / FFMA2: ptxas emits two scalar instructions and the moves around them.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o op_rates op_rates.cu
#include "micro.cuh"

#define OPS_F(X)                                                          \
  X(0, "add.ftz.f32 %0, %0, %1;") X(1, "mul.ftz.f32 %0, %0, %1;")         \
  X(2, "fma.rn.ftz.f32 %0, %0, %2, %1;") X(3, "max.ftz.f32 %0, %0, %1;")  \
  X(4, "ex2.approx.ftz.f32 %0, %0;") X(5, "rsqrt.approx.ftz.f32 %0, %0;") \
  X(6, "lg2.approx.ftz.f32 %0, %0;") X(7, "sin.approx.ftz.f32 %0, %0;")   \
  X(8, "tanh.approx.f32 %0, %0;")
#define OPS_U(X)                                                                     \
  X(20, "add.u32 %0, %0, %1;") X(21, "mad.lo.u32 %0, %0, %2, %1;")                   \
  X(22, "lop3.b32 %0, %0, %1, %2, 0xe8;") X(23, "shf.l.wrap.b32 %0, %0, %1, 7;")                \
  X(24, "prmt.b32 %0, %0, %1, 0x6152;") X(25, "popc.b32 %0, %0;")                    \
  X(26, "fma.rn.bf16x2 %0, %0, %2, %1;") X(27, "fma.rn.f16x2 %0, %0, %2, %1;")       \
  X(28, "add.sat.u8x4 %0, %0, %1;") X(29, "mul.lo.u32 %0, %0, %1;")                  \
  X(33, "mad24.lo.u32 %0, %0, %2, %1;") X(34, "mad.hi.u32 %0, %0, %2, %1;")          \
  X(35, "vabsdiff4.u32.u32.u32.add %0, %0, %1, %2;")                                 \
  X(30, "shfl.sync.bfly.b32 %0, %0, 1, -1, -1;")                                     \
  X(31, "{ .reg .b16 h; cvt.u16.u32 h, %0; cvt.rn.bf16x2.e4m3x2 %0, h; }")           \
  X(32, "{ .reg .b16 h; cvt.rp.satfinite.ue8m0x2.bf16x2 h, %0; cvt.u32.u16 %0, h; }")          \
  X(36, "{ .reg .b8 q; cvt.u8.u32 q, %0; cvt.rn.bf16x2.e2m1x2 %0, q; }")                        \
  X(37, "{ .reg .b8 q; .reg .b16 s; cvt.u8.u32 q, %0; cvt.u16.u32 s, %2; "                      \
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0, q, s; }")                                   \
  X(38, "{ .reg .b16 h, s; cvt.u16.u32 h, %0; cvt.u16.u32 s, %2; "                              \
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, h, s; }")                                   \
  X(39, "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.bf16x2 q, %0; cvt.u32.u8 %0, q; }")              \
  X(41, "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.bf16x2 h, %0; cvt.u32.u16 %0, h; }")            \
  X(42, "mul.rn.bf16x2 %0, %0, %1;")                                                             \
  X(43, "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, %0, %1; cvt.u32.u16 %0, h; }")           \
  X(44, "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %0, %1; cvt.u32.u8 %0, q; }")             \
  X(45, "{ .reg .b16 h; cvt.rp.satfinite.ue8m0x2.f32 h, %0, %1; cvt.u32.u16 %0, h; }")       \
  X(46, "{ .reg .b16 h; cvt.u16.u32 h, %0; cvt.rn.bf16x2.s2f6x2 %0, h; }")                      \
  X(47, "{ .reg .b16 h, s; cvt.u16.u32 h, %0; cvt.u16.u32 s, %2; "                              \
        "cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 %0, h, s; }")                                   \
  X(48, "{ .reg .b16 h; cvt.rn.satfinite.s2f6x2.bf16x2 h, %0; cvt.u32.u16 %0, h; }")
#define OPS_L(X) X(50, "add.rn.f32x2 %0, %0, %1;") X(51, "mul.rn.f32x2 %0, %0, %1;") X(52, "fma.rn.f32x2 %0, %0, %2, %1;")
template <int OP> DEVI void opf(float& x, float y, float p) {
#define X(n, s) if constexpr (OP == n) asm volatile(s : "+f"(x) : "f"(y), "f"(p));
  OPS_F(X)
#undef X
  if constexpr (OP == 10) { uint32_t r; asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(x), "f"(y)); x = __uint_as_float(r); }
}
template <int OP> DEVI void opu(uint32_t& x, uint32_t y, uint32_t p) {
#define X(n, s) if constexpr (OP == n) asm volatile(s : "+r"(x) : "r"(y), "r"(p));
  OPS_U(X)
#undef X
}
template <int OP> DEVI void opl(uint64_t& x, uint64_t y, uint64_t p) {
#define X(n, s) if constexpr (OP == n) asm volatile(s : "+l"(x) : "l"(y), "l"(p));
  OPS_L(X)
#undef X
}
template <int OP, int CH>
__global__ void k_op(int iters, long long* span, uint32_t* sink, float p) {
  float f[CH]; uint32_t u[CH]; double d[CH]; uint64_t q[CH];
  const uint64_t pp = ((uint64_t)__float_as_uint(1.f + p) << 32) | __float_as_uint(1.f - p);
#pragma unroll
  for (int j = 0; j < CH; ++j) {
    f[j] = 1.f + (threadIdx.x + j) * p; u[j] = threadIdx.x * 2654435761u + j; d[j] = f[j];
    q[j] = ((uint64_t)__float_as_uint(f[j]) << 32) | __float_as_uint(2.f + j * p);
  }
  __syncthreads();
  const long long t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int j = 0; j < CH; ++j) {
        const int n = (j + 1) % CH;
        if constexpr (OP < 20) opf<OP>(f[j], f[n], p);
        else if constexpr (OP >= 50) opl<OP>(q[j], q[n], pp);
        else if constexpr (OP != 40) opu<OP>(u[j], u[n], __float_as_uint(p));
        else asm volatile("fma.rn.f64 %0, %0, %2, %1;" : "+d"(d[j]) : "d"(d[n]), "d"((double)p));
      }
  uint32_t x = 0;
#pragma unroll
  for (int j = 0; j < CH; ++j) x ^= u[j] ^ __float_as_uint(f[j]) ^ (uint32_t)__double2loint(d[j]) ^ (uint32_t)__double2hiint(d[j]) ^ (uint32_t)q[j] ^ (uint32_t)(q[j] >> 32);
  __syncwarp();
  if (x == 0x12345678u) sink[0] = x;
  __syncthreads();
  const long long t1 = clock64();
  if (threadIdx.x == 0) *span = t1 - t0;
}
static long long* d_span; static uint32_t* d_sink;
template <int OP, int CH> double med(int warps, int it) {
  std::vector<double> v; long long h;
  for (int r = 0; r < 7; ++r) { k_op<OP, CH><<<1, warps * 32>>>(it, d_span, d_sink, 1e-3f); CK(cudaGetLastError()); CK(cudaMemcpy(&h, d_span, 8, cudaMemcpyDeviceToHost)); v.push_back((double)h); }
  return stat_of(v).med;
}
template <int OP> void one(const char* ptx) {
  double best = 0;
  for (int w : {4, 8, 16}) best = std::max(best, 128.0 * 32 * w * 32 / (med<OP, 8>(w, 192) - med<OP, 8>(w, 64)));
  printf("op %2d  %7.1f lane ops/clk/SM  latency %5.1f  %s\n", OP, best, (med<OP, 1>(1, 192) - med<OP, 1>(1, 64)) / 512.0, ptx);
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("op_rates");
  CK(cudaMalloc(&d_span, 64)); CK(cudaMalloc(&d_sink, 64));
#define X(n, s) one<n>(s);
  OPS_F(X) one<10>("cvt.rn.bf16x2.f32 %0, %1, %2;"); OPS_U(X) one<40>("fma.rn.f64 %0, %0, %2, %1;"); OPS_L(X)
#undef X
  printf("ops 50-52 do two FP32 operations per lane instruction\n");
  return 0;
}
