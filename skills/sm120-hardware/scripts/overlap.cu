// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// overlap.cu: what does other work cost beside a saturating mma.sync stream on one SM?
// One CTA of 16 warps. Warps 0-7 (two per SM sub-partition) run mma.sync on register operands, 4 accumulator chains
// each; warps 8-15 run one of the works below. Each runs alone, then both together, sized to take equally long alone.
// The second part repeats this for five CUDA-core instructions at a chosen density (warp instructions per clock per SM) and
// prints the exposed fraction: the share of the shorter side's time that the overlap does not hide.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o overlap overlap.cu
#include "micro.cuh"

enum Work { W_NONE = 0, W_FFMA, W_IMAD, W_LOP, W_EX2, W_RSQ, W_LDSM, W_LDS, W_DEQ, W_CVT, WORKS };
enum Dense { D_FFMA = 100, D_IADD = 200, D_LOP = 300, D_IMAD = 400, D_HFMA = 500 };  // + chains per worker warp
static const char* const kWork[WORKS] = {"none", "FFMA", "IMAD", "LOP3/SHF", "MUFU.EX2", "MUFU.RSQ", "ldmatrix.x4", "LDS.128", "int4->bf16 dequant", "fp4->bf16 cvt"};

template <int KIND, int WORK>
__global__ void __launch_bounds__(512, 1) k_overlap(long long* out, uint32_t* sink, int do_mma, int nm, int nw, const uint32_t* src, float fa, float fb) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = smem_u32(sm), lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t* s4 = (uint32_t*)sm;
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) s4[i] = src[i & 16383];
  uint32_t acc = 0;
  __syncthreads();
  if (warp < 8) {
    if (do_mma) {
      uint32_t a[4][4], b[4][2], c[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int r = 0; r < 4; ++r) { a[j][r] = src[(threadIdx.x * 24 + j * 6 + r) & 16383]; c[j][r] = 0; }
        b[j][0] = src[(threadIdx.x * 24 + j * 6 + 4) & 16383]; b[j][1] = src[(threadIdx.x * 24 + j * 6 + 5) & 16383];
      }
      const uint32_t one = KIND == NVF4 ? 0x38383838u : 0x7F7F7F7Fu;
      __syncwarp();
      const long long t0 = clock64();
#pragma unroll 1
      for (int i = 0; i < nm; ++i)
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int j = 0; j < 4; ++j) mma_op<KIND>(c[j], a[j], b[j], one, one);
#pragma unroll
      for (int j = 0; j < 4; ++j) acc ^= c[j][0] ^ c[j][1] ^ c[j][2] ^ c[j][3];
      __syncwarp();
      if (acc == 0x12345678u) sink[0] = acc;
      const long long t1 = clock64();
      if (lane == 0) { out[2 * warp] = t0; out[2 * warp + 1] = t1; }
    }
  } else if (WORK != W_NONE && nw) {
    __syncwarp();
    const long long t0 = clock64();
    if (WORK == W_FFMA || WORK == W_EX2 || WORK == W_RSQ) {
      float x[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = (threadIdx.x + j) * 1e-3f + 1.f;
#pragma unroll 4
      for (int i = 0; i < nw; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (WORK == W_FFMA) x[j] = fmaf(x[j], fa, fb);
          else if (WORK == W_EX2) asm volatile("{ .reg .f32 t; neg.f32 t, %0; ex2.approx.ftz.f32 %0, t; }" : "+f"(x[j]));
          else asm volatile("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(x[j]));
        }
#pragma unroll
      for (int j = 0; j < 8; ++j) acc ^= __float_as_uint(x[j]);
    } else if (WORK == W_IMAD || WORK == W_LOP || WORK == W_CVT) {
      uint32_t x[8]; const uint32_t p = __float_as_uint(fa), q = __float_as_uint(fb);
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = threadIdx.x * 7 + j;
#pragma unroll 4
      for (int i = 0; i < nw; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (WORK == W_CVT)  // two FP4 values to BF16, times a UE8M0 scale: one instruction
            asm volatile("{ .reg .b8 v; .reg .b16 s; cvt.u8.u32 v, %0; cvt.u16.u32 s, %1; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0, v, s; }"
                         : "+r"(x[j]) : "r"(p));
          else x[j] = WORK == W_IMAD ? x[j] * p + q : (x[j] >> 3) ^ (x[j] & p) ^ q;
        }
#pragma unroll
      for (int j = 0; j < 8; ++j) acc ^= x[j];
    } else if (WORK == W_LDSM || WORK == W_LDS) {
      const uint32_t m = lane >> 3, r = lane & 7, r0 = ((warp & 7) * 16) & 127;
      uint32_t p = WORK == W_LDSM ? base + (r0 + r + 8 * (m & 1)) * 128 + ((16 * (m >> 1)) ^ (r << 4)) : base + (warp & 7) * 2048 + lane * 16;
#pragma unroll 1  // unrolled copies would repeat an address, and ptxas merges repeated ldmatrix
      for (int i = 0; i < nw; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t v[4];
          if (WORK == W_LDSM) ldm_x4(p ^ (32 * j), v);
          else asm volatile("ld.volatile.shared.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(p + 512 * j) : "memory");
          acc ^= v[0] ^ v[1]; acc ^= v[2] ^ v[3];
        }
    } else if (WORK == W_DEQ) {  // unsigned int4 -> bf16x2 through the 0x4300 (128.0) trick, scale by HFMA2-style fma
      uint32_t w[4], s[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) { w[j] = threadIdx.x * 0x9E3779B9u + j; s[j] = 0; }
#pragma unroll 2
      for (int i = 0; i < nw; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t lo = (w[j] & 0x000F000Fu) | 0x43004300u, hi = ((w[j] >> 4) & 0x000F000Fu) | 0x43004300u;
          asm volatile("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(lo) : "r"(lo), "r"(0x3F803F80u), "r"(0xC308C308u));
          asm volatile("fma.rn.bf16x2 %0, %1, %2, %0;" : "+r"(s[j]) : "r"(lo), "r"(hi));
          w[j] = (w[j] >> 1) ^ s[j];
        }
#pragma unroll
      for (int j = 0; j < 4; ++j) acc ^= w[j] ^ s[j];
    }
    if (WORK >= 100) {
      constexpr int CH = WORK % 100 ? WORK % 100 : 1, KD = WORK / 100 * 100;
      uint32_t x[CH]; float f[CH]; const uint32_t p = __float_as_uint(fa);
#pragma unroll
      for (int j = 0; j < CH; ++j) { x[j] = threadIdx.x * 7 + j; f[j] = threadIdx.x * 1e-3f + j; }
#pragma unroll 1
      for (int i = 0; i < nw; ++i)
#pragma unroll
        for (int u = 0; u < 32; ++u)
#pragma unroll
          for (int j = 0; j < CH; ++j) {
            if (KD == D_FFMA) asm volatile("fma.rn.ftz.f32 %0, %0, %1, %2;" : "+f"(f[j]) : "f"(fa), "f"(fb));
            if (KD == D_IADD) asm volatile("add.u32 %0, %0, %1;" : "+r"(x[j]) : "r"(x[(j + 1) % CH]));
            if (KD == D_LOP) asm volatile("shf.l.wrap.b32 %0, %0, %1, 7;" : "+r"(x[j]) : "r"(p));
            if (KD == D_IMAD) asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x[j]) : "r"(p), "r"(x[(j + 1) % CH]));
            if (KD == D_HFMA) asm volatile("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(x[j]) : "r"(p), "r"(x[(j + 1) % CH]));
          }
#pragma unroll
      for (int j = 0; j < CH; ++j) acc ^= x[j] ^ __float_as_uint(f[j]);
    }
    __syncwarp();
    if (acc == 0x12345678u) sink[1] = acc;
    const long long t1 = clock64();
    if (lane == 0) { out[2 * warp] = t0; out[2 * warp + 1] = t1; }
  }
}
struct R { double mma, wrk, tot; };
static long long* d_out; static uint32_t *d_sink, *d_src;
template <int KIND, int WORK> R once(int do_mma, int nm, int nw) {
  auto k = k_overlap<KIND, WORK>;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768));
  std::vector<double> a, b, t;
  for (int rep = 0; rep < 7; ++rep) {
    long long h[32] = {0};
    CK(cudaMemset(d_out, 0, sizeof h));
    k<<<1, 512, 32768>>>(d_out, d_sink, do_mma, nm, nw, d_src, 0.9999f, 1e-4f);
    CK(cudaGetLastError()); CK(cudaMemcpy(h, d_out, sizeof h, cudaMemcpyDeviceToHost));
    auto span = [&](int lo, int hi) { long long s = LLONG_MAX, e = 0; for (int w = lo; w < hi; ++w) if (h[2 * w + 1]) { s = std::min(s, h[2 * w]); e = std::max(e, h[2 * w + 1]); } return e ? double(e - s) : 0.0; };
    a.push_back(span(0, 8)); b.push_back(span(8, 16)); t.push_back(span(0, 16));
  }
  return {stat_of(a).med, stat_of(b).med, stat_of(t).med};
}
template <int KIND, int WORK> void pair() {
  const int nm = KIND == BF16 || KIND == E4M3 ? 256 : 512;  // ~260 k cycles alone
  const R m = once<KIND, WORK>(1, nm, 0);
  int nw = 256; R w = once<KIND, WORK>(0, 0, nw);
  nw = std::max(8, (int)(nw * m.mma / w.wrk) / 8 * 8); w = once<KIND, WORK>(0, 0, nw);
  const R both = once<KIND, WORK>(1, nm, nw);
  const double ops = WORK == W_LDSM || WORK == W_LDS ? 4.0 * 512 : WORK == W_DEQ ? 4.0 * 32 : 8.0 * 32;
  printf("%-22s + %-19s alone: %5.2f cycles per MMA, %6.1f %-15s | together: MMA x%.3f, work x%.3f, span / max %.2f, / sum %.2f\n", kKindName[KIND], kWork[WORK],
         m.mma / (nm * 16.0 * 8), ops * nw * 8 / w.wrk, WORK == W_LDSM || WORK == W_LDS ? "B/clk/SM" : WORK == W_DEQ ? "words/clk/SM" : "lane ops/clk/SM",
         both.mma / m.mma, both.wrk / w.wrk, both.tot / std::max(m.mma, w.wrk), both.tot / (m.mma + w.wrk));
  fflush(stdout);
}
// Work X at a chosen density: X warp instructions per clock per SM alone, and how much of the shorter side is not hidden.
template <int KIND, int WORK> void dense(const char* nm_) {
  constexpr int CH = WORK % 100;
  const int nm = KIND == BF16 ? 256 : 512;
  const R m = once<KIND, WORK>(1, nm, 0);
  int nw = 64; R w = once<KIND, WORK>(0, 0, nw);
  nw = std::max(4, (int)(nw * m.mma / w.wrk)); w = once<KIND, WORK>(0, 0, nw);
  const R b = once<KIND, WORK>(1, nm, nw);
  printf("density %-22s + %-6s %5.2f warp instr/clk/SM | MMA x%.3f, work x%.3f, exposed fraction %.2f\n", kKindName[KIND], nm_, 32.0 * CH * nw * 8 / w.wrk,
         b.mma / m.mma, b.wrk / w.wrk, (b.tot - std::max(m.mma, w.wrk)) / std::min(m.mma, w.wrk));
  fflush(stdout);
}
template <int KIND> void densities() {
  dense<KIND, D_FFMA + 1>("FFMA"); dense<KIND, D_FFMA + 2>("FFMA"); dense<KIND, D_FFMA + 3>("FFMA"); dense<KIND, D_FFMA + 4>("FFMA");
  dense<KIND, D_IADD + 1>("IADD"); dense<KIND, D_IADD + 2>("IADD"); dense<KIND, D_IADD + 4>("IADD");
  dense<KIND, D_LOP + 1>("SHF"); dense<KIND, D_LOP + 2>("SHF"); dense<KIND, D_LOP + 4>("SHF");
  dense<KIND, D_IMAD + 1>("IMAD"); dense<KIND, D_IMAD + 4>("IMAD"); dense<KIND, D_HFMA + 1>("HFMA2"); dense<KIND, D_HFMA + 4>("HFMA2");
}
template <int KIND, int W0 = 1> void all() { pair<KIND, W0>(); if constexpr (W0 + 1 < WORKS) all<KIND, W0 + 1>(); }
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("overlap");
  CK(cudaMalloc(&d_out, 256)); CK(cudaMalloc(&d_sink, 64)); CK(cudaMalloc(&d_src, 65536));
  std::vector<uint32_t> s(16384); uint32_t x = 12345; for (auto& v : s) { x = x * 1664525u + 1013904223u; v = (x & 0x807F807Fu) | 0x3F003F00u; }
  CK(cudaMemcpy(d_src, s.data(), 65536, cudaMemcpyHostToDevice));
  all<BF16>(); all<MXF8>(); all<NVF4>();
  densities<BF16>(); densities<MXF8>();
  return 0;
}
