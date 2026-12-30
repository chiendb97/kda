// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// convert.cu: what the low-precision conversions of sm_120a compute, for every input code, against a host model.
//   up:   FP4 (E2M1) and FP8 (E4M3) pairs to BF16 pairs, plain and with a UE8M0 scale per element (.scaled::n2::ue8m0)
//   down: BF16 pairs to E2M1, E4M3 and UE8M0
//   nv:   every finite E2M1 code times every finite E4M3 scale in BF16, as an NVFP4 weight is dequantized
//   s2f6: the MXINT8 element (PTX 9.1; sm_120a and sm_121a, not sm_120f): two's complement int8 / 64, to and from BF16
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o convert convert.cu      (CUDA >= 13.2)
#include <cmath>
#include "micro.cuh"

enum { UP4, UP4S, UP8S, DN4, DN8, DNS_RP, DNS_RZ, NV, UPI, UPIS, DNI, OPS };
static const char* const kOp[OPS] = {"e2m1x2 -> bf16x2", "e2m1x2 -> bf16x2 scaled n2", "e4m3x2 -> bf16x2 scaled n2", "bf16x2 -> e2m1x2 rn satfinite",
                                     "bf16x2 -> e4m3x2 rn satfinite", "bf16x2 -> ue8m0x2 rp satfinite", "bf16x2 -> ue8m0x2 rz satfinite",
                                     "e2m1x2 * e4m3 scale in bf16", "s2f6x2 -> bf16x2", "s2f6x2 -> bf16x2 scaled n2", "bf16x2 -> s2f6x2 rn satfinite"};
template <int OP> __global__ void k(uint32_t* out, uint32_t n) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    uint32_t r = 0;  // i holds the code in its low bits and, for scaled forms, the scale byte above it
    if (OP == UP4) asm volatile("{ .reg .b8 q; cvt.u8.u32 q, %1; cvt.rn.bf16x2.e2m1x2 %0, q; }" : "=r"(r) : "r"(i));
    if (OP == UP4S) asm volatile("{ .reg .b8 q; .reg .b16 s; cvt.u8.u32 q, %1; cvt.u16.u32 s, %2; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0, q, s; }"
                                 : "=r"(r) : "r"(i & 255), "r"(((i >> 8 & 255) << 8) | (255 - (i >> 8 & 255))));
    if (OP == UP8S) asm volatile("{ .reg .b16 h, s; cvt.u16.u32 h, %1; cvt.u16.u32 s, %2; cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, h, s; }"
                                 : "=r"(r) : "r"((i & 255) * 0x101), "r"(((i >> 8 & 255) << 8) | (255 - (i >> 8 & 255))));
    const uint32_t pair = (i << 16) | (i ^ 0x8000u);  // upper half the code itself, lower half its negative
    if (OP == DN4) asm volatile("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.bf16x2 q, %1; cvt.u32.u8 %0, q; }" : "=r"(r) : "r"(pair));
    if (OP == DN8) asm volatile("{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.bf16x2 h, %1; cvt.u32.u16 %0, h; }" : "=r"(r) : "r"(pair));
    if (OP == DNS_RP) asm volatile("{ .reg .b16 h; cvt.rp.satfinite.ue8m0x2.bf16x2 h, %1; cvt.u32.u16 %0, h; }" : "=r"(r) : "r"(pair));
    if (OP == DNS_RZ) asm volatile("{ .reg .b16 h; cvt.rz.satfinite.ue8m0x2.bf16x2 h, %1; cvt.u32.u16 %0, h; }" : "=r"(r) : "r"(pair));
    if (OP == NV) asm volatile("{ .reg .b8 q; .reg .b16 s; .reg .b32 v, f; cvt.u8.u32 q, %1; cvt.u16.u32 s, %2; cvt.rn.bf16x2.e2m1x2 v, q; "
                               "cvt.rn.bf16x2.e4m3x2 f, s; mul.rn.bf16x2 %0, v, f; }" : "=r"(r) : "r"(i & 255), "r"((i >> 8 & 255) * 0x101));
    if (OP == UPI) asm volatile("{ .reg .b16 h; cvt.u16.u32 h, %1; cvt.rn.bf16x2.s2f6x2 %0, h; }" : "=r"(r) : "r"(i));
    if (OP == UPIS) asm volatile("{ .reg .b16 h, s; cvt.u16.u32 h, %1; cvt.u16.u32 s, %2; cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 %0, h, s; }"
                                 : "=r"(r) : "r"((i & 255) * 0x101), "r"(((i >> 8 & 255) << 8) | (255 - (i >> 8 & 255))));
    if (OP == DNI) asm volatile("{ .reg .b16 h; cvt.rn.satfinite.s2f6x2.bf16x2 h, %1; cvt.u32.u16 %0, h; }" : "=r"(r) : "r"(pair));
    out[i] = r;
  }
}
static float bf(uint32_t b) { b = (b & 0xFFFF) << 16; float f; memcpy(&f, &b, 4); return f; }
static double e2m1(int c) { const double m[8] = {0, .5, 1, 1.5, 2, 3, 4, 6}; return c & 8 ? -m[c & 7] : m[c & 7]; }
static double e4m3(int c) {
  const int e = c >> 3 & 15, m = c & 7;
  if (e == 15 && m == 7) return NAN;
  const double v = e ? std::ldexp(1 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
  return c & 128 ? -v : v;
}
static bool same(double want, float got) { return std::isnan(want) ? std::isnan(got) : (float)want == got && std::signbit(want) == std::signbit(got); }
// nearest representable magnitude, ties to the even code, saturating; codes 0..n-1 ascend
template <class F> int nearest(double x, int n, F value) {
  x = std::fabs(x);
  int best = 0;
  for (int c = 1; c < n; ++c) { const double d = std::fabs(value(c) - x), b = std::fabs(value(best) - x); if (d < b || (d == b && c % 2 == 0)) best = c; }
  return x >= value(n - 1) ? n - 1 : best;
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("convert");
  uint32_t* d; std::vector<uint32_t> h(65536);
  CK(cudaMalloc(&d, 65536 * 4));
  auto run = [&](auto kernel, int n) { kernel<<<128, 128>>>(d, n); CK(cudaGetLastError()); CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); };
  auto report = [&](int op, int n, long bad, const char* note) { printf("%-32s %6d inputs, %5ld differ from the model  %s\n", kOp[op], n, bad, note); };
  long bad = 0, sub = 0;
  run(k<UP4>, 256);
  for (int i = 0; i < 256; ++i) bad += !same(e2m1(i & 15), bf(h[i])) + !same(e2m1(i >> 4), bf(h[i] >> 16));
  report(UP4, 256, bad, "low nibble to the low half");
  for (int op : {UP4S, UP8S}) {
    op == UP4S ? run(k<UP4S>, 65536) : run(k<UP8S>, 65536);
    bad = sub = 0; long over = 0, nan = 0;
    for (int i = 0; i < 65536; ++i)
      for (int half = 0; half < 2; ++half) {
        const int s = half ? i >> 8 : 255 - (i >> 8);  // scale byte of this half
        const double v = op == UP8S ? e4m3(i & 255) : e2m1(half ? i >> 4 & 15 : i & 15), want = s == 255 ? NAN : v * std::ldexp(1.0, s - 127);
        const float got = bf(half ? h[i] >> 16 : h[i]);
        if (std::isnan(want)) nan += !std::isnan(got);
        else if (std::fabs(want) >= std::ldexp(1.0, 128)) over += !std::isinf(got);
        else if (want != 0 && std::fabs(want) < std::ldexp(1.0, -126)) sub += (float)want != got;
        else bad += !same(want, got);
      }
    printf("%-32s %6d inputs, %5ld normal results differ; subnormal results not exact %ld, NaN scale or code not NaN %ld, overflow not Inf %ld\n", kOp[op], 65536 * 2, bad, sub, nan, over);
  }
  for (int op : {DN4, DN8}) {
    op == DN4 ? run(k<DN4>, 65536) : run(k<DN8>, 65536);
    bad = 0; uint32_t nanout = 0;
    for (int i = 0; i < 65536; ++i) {
      const float x = bf(i);
      const int hi = op == DN4 ? h[i] >> 4 & 15 : h[i] >> 8 & 255, lo = op == DN4 ? h[i] & 15 : h[i] & 255, sign = op == DN4 ? 8 : 128;
      if (std::isnan(x)) { nanout = h[i]; continue; }
      const int c = op == DN4 ? nearest(x, 8, e2m1) : nearest(x, 127, e4m3), want = c | (i >> 15 ? sign : 0);
      bad += (hi != want) + (lo != (want ^ sign));
    }
    char note[96]; snprintf(note, sizeof note, "nearest, ties to even, saturating; NaN gives 0x%x", nanout);
    report(op, 65536, bad, note);
  }
  for (int op : {DNS_RP, DNS_RZ}) {
    op == DNS_RP ? run(k<DNS_RP>, 65536) : run(k<DNS_RZ>, 65536);
    bad = 0;
    for (int i = 0x0080; i < 0x7F80; ++i) {  // positive normal inputs
      int e; const double m = std::frexp((double)bf(i), &e);  // x = m 2^e, m in [0.5, 1)
      const int up = e - 1 + 127 + (op == DNS_RP && m > 0.5);
      bad += (int)(h[i] >> 8 & 255) != std::min(up, 254);
    }
    char note[160]; snprintf(note, sizeof note, "positive normals; +0 gives 0x%02x, -1 0x%02x, +Inf 0x%02x, NaN 0x%02x", h[0] >> 8 & 255, h[0xBF80] >> 8 & 255, h[0x7F80] >> 8 & 255, h[0x7FC0] >> 8 & 255);
    report(op, 0x7F80 - 0x80, bad, note);
  }
  run(k<NV>, 65536); bad = 0;
  for (int i = 0; i < 65536; ++i) { const double s = e4m3(i >> 8); if (!std::isnan(s)) bad += !same(e2m1(i & 15) * s, bf(h[i])) + !same(e2m1(i >> 4 & 15) * s, bf(h[i] >> 16)); }
  report(NV, 65536, bad, "exact products");
  auto s2f6 = [](int c) { return (double)(int8_t)c / 64; };
  run(k<UPI>, 65536); bad = 0;
  for (int i = 0; i < 65536; ++i) bad += !same(s2f6(i & 255), bf(h[i])) + !same(s2f6(i >> 8), bf(h[i] >> 16));
  report(UPI, 65536, bad, "int8 / 64, low byte to the low half");
  run(k<UPIS>, 65536); bad = sub = 0; long nan = 0;
  for (int i = 0; i < 65536; ++i)
    for (int half = 0; half < 2; ++half) {
      const int s = half ? i >> 8 : 255 - (i >> 8);
      const double want = s == 255 ? NAN : s2f6(i & 255) * std::ldexp(1.0, s - 127);
      const float got = bf(half ? h[i] >> 16 : h[i]);
      if (std::isnan(want)) nan += !std::isnan(got);
      else if (want != 0 && std::fabs(want) < std::ldexp(1.0, -126)) sub += (float)want != got;
      else bad += !same(want, got);
    }
  printf("%-32s %6d inputs, %5ld normal results differ; subnormal results not exact %ld, NaN scale not NaN %ld\n", kOp[UPIS], 65536 * 2, bad, sub, nan);
  run(k<DNI>, 65536); bad = 0; uint32_t nanout = 0;
  for (int i = 0; i < 65536; ++i) {
    const float x = bf(i);
    if (std::isnan(x)) { nanout = h[i]; continue; }
    auto q = [](double v) { return (int)std::min(127.0, std::max(-128.0, std::nearbyint(v * 64))); };
    bad += ((int)(int8_t)(h[i] >> 8 & 255) != q(x)) + ((int)(int8_t)(h[i] & 255) != q(-(double)x));
  }
  char note2[96]; snprintf(note2, sizeof note2, "round(64 x), ties to even, clamped to -128..127; NaN gives 0x%x", nanout);
  report(DNI, 65536, bad, note2);
  return 0;
}
