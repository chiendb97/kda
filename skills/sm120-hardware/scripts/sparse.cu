// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// sparse.cu: throughput and dependent latency of the 2:4 structured-sparse MMA (mma.sp::ordered_metadata) on sm_120, per
// kind. A holds the two nonzeros of every group of four, so K is twice the K of the dense MMA with the same registers.
//   rate:  slope between two iteration counts of 4 independent accumulator chains per warp, operands in registers, as
//          mma_kinds.cu; then all SMs for ~20 ms. "effective" counts the zeros as work, as NVIDIA's sparse TFLOPS do.
// The metadata 0x44444444 names positions 0 and 1 of every group: valid and ordered. Timing only: no value is checked.
// The sparse mxf4 and mxf4nvf4 kinds need sm_120a or sm_121a (not sm_120f).
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o sparse sparse.cu
#include "micro.cuh"

enum { SP_BF16 = 0, SP_F16_ACC16, SP_TF32, SP_E4M3, SP_E4M3_ACC16, SP_MXF8, SP_MXF8F4, SP_MXF4, SP_NVF4, SP_S8, SPK };
static const char* const kN[SPK] = {"bf16 k32, f32 acc", "f16 k32, f16 acc", "tf32 k16", "e4m3 k64, f32 acc", "kind::f8f6f4 e4m3 k64, f16 acc",
                                    "mxf8f6f4 e4m3 x e4m3 k64", "mxf8f6f4 e4m3 x e2m1 k64", "mxf4 2X k128", "mxf4nvf4 4X ue4m3 k128", "s8 k64"};
constexpr int kK[SPK] = {32, 32, 16, 64, 64, 64, 64, 128, 128, 64};
#define SP_F32_(op)                                                                                                   \
  asm volatile("mma.sp::ordered_metadata.sync.aligned." op " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0;" \
               : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)                                                               \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(meta))
#define SP_BS_(op)                                                                                                    \
  asm volatile("mma.sp::ordered_metadata.sync.aligned." op                                                           \
               " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0,%13,{0,0},%14,{0,0};"                \
               : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)                                                               \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(meta), "r"(sa), "r"(sb))
template <int KIND> DEVI void sp(uint32_t (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[4], uint32_t sa, uint32_t sb) {
  const uint32_t meta = 0x44444444u;
  if constexpr (KIND == SP_F16_ACC16) {
    asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7,%8,%9},{%0,%1},%10,0;"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(meta));
  } else if constexpr (KIND == SP_E4M3_ACC16) {
    asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.kind::f8f6f4.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7,%8,%9},{%0,%1},%10,0;"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(meta));
  } else if constexpr (KIND == SP_S8) {
    asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0;"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(meta));
  } else {
    float f0 = __uint_as_float(c[0]), f1 = __uint_as_float(c[1]), f2 = __uint_as_float(c[2]), f3 = __uint_as_float(c[3]);
    if constexpr (KIND == SP_BF16) SP_F32_("m16n8k32.row.col.f32.bf16.bf16.f32");
    if constexpr (KIND == SP_TF32) SP_F32_("m16n8k16.row.col.f32.tf32.tf32.f32");
    if constexpr (KIND == SP_E4M3) SP_F32_("m16n8k64.row.col.f32.e4m3.e4m3.f32");
    if constexpr (KIND == SP_MXF8) SP_BS_("m16n8k64.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0");
    if constexpr (KIND == SP_MXF8F4) SP_BS_("m16n8k64.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0");
    if constexpr (KIND == SP_MXF4) SP_BS_("m16n8k128.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0");
    if constexpr (KIND == SP_NVF4) SP_BS_("m16n8k128.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3");
    c[0] = __float_as_uint(f0); c[1] = __float_as_uint(f1); c[2] = __float_as_uint(f2); c[3] = __float_as_uint(f3);
  }
}
template <int KIND, int CH> __global__ void k_rate(int iters, const uint32_t* src, long long* span, uint32_t* sink, unsigned long long* tm) {
  uint32_t a[CH][4], b[CH][4], c[CH][4], sa = 0x7F7F7F7Fu, sb = 0x7F7F7F7Fu;
  if (KIND == SP_NVF4) sa = sb = 0x38383838u;
#pragma unroll
  for (int j = 0; j < CH; ++j)
#pragma unroll
    for (int r = 0; r < 4; ++r) {   // moderate finite values in every type: FP4 in bits 5:2 of a byte is also a valid FP8
      a[j][r] = src[(threadIdx.x * 32 + j * 8 + r) & 16383] & 0x3C3C3C3Cu; b[j][r] = src[(threadIdx.x * 32 + j * 8 + 4 + r) & 16383] & 0x3C3C3C3Cu; c[j][r] = 0;
    }
  __syncthreads();
  const uint64_t g0 = gtimer(); const long long t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int j = 0; j < CH; ++j) sp<KIND>(c[j], a[j], b[j], sa, sb);
  uint32_t x = 0;
#pragma unroll
  for (int j = 0; j < CH; ++j) x ^= c[j][0] ^ c[j][1] ^ c[j][2] ^ c[j][3];
  __syncwarp();
  if (x == 0x12345678u) sink[0] = x;
  __syncthreads();
  const long long t1 = clock64();
  if (threadIdx.x == 0) { span[blockIdx.x] = t1 - t0; if (tm) { atomicMin(&tm[0], (unsigned long long)g0); atomicMax(&tm[1], (unsigned long long)gtimer()); } }
}
static long long* d_span; static uint32_t *d_sink, *d_src; static unsigned long long* d_tm;
template <int KIND, int CH> double cycles(int warps, int it) {
  std::vector<double> v; long long h;
  for (int r = 0; r < 7; ++r) { k_rate<KIND, CH><<<1, warps * 32>>>(it, d_src, d_span, d_sink, nullptr); CK(cudaGetLastError()); CK(cudaMemcpy(&h, d_span, 8, cudaMemcpyDeviceToHost)); v.push_back((double)h); }
  return stat_of(v).med;
}
template <int KIND> void rate(int nsm) {
  auto slope = [&](int w) { return (cycles<KIND, 4>(w, 192) - cycles<KIND, 4>(w, 64)) / (128.0 * 16 * w); };
  const double lat = (cycles<KIND, 1>(1, 192) - cycles<KIND, 1>(1, 64)) / (128.0 * 4), w1 = slope(1), w4 = slope(4), w8 = slope(8), w16 = slope(16);
  const double best = std::min({w4, w8, w16}), macs = 16.0 * 8 * kK[KIND];
  const int it = (int)(20e-3 * 2.5e9 / (w16 * 16 * 16)); std::vector<double> tf;
  for (int r = 0; r < 4; ++r) {
    unsigned long long tm[2] = {~0ull, 0}; CK(cudaMemcpy(d_tm, tm, 16, cudaMemcpyHostToDevice));
    k_rate<KIND, 4><<<nsm, 512>>>(it, d_src, d_span, d_sink, d_tm); CK(cudaGetLastError()); CK(cudaMemcpy(tm, d_tm, 16, cudaMemcpyDeviceToHost));
    if (r) tf.push_back(2 * macs * it * 16 * 16 * nsm / double(tm[1] - tm[0]) / 1e3);
  }
  printf("sparse %-32s latency %5.1f | cycles per MMA per SM, warps 1/4/8/16: %6.2f %6.2f %6.2f %6.2f | %5.0f effective MAC/clk/SM (%4.0f nonzero) | GPU %6.0f effective T%s\n",
         kN[KIND], lat, w1, w4, w8, w16, macs / best, macs / best / 2, stat_of(tf).med, KIND == SP_S8 ? "OPS" : "FLOPS");
  fflush(stdout);
}
template <int K0> void all(int nsm) { rate<K0>(nsm); if constexpr (K0 + 1 < SPK) all<K0 + 1>(nsm); }
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  const int nsm = print_env("sparse");
  CK(cudaMalloc(&d_span, 8 * 1024)); CK(cudaMalloc(&d_sink, 64)); CK(cudaMalloc(&d_src, 65536)); CK(cudaMalloc(&d_tm, 16));
  std::vector<uint32_t> src(16384); uint64_t s = 88172645463325252ull;
  for (auto& v : src) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; v = (uint32_t)(s >> 16); }
  CK(cudaMemcpy(d_src, src.data(), 65536, cudaMemcpyHostToDevice));
  all<0>(nsm);
  return 0;
}
