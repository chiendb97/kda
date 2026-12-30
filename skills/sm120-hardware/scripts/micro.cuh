// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// micro.cuh: shared helpers of the sm_120 probes: mma.sync of every kind, ldmatrix, mbarriers, bulk copies, named
// barriers, clocks and host-side statistics. Inline PTX pins the measured instruction; in a kernel prefer the CUDA C++
// forms where they exist (cuda::ptx::mbarrier_*, cuda::ptx::cp_async_bulk, __barrier_sync_count).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
#include <cuda_runtime.h>

#define CK(x)                                                                         \
  do {                                                                                \
    cudaError_t e_ = (x);                                                             \
    if (e_ != cudaSuccess) {                                                          \
      printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      exit(1);                                                                        \
    }                                                                                 \
  } while (0)
#define DEVI __device__ __forceinline__

// First kernel of every program: one cheap launch, so that no timed kernel pays for setting up the context.
__global__ void clocklock_trigger() {}

DEVI uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI uint32_t smid() { uint32_t r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
// f(0), ..., f(N - 1) with the index as a compile-time constant: the scale selectors of an MMA, for one, are immediates
template <int N, class F> DEVI void repeat(F&& f) {
  if constexpr (N > 0) { repeat<N - 1>(f); f(std::integral_constant<int, N - 1>{}); }
}
DEVI bool elect_one() {
  uint32_t p;
  asm volatile("{\n\t.reg .pred P;\n\telect.sync _|P, 0xffffffff;\n\tselp.b32 %0, 1, 0, P;\n}" : "=r"(p));
  return p != 0;
}

// ---------------- mbarrier, proxy fences, named barriers ----------------
DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000; @!p bra W_%=; }"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEVI void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void named_bar_sync(uint32_t id, uint32_t n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI void named_bar_arrive(uint32_t id, uint32_t n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// ---------------- copies into shared memory ----------------
DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// One box of a 2D tensor map at element (x, y); bytes: the size of the box. compute-sanitizer's racecheck does not follow
// tensor copies. With -DRACECHECK a plain copy moves as many bytes to the same place: the accesses and their order stay the
// same, the values do not.
#ifdef RACECHECK
__device__ uint8_t racecheck_src[16384];
#endif
DEVI void tensor_g2s(uint32_t dst, const void* map, int x, int y, uint32_t bytes, uint64_t* bar) {
#ifdef RACECHECK
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(racecheck_src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#else
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
#endif
}
DEVI void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}

// ---------------- ldmatrix ----------------
DEVI void ldm_x4(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}

// ---------------- mma.sync, every kind ----------------
// One warp computes D[16][8] += A[16][K] * B[8][K]^T. Whatever the kind, a row of A or B is 32 bytes, so the fragment
// layout in 32-bit words is the same for all (lane = 4 g + t):
//   A register r: row g + 8 (r & 1),  word t + 4 (r >> 1);  B register r: column g, word t + 4 r;
//   D register i: row g + 8 (i >> 1), column 2 t + (i & 1)   (two 16-bit values per register for f16 accumulators).
enum Kind { F16 = 0, BF16, TF32, E4M3, E4M3_ACC16, E5M2, F8F6, F4PAD, MXF8, MXF8F4, MXF8F6, MXF6, MXF4, NVF4, NVF4_UE8, I8, U4, F16_ACC16, KINDS };
static const char* const kKindName[KINDS] = {
    "f16", "bf16", "tf32", "e4m3 (f32 acc)", "e4m3 (f16 acc)", "e5m2", "f8f6f4 e4m3 x e2m3", "f8f6f4 e2m1 x e2m1",
    "mxf8f6f4 e4m3 x e4m3", "mxf8f6f4 e4m3 x e2m1", "mxf8f6f4 e4m3 x e3m2", "mxf8f6f4 e3m2 x e3m2", "mxf4 2X ue8m0", "mxf4nvf4 4X ue4m3", "mxf4nvf4 4X ue8m0", "s8", "u4", "f16 (f16 acc)"};
__host__ __device__ constexpr int kind_k(int k) {
  return k == F16 || k == BF16 || k == F16_ACC16 ? 16 : k == TF32 ? 8 : (k == MXF4 || k == NVF4 || k == NVF4_UE8 || k == U4) ? 64 : 32;
}
__host__ __device__ constexpr bool kind_acc16(int k) { return k == E4M3_ACC16 || k == F16_ACC16; }
__host__ __device__ constexpr bool kind_scaled(int k) { return k >= MXF8 && k <= NVF4_UE8; }

#define MMA_F32_(op)                                                                                             \
  asm volatile("mma.sync.aligned." op " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"                      \
               : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)                                                          \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
#define MMA_BS_(op)                                                                                              \
  asm volatile("mma.sync.aligned." op                                                                            \
               " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%14,%15};"                 \
               : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)                                                          \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "n"(BA), "n"(TA),   \
                 "r"(sfb), "n"(BB), "n"(TB))
// BA/TA, BB/TB: the {byte-id, thread-id} selectors of the scale-factor registers of A and B.
template <int KIND, int BA = 0, int TA = 0, int BB = 0, int TB = 0>
DEVI void mma_op(uint32_t (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa = 0, uint32_t sfb = 0) {
  if constexpr (KIND == E4M3_ACC16) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else if constexpr (KIND == F16_ACC16) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else if constexpr (KIND == I8 || KIND == U4) {
    if constexpr (KIND == I8)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    else
      asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else {
    float f0 = __uint_as_float(c[0]), f1 = __uint_as_float(c[1]), f2 = __uint_as_float(c[2]), f3 = __uint_as_float(c[3]);
    if constexpr (KIND == F16) MMA_F32_("m16n8k16.row.col.f32.f16.f16.f32");
    if constexpr (KIND == BF16) MMA_F32_("m16n8k16.row.col.f32.bf16.bf16.f32");
    if constexpr (KIND == TF32) MMA_F32_("m16n8k8.row.col.f32.tf32.tf32.f32");
    if constexpr (KIND == E4M3) MMA_F32_("m16n8k32.row.col.f32.e4m3.e4m3.f32");
    if constexpr (KIND == E5M2) MMA_F32_("m16n8k32.row.col.f32.e5m2.e5m2.f32");
    if constexpr (KIND == F8F6) MMA_F32_("m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e2m3.f32");
    if constexpr (KIND == F4PAD) MMA_F32_("m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32");
    if constexpr (KIND == MXF8) MMA_BS_("m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0");
    if constexpr (KIND == MXF8F4) MMA_BS_("m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0");
    if constexpr (KIND == MXF8F6) MMA_BS_("m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e3m2.f32.ue8m0");
    if constexpr (KIND == MXF6) MMA_BS_("m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e3m2.e3m2.f32.ue8m0");
    if constexpr (KIND == MXF4) MMA_BS_("m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0");
    if constexpr (KIND == NVF4) MMA_BS_("m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3");
    if constexpr (KIND == NVF4_UE8) MMA_BS_("m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0");
    c[0] = __float_as_uint(f0); c[1] = __float_as_uint(f1); c[2] = __float_as_uint(f2); c[3] = __float_as_uint(f3);
  }
}

// ---------------- host helpers ----------------
struct Stat { double med, lo, hi; };
static inline Stat stat_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {v[v.size() / 2], v.front(), v.back()};
}
static inline int print_env(const char* name) {
  int drv = 0, rt = 0, dev = 0;
  cudaDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rt);
  cudaDeviceProp p;
  cudaGetDevice(&dev);
  cudaGetDeviceProperties(&p, dev);
  printf("# %s | %s sm_%d%d, %d SMs | driver API %d, runtime %d\n", name, p.name, p.major, p.minor, p.multiProcessorCount,
         drv, rt);
  return p.multiProcessorCount;
}
// SM clock seen by a kernel: cycles / ns of a fixed spin, read by one thread.
__global__ void clk_probe(double* mhz, long long cycles) {
  const long long c0 = clock64();
  const uint64_t t0 = gtimer();
  while (clock64() - c0 < cycles) {}
  const long long c1 = clock64();
  const uint64_t t1 = gtimer();
  if (threadIdx.x == 0) *mhz = (double)(c1 - c0) * 1e3 / (double)(t1 - t0);
}
static inline double measure_mhz() {
  double *d, h;
  CK(cudaMalloc(&d, sizeof(double)));
  clk_probe<<<1, 32>>>(d, 4000000);
  CK(cudaMemcpy(&h, d, sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaFree(d));
  return h;
}
