// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// w4a16_gemm.cu: D[M][N] = A[M][K] B[N][K]^T with 4-bit weights: A BF16, B MXFP4 (first value in the low nibble, one UE8M0
// byte per 32 values), D BF16, FP32 accumulation. K a multiple of 64, N even, M any. Beyond gemm.cu it shows:
//
//   cut tiles  The work is a line of units (tile of 128 x 128, 64 values of K) and every CTA takes an equal range of it.
//              2048 x 4096 has 512 tiles; on 170 SMs whole tiles need 4 waves for 3.01 waves of work. A CTA has at least as
//              many units as a tile, so a tile is cut at most once: its tail is the first work of one CTA, its head the last
//              work of the CTA before. Per warp, the CTA that finishes first leaves its FP32 sums in global memory and
//              raises a flag; the other finds the flag, adds the sums to its own and writes the result. Nobody waits, so no
//              cooperative launch is needed, and head + tail is the same in either order: results repeat bitwise. Launches
//              that may overlap (two streams, programmatic dependent launch) need a workspace each
//   dequant    cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2: two values per instruction, exact. A fragment serves two row tiles
//   pairing    One word of B (8 values) expands to four BF16 pairs, consecutive in K, but an MMA wants pairs t and t + 4 of 16
//              values. K may be permuted if A and B agree: in a block of 32 values, word r (0, 1) of lane t in MMA step h (0,
//              1) holds pair 4 t + 2 h + r. For A these are the four words of one 16-byte load instead of an ldmatrix
//   scales     stored flat, [N][K / 32], as checkpoints have them. For K = 256 a row is 8 bytes, and tensor maps want boxes
//              and strides in multiples of 16: each of the 128 producer lanes fetches the two bytes of one column per stage
//   registers  Operands are read one block of 32 values ahead of their MMAs. Loop state is computed after the roles split: ptxas
//              spills values that both roles use
//   exit       the roles meet at a CTA barrier at two call sites: __barrier_sync(0), not the aligned __syncthreads() (gemm.cu)
//
// Build: nvcc -O3 -std=c++17 -I../scripts -gencode arch=compute_120a,code=sm_120a -o w4a16_gemm w4a16_gemm.cu
//        -DPERTURB delays every other CTA by up to a million cycles, so that cut tiles are finished from either side
// Usage: ./w4a16_gemm          (correctness on small shapes, then timing)
#include <cuda.h>
#include <cuda/atomic>
#include <cmath>
#include <type_traits>
#include "micro.cuh"

constexpr int TM = 128, TN = 128, KS = 64, STAGES = 4;             // tile; values of K per stage and unit of work
constexpr int A_ROW = KS * 2, B_ROW = KS / 2;                      // bytes of K per row and stage
constexpr int A_STAGE = TM * A_ROW, B_STAGE = TN * B_ROW, S_STAGE = TN * KS / 32;
constexpr int SMEM = STAGES * (A_STAGE + B_STAGE + S_STAGE + 16);  // and two mbarriers per stage
using Flag = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;

// Eight packed E2M1 values times 2^(code - 127); s: the UE8M0 code in both lower bytes. b[i]: values 2 i (low half) and 2 i + 1
DEVI void mxfp4_to_bf16(uint32_t w, uint32_t s, uint32_t (&b)[4]) {
  asm("{ .reg .b8 q0, q1, q2, q3; .reg .b16 f; mov.b32 {q0, q1, q2, q3}, %4; cvt.u16.u32 f, %5;"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0, q0, f; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %1, q1, f;"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %2, q2, f; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %3, q3, f; }"
      : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(w), "r"(s));
}

// sums: 2 x 64 KB per CTA; flags: one per CTA and consumer warp, 0 between launches. A cut tile belongs to the CTA with its tail.
// stat: per CTA its cycles and, from warp 0, 1 if it completed a head (the usual order), 2 a tail, 3 both
// steps: K / 64; quot, rem: tiles * steps divided by gridDim.x; gridDim.x <= tiles
__global__ void __launch_bounds__(384, 1) w4a16(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB, const uint8_t* SB,
                                                uint16_t* D, float4* sums, uint32_t* flags, uint2* stat, int M, int N, int steps, int quot, int rem) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t *smB = sm + STAGES * A_STAGE, *smS = smB + STAGES * B_STAGE;
  uint64_t *full = (uint64_t*)(smS + STAGES * S_STAGE), *empty = full + STAGES;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1 + 4 * 32); mbar_init(&empty[s], 8 * 32); }
    fence_barrier_init();
  }
  __syncthreads();
  auto range = [&](int& u0, int& u1) { const int c = blockIdx.x; u0 = c * quot + min(c, rem); u1 = u0 + quot + (c < rem); };
  int s = 0; uint32_t ph = 0;                                      // ring position: runs on across tiles
  auto next = [&] { if (++s == STAGES) { s = 0; ph ^= 1; } };

  if (warp >= 8) {                                                 // ---- producers: warp 8 copies A and B, all four the scales ----
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    const int col = threadIdx.x - 256;                             // the column whose scales this lane fetches
    uint8_t* slot = smS + ((col >> 6) * 8 + (col & 7)) * 16 + ((col >> 3) & 7) * 2;   // [64-column group][column % 8][column tile][2]
    int u, u1; range(u, u1);
    int filled = 0, tile = u / steps, k = u % steps; const int mt = (M + TM - 1) / TM;
    for (; u < u1; ++u, next()) {
      if (filled < STAGES) ++filled; else mbar_wait(&empty[s], ph ^ 1);
      const int m0 = tile % mt * TM, n0 = tile / mt * TN;
      if (warp == 8 && elect_one()) {
        mbar_arrive_expect_tx(&full[s], A_STAGE + B_STAGE);
        tensor_g2s(smem_u32(sm) + s * A_STAGE, &mapA, k * A_ROW, m0, A_STAGE, &full[s]);
        tensor_g2s(smem_u32(smB) + s * B_STAGE, &mapB, k * B_ROW, n0, B_STAGE, &full[s]);
      }
      *(uint16_t*)(slot + s * S_STAGE) = n0 + col < N ? *(const uint16_t*)(SB + (size_t)(n0 + col) * steps * 2 + 2 * k) : 0;
      mbar_arrive(&full[s]);
      if (++k == steps) { k = 0; ++tile; }
    }
    __barrier_sync(0);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");   // ---- consumer warps: 32 rows x 64 columns each ----
  if (threadIdx.x == 0) stat[blockIdx.x].x = (uint32_t)clock64();
#ifdef PERTURB   // the CTA as a whole: its warps share the ring and cannot drift apart
  if (blockIdx.x & 1) for (const long long start = clock64(), end = 400000 + blockIdx.x * 7919 % 64 * 10000; clock64() - start < end;) {}
#endif
  int u, u1; range(u, u1);
  int tile = u / steps, k = u % steps;
  const int g = lane >> 2, t = lane & 3, wm = (warp & 3) * 32, wn = (warp >> 2) * 64, mt = (M + TM - 1) / TM;
  const uint32_t zero = (uint32_t)M >> 31;                         // 0, but the compiler does not know
  uint32_t a[2][2][2][4], w[2][2][4], sf[2][4];                    // [block of 32 K]: A [row tile][step][register]; B [half][column tile]; scales
  // The operands of block h of the stage at the ring position
  auto load = [&](auto h_) {
    constexpr int h = decltype(h_)::value;
    // Four consecutive words of a row belong to registers 0 and 2 (rows g) or 1 and 3 (rows g + 8) of two MMA steps. Adding zero
    // builds each fragment once; with plain copies ptxas moved the words into place again for every MMA (148 MOV per 64 MMAs, 2 % slower)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = *(const uint4*)(sm + s * A_STAGE + (wm + 8 * i + g) * A_ROW + (((4 * h + t) ^ g) << 4));   // 128B swizzle
      a[h][i >> 1][0][i & 1] = v.x + zero; a[h][i >> 1][0][2 + (i & 1)] = v.y + zero;
      a[h][i >> 1][1][i & 1] = v.z + zero; a[h][i >> 1][1][2 + (i & 1)] = v.w + zero;
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int row = wn + 32 * p + lane;                          // lanes 8 q ... 8 q + 7 address the rows of column tile 4 p + q
      ldm_x4(smem_u32(smB) + s * B_STAGE + row * B_ROW + ((h ^ ((row >> 2) & 1)) << 4), w[h][p]);                // 32B swizzle
    }
    const uint4 v = *(const uint4*)(smS + s * S_STAGE + ((wn >> 6) * 8 + g) * 16);
    sf[h][0] = v.x; sf[h][1] = v.y; sf[h][2] = v.z; sf[h][3] = v.w;   // column tile j, block h: byte 2 (j & 1) + h of word j >> 1
  };
  uint32_t c[2][8][4];                                             // [row tile of 16][column tile of 8]
  auto multiply = [&](auto h_) {
    constexpr int h = decltype(h_)::value;
    repeat<8>([&](auto j_) {
      constexpr int j = decltype(j_)::value;
      uint32_t b[4];
      mxfp4_to_bf16(w[h][j >> 2][j & 3], __byte_perm(sf[h][j >> 1], 0, 0x1111 * (2 * (j & 1) + h)), b);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t bb[2] = {b[2 * q], b[2 * q + 1]};
#pragma unroll
        for (int i = 0; i < 2; ++i) mma_op<BF16>(c[i][j], a[h][i][q], bb);
      }
    });
  };
  float4 other[16];                                                // the sums of the other piece of a cut tile
  // If the other piece (side 0: head, 1: tail) of the tile cut before CTA `cut` has been left, read it and lower the flag
  auto fetch = [&](int cut, int side) -> uint32_t {
    uint32_t there = lane == 0 ? Flag(flags[cut * 8 + warp]).load(cuda::memory_order_acquire) : 0;
    there = __shfl_sync(~0u, there, 0);
    if (there) {
      if (lane == 0) Flag(flags[cut * 8 + warp]).store(0, cuda::memory_order_relaxed);   // ready for the next launch
      __syncwarp();
      const float4* p = sums + ((size_t)cut * 8 + warp) * 1024 + side * 512 + lane;
#pragma unroll
      for (int i = 0; i < 16; ++i) other[i] = p[i * 32];
    }
    return there;
  };
  constexpr std::integral_constant<int, 0> first{}; constexpr std::integral_constant<int, 1> second{};
  uint32_t early = 0, done = 0;
  mbar_wait(&full[s], ph);
  load(first);
  while (u < u1) {
#pragma unroll
    for (int i = 0; i < 64; ++i) c[i >> 5][(i >> 2) & 7][i & 3] = 0;
    const int k0 = k, k1 = min(steps, k + u1 - u);
#pragma unroll 1
    for (; k < k1; ++k) {
      load(second);
      multiply(first);
      fence_proxy_async_smem();                                    // every reading thread, after its last load from the stage
      mbar_arrive(&empty[s]);
      next();
      if (++u < u1) { mbar_wait(&full[s], ph); load(first); }      // also across tiles
      else if (k + 1 < steps) early = fetch(blockIdx.x + 1, 1);    // a head comes last: its tail is usually long done, read it beside the MMAs
      multiply(second);
    }
    bool write = true;
    if (k0 > 0 || k1 < steps) {                                    // a piece of a cut tile
      const int side = k0 > 0, cut = blockIdx.x + !side;
      uint32_t there = early;                                      // 0 for a tail: it comes before any head
      if (!there) {                                                // leave the sums; if the other piece came meanwhile, take its
        float4* p = sums + ((size_t)cut * 8 + warp) * 1024 + side * 512 + lane;
#pragma unroll
        for (int i = 0; i < 16; ++i) { const uint32_t (&r)[4] = c[i >> 3][i & 7]; p[i * 32] = make_float4(__uint_as_float(r[0]), __uint_as_float(r[1]), __uint_as_float(r[2]), __uint_as_float(r[3])); }
        __syncwarp();
        if (lane == 0) there = Flag(flags[cut * 8 + warp]).exchange(1, cuda::memory_order_acq_rel);
        there = __shfl_sync(~0u, there, 0);
        if (there) fetch(cut, side ^ 1);
      }
      write = there;
      if (write) {
        done |= 1 + side;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
          const float4& o = other[i >> 2]; uint32_t& r = c[i >> 5][(i >> 2) & 7][i & 3];
          r = __float_as_uint(__uint_as_float(r) + ((i & 3) == 0 ? o.x : (i & 3) == 1 ? o.y : (i & 3) == 2 ? o.z : o.w));
        }
      }
    }
    if (write) {
      const int m0 = tile % mt * TM + wm + g, n0 = tile / mt * TN + wn + 2 * t;
#pragma unroll
      for (int i = 0; i < 4; ++i)                                  // rows g + 8 i of the warp's 32
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int m = m0 + 8 * i, n = n0 + 8 * j; const uint32_t* r = &c[i >> 1][j][2 * (i & 1)];
          uint32_t d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(__uint_as_float(r[1])), "f"(__uint_as_float(r[0])));
          if (m < M && n < N) *(uint32_t*)(D + (size_t)m * N + n) = d;
        }
    }
    if (k == steps) { k = 0; ++tile; }
  }
  if (threadIdx.x == 0) stat[blockIdx.x] = make_uint2((uint32_t)clock64() - stat[blockIdx.x].x, done);
  __barrier_sync(0);
}

// ---------------- host side ----------------
static CUtensorMap make_map(void* base, size_t row_bytes, size_t rows, uint32_t box_bytes, uint32_t box_rows, CUtensorMapSwizzle swizzle) {
  static decltype(&cuTensorMapEncodeTiled) encode = [] {
    void* f; cudaDriverEntryPointQueryResult q; CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q));
    return (decltype(&cuTensorMapEncodeTiled))f;
  }();
  CUtensorMap m; const cuuint64_t dims[2] = {row_bytes, rows}, strides[1] = {row_bytes}; const cuuint32_t box[2] = {box_bytes, box_rows}, es[2] = {1, 1};
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { printf("cuTensorMapEncodeTiled: %d\n", (int)r); exit(1); }
  return m;
}
static int nsm;
constexpr size_t GUARD = 4096;                                     // values before and after D that must not change
struct Prob {
  int M, N, K; std::vector<uint16_t> A; std::vector<uint8_t> B, SB; uint16_t *dA, *dD; uint8_t *dB, *dSB; float4* sums; uint32_t* flags; uint2* stat;
  size_t out() const { return (size_t)M * N; }
  int tiles() const { return ((M + TM - 1) / TM) * ((N + TN - 1) / TN); }
};
static uint32_t rnd() { static uint64_t s = 88172645463325252ull; s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
static float bf16(uint16_t v) { float f; const uint32_t u = (uint32_t)v << 16; memcpy(&f, &u, 4); return f; }
static float weight(const Prob& p, int n, int k) {
  static const float e2m1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f}; const int v = p.B[((size_t)n * p.K + k) / 2] >> (4 * (k & 1)) & 15;
  return ldexpf(v & 8 ? -e2m1[v & 7] : e2m1[v & 7], p.SB[(size_t)n * (p.K / 32) + k / 32] - 127);
}
static Prob make(int M, int N, int K, bool identity = false) {
  if (K % KS || N % 2) { printf("K has to be a multiple of 64 and N even\n"); exit(1); }
  Prob p; p.M = M; p.N = N; p.K = K; p.A.resize((size_t)M * K); p.B.resize((size_t)N * K / 2); p.SB.resize((size_t)N * K / 32);
  for (size_t i = 0; i < p.A.size(); ++i) { const uint32_t r = rnd(); p.A[i] = identity ? (i % K == i / K ? 0x3F80 : 0) : (uint16_t)((r & 0x807F) | ((122 + (r >> 8) % 9) << 7)); }
  for (auto& v : p.B) v = (uint8_t)rnd();
  for (auto& v : p.SB) v = (uint8_t)(110 + rnd() % 21);
  auto up = [](auto*& d, const auto& h) { CK(cudaMalloc(&d, h.size() * sizeof(h[0]))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(h[0]), cudaMemcpyHostToDevice)); };
  up(p.dA, p.A); up(p.dB, p.B); up(p.dSB, p.SB); CK(cudaMalloc(&p.dD, (p.out() + 2 * GUARD) * 2)); p.dD += GUARD;
  CK(cudaMalloc(&p.sums, (size_t)nsm * 8 * 1024 * sizeof(float4))); CK(cudaMalloc(&p.flags, nsm * 8 * 4)); CK(cudaMemset(p.flags, 0, nsm * 8 * 4)); CK(cudaMalloc(&p.stat, nsm * 8));
  return p;
}
static void drop(Prob& p) { for (void* q : {(void*)p.dA, (void*)p.dB, (void*)p.dSB, (void*)(p.dD - GUARD), (void*)p.sums, (void*)p.flags, (void*)p.stat}) CK(cudaFree(q)); }
// grid: number of CTAs, 0: one per SM, at most one per tile
static void launch(const Prob& p, cudaStream_t stream = 0, int grid = 0) {
  if (!grid) grid = std::min(nsm, p.tiles());
  const int steps = p.K / KS, units = p.tiles() * steps;
  CK(cudaFuncSetAttribute(w4a16, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  w4a16<<<grid, 384, SMEM, stream>>>(make_map(p.dA, (size_t)p.K * 2, p.M, A_ROW, TM, CU_TENSOR_MAP_SWIZZLE_128B), make_map(p.dB, p.K / 2, p.N, B_ROW, TN, CU_TENSOR_MAP_SWIZZLE_32B),
                                     p.dSB, p.dD, p.sums, p.flags, p.stat, p.M, p.N, steps, units / grid, units % grid);
  CK(cudaGetLastError());
}
// Three runs, bitwise equal, the first against float64. Rounding of FP32 sums grows like sqrt(K): |D - R| beyond half a BF16 ulp stays
// below 1e-6 sqrt(K / 1024) sum |a b|. That rule cannot see a wrong weight in a block whose scale is 2^-20 of the largest one;
// with A = identity every weight has to come out exactly
static void test(int M, int N, int K, bool identity = false) {
  Prob p = make(M, N, K, identity); const size_t all = p.out() + 2 * GUARD; std::vector<uint16_t> d(all), again(all); bool same = true; int heads = 0, tails = 0;
  for (int r = 0; r < 3; ++r) {
    CK(cudaMemset(p.dD - GUARD, 0xFF, all * 2)); launch(p); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy((r ? again : d).data(), p.dD - GUARD, all * 2, cudaMemcpyDeviceToHost)); if (r) same &= again == d;
    std::vector<uint2> h(std::min(nsm, p.tiles())); CK(cudaMemcpy(h.data(), p.stat, h.size() * 8, cudaMemcpyDeviceToHost)); for (auto& x : h) { heads += x.y & 1; tails += x.y >> 1; }
  }
  size_t bad = 0, guards = 0; double worst = 0; const double limit = 1e-6 * std::max(1.0, sqrt(K / 1024.0));
  for (size_t i = 0; i < GUARD; ++i) guards += (d[i] != 0xFFFF) + (d[all - 1 - i] != 0xFFFF);
  std::vector<float> a(p.A.size()), b((size_t)N * K); for (size_t i = 0; i < a.size(); ++i) a[i] = bf16(p.A[i]);
  for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) b[(size_t)n * K + k] = weight(p, n, k);
  for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
    const float *x = &a[(size_t)m * K], *y = &b[(size_t)n * K], v = bf16(d[GUARD + (size_t)m * N + n]); double r[8] = {}, q[8] = {};
    if (identity) { bad += v != y[m]; continue; }
    for (int k = 0; k < K; k += 8) for (int l = 0; l < 8; ++l) { const double z = (double)x[k + l] * y[k + l]; r[l] += z; q[l] += fabs(z); }
    for (int l = 1; l < 8; ++l) { r[0] += r[l]; q[0] += q[l]; }
    const double e = std::max(0.0, fabs(v - r[0]) - fabs(r[0]) / 256) / q[0]; worst = std::max(worst, e); bad += !(e < limit);   // NaN counts
  }
  const bool ok = !bad && !guards && same;
  printf("check %4d x %4d x %5d%s: %s, %zu wrong, %zu guards changed, runs %s, worst error / sum |a b| = %.1e, cut tiles completed from the head %d, from the tail %d\n",
         M, N, K, identity ? ", A = identity" : "", ok ? "PASS" : "FAIL", bad, guards, same ? "equal" : "DIFFER", worst, heads, tails);
  fflush(stdout); drop(p); if (!ok) exit(2);
}
static void speed(int M, int N, int K, bool whole) {               // whole: as many CTAs as give each the same number of whole tiles
  Prob p = make(M, N, K); int grid = std::min(nsm, p.tiles()); if (whole) while (p.tiles() % grid) --grid;
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); std::vector<double> v, cyc;
  for (int r = 0; r < 21; ++r) {                                   // event times move in steps of 2 us: average over 10 launches
    launch(p, 0, grid); CK(cudaEventRecord(e0)); for (int i = 0; i < 10; ++i) launch(p, 0, grid); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); std::vector<uint2> h(grid); CK(cudaMemcpy(h.data(), p.stat, grid * 8, cudaMemcpyDeviceToHost));
    uint32_t c = 0; for (auto& x : h) c = std::max(c, x.x); if (r) { v.push_back(ms / 10); cyc.push_back(c); }
  }
  // An m16n8k16 takes 8 cycles of an SM (GeForce). Bound: all MMAs, spread evenly over all SMs
  const double ms = stat_of(v).med, c = stat_of(cyc).med, bound = (double)M * N * K / 2048 * 8 / nsm;
  printf("speed %d x %d x %d, %3d CTAs, %s: %.4f ms = %3.0f TFLOPS; busiest CTA %.0f cycles, %.1f %% of the MMA rate of all SMs\n",
         M, N, K, grid, whole ? "whole tiles" : "cut tiles", ms, 2.0 * M * N * K / ms / 1e9, c, 100 * bound / c);
  fflush(stdout); drop(p);
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  nsm = print_env("w4a16_gemm");
  test(512, 1024, 512, true); test(1024, 1022, 1024, true);
  test(TM, TN * nsm, 64); test(TM * 3, TN * (nsm / 3 + 1), 320); test(17, 10, 64); test(1, 4098, 576); test(300, 1000, 512); test(384, 128, 16384);
  test(2 * TM, TN * 127, 320);                                     // 254 tiles of 5 units: most CTAs start and end inside a tile
  speed(2048, 4096, 4096, false); speed(2048, 4096, 4096, true); speed(4096, 4096, 4096, false);
  return 0;
}
