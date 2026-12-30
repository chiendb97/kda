// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// gemm.cu: a complete dense GEMM for sm_120 in one file, D[m][n] = sum_k A[m][k] B[n][k] with FP32 accumulation, for BF16,
// FP8 (E4M3, one scale per tensor), MXFP8 (UE8M0 per 32 values) and NVFP4 (UE4M3 per 16 values), output FP32 or BF16. It
// shows the pieces an sm_120 kernel needs and is checked against a double-precision host reference.
//
//   grid      persistent: one CTA per SM, tiles of TM x 128 handed out round robin
//   tile      an MMA of BF16 or plain FP8 takes 8 cycles per SM (GeForce): TM = 128 is enough. The block-scaled kinds take
//             4: 128 x 128 then needs 16-18 B of operands per clock per SM and is ~10 % slower than TM = 256
//   warps     0-7 compute (TM / 4 rows x 64 columns each), warp 8 issues TMA copies, 9-11 idle. ptxas grants at most
//             512 / ceil(warps / 4) registers per thread: 168 for 9 to 12 warps. Warps 8-11 therefore give theirs back
//             (setmaxnreg.dec 40) and the consumer warps grow to 232, enough for the 128 accumulators of 64 x 64
//   staging   ring of stages of 64 bytes of K for TM rows of A and 128 of B, with the block scales of the same K range;
//             tensor maps with 64B swizzle, so the eight rows of an ldmatrix hit eight different banks. The destination is
//             written .shared::cta: .shared::cluster adds a call to a driver routine and ptxas then drops setmaxnreg
//   release   after the stage's last ldmatrix every reading thread fences (fence.proxy.async) and arrives. Without the
//             fence the refill may overtake the loads (../scripts/stage_release.cu). One arrive per warp after a warp sync
//             is no faster, and racecheck reports it
//   scales    one block per stage and 128 rows, entry [row % 32][row / 32][SPR bytes], SPR = 8 (NVFP4) or 2 (MXFP8). Lane l
//             reads the entries of one row out of 32; the {byte, thread} selectors of the MMA let one register serve 2 row
//             tiles of A or 4 column tiles of B, and for MXFP8 all K steps of the stage:
//               A: lane 4 g + t holds the scales of row g + 8 (t & 1) of row tile t >> 1 -> thread selector t >> 1
//               B: lane 4 g + t holds the scales of column g of column tile t (mod 4)    -> thread selector t
//   FP8       kind::mxf8f6f4 with unit scales: 4 cycles per MMA per SM; the plain e4m3 MMA with FP32 accumulators takes 8
//             on GeForce. KIND = E4M3 below runs the plain form for comparison
//   epilogue  straight from the accumulators to global memory while warp 8 already loads the next tile
//   exit      both roles end at a barrier of the whole CTA, each at its own call site: __barrier_sync(0), the non-aligned
//             barrier.sync. __syncthreads() is the aligned form, for an instruction that every thread of the CTA executes;
//             at two call sites compute-sanitizer's synccheck reports "Divergent thread(s) in block"
//
// Build: nvcc -O3 -std=c++17 -I../scripts -gencode arch=compute_120a,code=sm_120a -o gemm gemm.cu
// Usage: ./gemm          (correctness on small shapes, then timing)
#include <cuda.h>
#include <cmath>
#include <type_traits>
#include "micro.cuh"

constexpr int FP8_UNIT = KINDS;                     // E4M3 data with one scale per tensor, run through kind::mxf8f6f4
constexpr int TN = 128, KB = 64;                    // tile width; bytes of K per row and stage (two 32-byte MMA steps)
__host__ __device__ constexpr int spr(int kind) { return kind == NVF4 ? 8 : kind == MXF8 ? 2 : 0; }   // scale bytes per row and stage
__host__ __device__ constexpr int stages(int kind, int tm) { return tm == 128 ? 5 : kind == FP8_UNIT ? 4 : 3; }
__host__ __device__ constexpr int smem_bytes(int kind, int tm) { return stages(kind, tm) * ((tm + TN) * (KB + spr(kind)) + 16); }


// 16-byte chunk c of row r in a stage of 64-byte rows with the 64B swizzle: address bits [5:4] ^= bits [8:7]
DEVI uint32_t sw64(uint32_t base, uint32_t r, uint32_t c) { return base + r * KB + ((c ^ ((r >> 1) & 3)) << 4); }


template <int KIND, int TM, class Out>
__global__ void __launch_bounds__(384, 1) gemm(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
                                               const uint8_t* SA, const uint8_t* SB, Out* D, int M, int N, int nstage) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int STAGES = stages(KIND, TM), STAGE = (TM + TN) * KB, SPR = spr(KIND), SFSTAGE = (TM + TN) * SPR;
  constexpr int WM = TM / 4, WN = 64, IA = WM / 16;
  uint64_t *full = (uint64_t*)(sm + STAGES * (STAGE + SFSTAGE)), *empty = full + STAGES;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8 * 32); }
    fence_barrier_init();
  }
  __syncthreads();
  const uint32_t base = smem_u32(sm);
  const int mt = M / TM, tiles = mt * (N / TN);
  uint32_t ph = 0; int s = 0;                       // ring position: runs on across tiles

  // Each role keeps its own path to the exit: code reachable by both is fitted to the smaller register budget
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");   // the whole warpgroup runs the same setmaxnreg
    int filled = 0;                                 // ---- producer: always STAGES copies ahead, also across tiles ----
    for (int tile = blockIdx.x; warp == 8 && tile < tiles; tile += gridDim.x) {
      const int m0 = tile % mt * TM, n0 = tile / mt * TN;
      for (int k = 0; k < nstage; ++k) {
        if (filled < STAGES) ++filled; else mbar_wait(&empty[s], ph ^ 1);
        if (elect_one()) {
          mbar_arrive_expect_tx(&full[s], STAGE + SFSTAGE);
          tensor_g2s(base + s * STAGE, &mapA, k * KB, m0, TM * KB, &full[s]);
          tensor_g2s(base + s * STAGE + TM * KB, &mapB, k * KB, n0, TN * KB, &full[s]);
          if constexpr (SPR > 0) {                  // global order [128-row block][stage]: one copy per block
            uint8_t* d = sm + STAGES * STAGE + s * SFSTAGE;
            for (int b = 0; b < TM / 128; ++b) bulk_g2s(d + b * 128 * SPR, SA + ((size_t)(m0 / 128 + b) * nstage + k) * 128 * SPR, 128 * SPR, &full[s]);
            bulk_g2s(d + TM * SPR, SB + ((size_t)(n0 / 128) * nstage + k) * 128 * SPR, 128 * SPR, &full[s]);
          }
        }
        __syncwarp();
        if (++s == STAGES) { s = 0; ph ^= 1; }
      }
    }
    __barrier_sync(0);                              // leave together: the consumer warps wait for every copy issued
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  // ---- consumer warps ----
  const int wm = (warp & 3) * WM, wn = (warp >> 2) * WN;
  const uint32_t rr = lane & 7, mx = lane >> 3;
  // this lane's scale entries within a stage: row 16 (t >> 1) + g + 8 (t & 1) of 32, column 8 t + g of 32
  const uint32_t sfa = (wm / 128 * 128 + (16 * (t >> 1) + g + 8 * (t & 1)) * 4 + wm / 32 % 4) * SPR;
  const uint32_t sfb = (TM + (8 * t + g) * 4 + wn / 32) * SPR;
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int m0 = tile % mt * TM + wm, n0 = tile / mt * TN + wn;
    uint32_t c[IA][8][4];
#pragma unroll
    for (int i = 0; i < IA * 32; ++i) c[i >> 5][(i >> 2) & 7][i & 3] = 0;
#pragma unroll 1
    for (int k = 0; k < nstage; ++k) {
      mbar_wait(&full[s], ph);
      const uint32_t stA = base + s * STAGE, stB = stA + TM * KB;
      const uint8_t* sf = sm + STAGES * STAGE + s * SFSTAGE;
      uint32_t wa[2][2], wb[2][2];                  // [32-row or 32-column group][K step]
      if constexpr (KIND == NVF4) {                 // a 32-bit word per group and step
        if constexpr (IA == 4) { const uint4 x = *(const uint4*)(sf + sfa); wa[0][0] = x.x; wa[0][1] = x.y; wa[1][0] = x.z; wa[1][1] = x.w; }
        else { const uint2 x = *(const uint2*)(sf + sfa); wa[0][0] = x.x; wa[0][1] = x.y; }
        const uint4 y = *(const uint4*)(sf + sfb); wb[0][0] = y.x; wb[0][1] = y.y; wb[1][0] = y.z; wb[1][1] = y.w;
      } else {                                      // MXFP8: a byte per group and step, all in one register
        wa[0][0] = KIND != MXF8 ? 0x7F7F7F7Fu : IA == 4 ? *(const uint32_t*)(sf + sfa) : *(const uint16_t*)(sf + sfa);
        wb[0][0] = KIND != MXF8 ? 0x7F7F7F7Fu : *(const uint32_t*)(sf + sfb);
      }
      repeat<2>([&](auto h_) {                      // two 32-byte K steps per stage
        constexpr int h = decltype(h_)::value;
        uint32_t a[IA][4], b[4][4];
#pragma unroll
        for (int i = 0; i < IA; ++i) ldm_x4(sw64(stA, wm + 16 * i + rr + 8 * (mx & 1), 2 * h + (mx >> 1)), a[i]);
#pragma unroll
        for (int j = 0; j < 4; ++j) ldm_x4(sw64(stB, wn + 16 * j + rr + 8 * (mx >> 1), 2 * h + (mx & 1)), b[j]);
        if constexpr (h == 1) {                     // the stage's last loads are issued: release it
                    fence_proxy_async_smem();
          mbar_arrive(&empty[s]);

        }
        repeat<IA * 8>([&](auto ij) {
          constexpr int i = decltype(ij)::value / 8, j = decltype(ij)::value % 8;
          [[maybe_unused]] constexpr int ga = i / 2, gb = j / 4;   // 32-row and 32-column group
          const uint32_t bb[2] = {b[j / 2][2 * (j & 1)], b[j / 2][2 * (j & 1) + 1]};
          if constexpr (KIND == NVF4) mma_op<NVF4, 0, i & 1, 0, j & 3>(c[i][j], a[i], bb, wa[ga][h], wb[gb][h]);
          else if constexpr (KIND == MXF8 || KIND == FP8_UNIT) mma_op<MXF8, 2 * ga + h, i & 1, 2 * gb + h, j & 3>(c[i][j], a[i], bb, wa[0][0], wb[0][0]);
          else mma_op<KIND>(c[i][j], a[i], bb);
        });
      });
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
#pragma unroll
    for (int i = 0; i < IA; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u) {               // two rows, two neighboring columns each
          Out* d = D + (size_t)(m0 + 16 * i + g + 8 * u) * N + n0 + 8 * j + 2 * t;
          const float x = __uint_as_float(c[i][j][2 * u]), y = __uint_as_float(c[i][j][2 * u + 1]);
          if constexpr (sizeof(Out) == 4) *(float2*)d = make_float2(x, y);
          else { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(y), "f"(x)); *(uint32_t*)d = r; }
        }
  }
  __barrier_sync(0);
}

// ---------------- host side ----------------
typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiled encode_tiled;
static CUtensorMap make_map(void* base, size_t row_bytes, size_t rows, uint32_t box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {row_bytes, rows}, strides[1] = {row_bytes};
  const cuuint32_t box[2] = {(cuuint32_t)KB, box_rows}, es[2] = {1, 1};
  const CUresult r = encode_tiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { printf("cuTensorMapEncodeTiled: %d\n", (int)r); exit(1); }
  return m;
}
static uint32_t rnd() { static uint64_t s = 88172645463325252ull; s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
static double dec(int e, int m, int bias, uint32_t v) {
  const int ex = (v >> m) & ((1 << e) - 1), ma = v & ((1 << m) - 1); const double s = (v >> (e + m)) & 1 ? -1 : 1;
  return s * (ex ? ldexp(1.0 + ma / double(1 << m), ex - bias) : ldexp(ma / double(1 << m), 1 - bias));
}
static double val(int data, const uint8_t* row, int k) {          // value k of a packed row
  if (data == BF16) { uint16_t x; memcpy(&x, row + 2 * k, 2); return dec(8, 7, 127, x); }
  if (data == NVF4) return dec(2, 1, 1, (row[k / 2] >> (4 * (k & 1))) & 15);
  return dec(4, 3, 7, row[k]);
}
static double sfv(int data, uint8_t s) { return data == NVF4 ? dec(4, 3, 7, s & 127) : ldexp(1.0, s - 127); }
// Position of scale g of row r in the packed array the kernel copies: [r / 128][stage][r % 32][r / 32 % 4][scale within the stage]
static size_t sfpos(int data, int r, int g, int nstage) { const int S = spr(data); return ((size_t)(r / 128) * nstage + g / S) * 128 * S + (r % 32 * 4 + r / 32 % 4) * S + g % S; }

struct Prob { std::vector<uint8_t> A, B, SA, SB; uint8_t *dA, *dB, *dSA, *dSB; void* dD; int M, N, K; size_t rb; };
static Prob make(int data, int M, int N, int K) {
  Prob p; p.M = M; p.N = N; p.K = K; p.rb = data == BF16 ? 2 * (size_t)K : data == NVF4 ? K / 2 : K;
  p.A.resize(M * p.rb); p.B.resize(N * p.rb); p.SA.resize(M * (p.rb / KB) * std::max(1, spr(data))); p.SB.resize(N * (p.rb / KB) * std::max(1, spr(data)));
  for (auto* v : {&p.A, &p.B}) for (size_t i = 0; i < v->size(); i += 2) {
    const uint32_t r = rnd();
    const uint16_t x = data == BF16 ? (uint16_t)((r & 0x807F) | ((125 + (r >> 8) % 4) << 7)) : data == NVF4 ? (uint16_t)r
                                    : (uint16_t)((r & 0x8787) | ((5 + (r >> 16) % 4) << 3) | ((5 + (r >> 20) % 4) << 11));
    memcpy(&(*v)[i], &x, 2);
  }
  for (auto* v : {&p.SA, &p.SB}) for (auto& s : *v) s = data == NVF4 ? 0x28 + rnd() % 32 : 125 + rnd() % 5;
  auto up = [](uint8_t*& d, const std::vector<uint8_t>& h) { CK(cudaMalloc(&d, h.size())); CK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice)); };
  up(p.dA, p.A); up(p.dB, p.B); up(p.dSA, p.SA); up(p.dSB, p.SB); CK(cudaMalloc(&p.dD, (size_t)M * N * 4));
  return p;
}
static void drop(Prob& p) { for (void* q : {(void*)p.dA, (void*)p.dB, (void*)p.dSA, (void*)p.dSB, p.dD}) CK(cudaFree(q)); }
static int nsm;
template <int KIND, int TM, class Out> void launch(const Prob& p, cudaStream_t stream = 0) {
  auto k = gemm<KIND, TM, Out>;
  const int sm = smem_bytes(KIND, TM), tiles = p.M / TM * (p.N / TN);
  if (p.M % TM || p.N % TN || p.rb % KB) { printf("shape not a multiple of the tile\n"); exit(1); }
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  k<<<std::min(nsm, tiles), 384, sm, stream>>>(make_map(p.dA, p.rb, p.M, TM), make_map(p.dB, p.rb, p.N, TN), p.dSA, p.dSB, (Out*)p.dD, p.M, p.N, (int)(p.rb / KB));
  CK(cudaGetLastError());
}
static const char* nm(int k) { return k == BF16 ? "BF16" : k == E4M3 ? "FP8, plain e4m3 MMA" : k == FP8_UNIT ? "FP8, mxf8f6f4 with unit scales" : k == MXF8 ? "MXFP8" : "NVFP4"; }
template <int KIND, int DATA, int TM, class Out> void test(int M, int N, int K) {
  Prob p = make(DATA, M, N, K);
  CK(cudaMemset(p.dD, 0xFF, (size_t)M * N * sizeof(Out)));
  launch<KIND, TM, Out>(p);
  std::vector<Out> d((size_t)M * N); CK(cudaMemcpy(d.data(), p.dD, d.size() * sizeof(Out), cudaMemcpyDeviceToHost));
  std::vector<double> a((size_t)M * K), b((size_t)N * K);
  const int blk = DATA == NVF4 ? 16 : 32, ns = (int)(p.rb / KB); const bool sf = KIND == MXF8 || KIND == NVF4;
  for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) a[(size_t)m * K + k] = val(DATA, &p.A[m * p.rb], k) * (sf ? sfv(DATA, p.SA[sfpos(DATA, m, k / blk, ns)]) : 1);
  for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) b[(size_t)n * K + k] = val(DATA, &p.B[n * p.rb], k) * (sf ? sfv(DATA, p.SB[sfpos(DATA, n, k / blk, ns)]) : 1);
  double worst = 0; size_t bad = 0;
  for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
    double r = 0, mag = 0;
    for (int k = 0; k < K; ++k) { const double x = a[(size_t)m * K + k] * b[(size_t)n * K + k]; r += x; mag += fabs(x); }
    double v; if (sizeof(Out) == 4) { float f; memcpy(&f, &d[(size_t)m * N + n], 4); v = f; } else { uint16_t f; memcpy(&f, &d[(size_t)m * N + n], 2); v = dec(8, 7, 127, f); }
    const double e = std::max(0.0, fabs(v - r) - (sizeof(Out) == 4 ? 0 : fabs(r) / 256)) / mag;   // BF16: beyond half a unit in the last place
    worst = std::max(worst, e); bad += !(e < 1e-6 * std::max(1.0, sqrt(K / 1024.0)));   // rounding grows with K
  }
  printf("check %-30s tile %d x 128, %4d x %4d x %4d, %s output: %s, %zu wrong, worst error / sum |a b| = %.1e\n", nm(KIND), TM, M, N, K, sizeof(Out) == 4 ? "FP32" : "BF16", bad ? "FAIL" : "PASS", bad, worst);
  drop(p); if (bad) exit(2);
}
template <int KIND, int DATA, int TM> void speed(int M, int N, int K) {
  Prob p = make(DATA, M, N, K);
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<double> v;
  for (int r = 0; r < 12; ++r) { launch<KIND, TM, uint16_t>(p); CK(cudaEventRecord(e0)); launch<KIND, TM, uint16_t>(p); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) v.push_back(ms); }
  const double ms = stat_of(v).med, tf = 2.0 * M * N * K / ms / 1e9, bytes = (double)(p.rb + p.rb / KB * spr(KIND)) * (TM + TN) * ((double)M / TM * (N / TN));
  printf("speed %-30s tile %d x 128, %5d x %5d x %5d, BF16 output: %7.3f ms = %5.0f TFLOPS, operands and scales %.2f TB/s\n", nm(KIND), TM, M, N, K, ms, tf, bytes / ms / 1e9);
  fflush(stdout); drop(p);
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  nsm = print_env("gemm");
  cudaDriverEntryPointQueryResult q; CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode_tiled, 12000, cudaEnableDefault, &q));
  test<BF16, BF16, 128, float>(256, 384, 512); test<BF16, BF16, 128, uint16_t>(1024, 512, 32); test<E4M3, E4M3, 128, float>(256, 384, 512);
  test<FP8_UNIT, E4M3, 128, float>(256, 384, 512); test<FP8_UNIT, E4M3, 256, float>(512, 384, 512);
  test<MXF8, MXF8, 128, float>(256, 384, 512); test<MXF8, MXF8, 256, float>(512, 256, 1536); test<MXF8, MXF8, 256, uint16_t>(256, 128, 64);
  test<NVF4, NVF4, 128, float>(384, 128, 256); test<NVF4, NVF4, 256, float>(512, 384, 1024); test<NVF4, NVF4, 256, uint16_t>(256, 128, 128);
  // 17 x 40 tiles of 256 x 128 or 34 x 40 of 128 x 128: whole waves on 170 SMs
  speed<BF16, BF16, 128>(4352, 5120, 4096); speed<E4M3, E4M3, 128>(4352, 5120, 8192);
  speed<FP8_UNIT, E4M3, 128>(4352, 5120, 8192); speed<FP8_UNIT, E4M3, 256>(4352, 5120, 8192);
  speed<MXF8, MXF8, 128>(4352, 5120, 8192); speed<MXF8, MXF8, 256>(4352, 5120, 8192); speed<MXF8, MXF8, 256>(4352, 5120, 4096);
  speed<NVF4, NVF4, 128>(4352, 5120, 16384); speed<NVF4, NVF4, 256>(4352, 5120, 16384); speed<NVF4, NVF4, 256>(4352, 5120, 4096);
  return 0;
}
