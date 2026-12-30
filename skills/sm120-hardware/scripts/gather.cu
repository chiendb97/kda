// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// gather.cu: loading scattered rows of a global matrix into one shared-memory stage on sm_120 (the token gather of an MoE
// layer, the page gather of a KV cache). A stage is 64 rows of W bytes from scattered places of a 1 GiB matrix; every row is loaded once.
//   gather4  cp.async.bulk.tensor.2d ... tile::gather4, four rows per copy, 16 copies per stage (box {W, 1}, no swizzle)
//   bulk     cp.async.bulk, one row per copy, 64 copies per stage
//   cpasync  cp.async 16 bytes, W / 16 per row; one commit group per stage
//   tile     reference: 64 neighboring rows as one tensor tile (nothing to gather)
// One CTA per SM; one warp issues for four stages in turn, every lane its share of the rows. All forms use the
// destination .shared::cta. Check: a run in which four warps compare every word of every stage with its expected value.
// Timing: in-kernel %globaltimer span, first CTA start to last CTA end, no consumer; median of 5 after one warm-up.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o gather gather.cu
#include <cuda.h>
#include "micro.cuh"
enum { GATHER4 = 0, BULK, CPASYNC, TILE, FORMS };
static const char* const kF[FORMS] = {"gather4", "bulk", "cpasync", "tile"};
constexpr int ROWS = 64, STAGES = 4;
__host__ __device__ __forceinline__ uint32_t fmix(uint32_t h) { h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; return h ^ (h >> 16); }
// a permutation of 0 .. 2^bits - 1, so every row is loaded exactly once and none twice from L2
DEVI uint32_t perm(uint32_t x, uint32_t bits) { const uint32_t m = (1u << bits) - 1, h = bits / 2; x = x * 0x9E3779B1u & m; x ^= x >> h; x = x * 0x85EBCA6Bu & m; return x ^ (x >> h); }
// row r of tile j: a scattered one, or for TILE the r-th of 64 neighboring rows of a scattered tile
template <int FORM> DEVI uint32_t row_of(uint32_t j, uint32_t r, uint32_t bits) { return FORM == TILE ? perm(j, bits - 6) * ROWS + r : perm(j * ROWS + r, bits); }

template <int FORM, int W, bool CHECK>
__global__ void __launch_bounds__(160, 1) k_gather(const __grid_constant__ CUtensorMap map, const uint8_t* src, uint32_t bits, uint32_t tiles, uint64_t* times, unsigned long long* res) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t *full = (uint64_t*)(sm + STAGES * ROWS * W), *empty = full + STAGES;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) { for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], FORM == CPASYNC ? 32 : 1); mbar_init(&empty[s], 128); } fence_barrier_init(); }
  __syncthreads();
  const uint64_t t0 = gtimer();
  if (warp == 4) {
    uint32_t j = blockIdx.x; int s = 0; uint32_t ph = 0;
    for (uint32_t n = 0; j < tiles; ++n, j += gridDim.x) {
      if (n >= (uint32_t)STAGES) { if (CHECK) mbar_wait(&empty[s], ph ^ 1); else mbar_wait(&full[s], ph ^ 1); }
      uint8_t* d = sm + s * ROWS * W;
      if (FORM != CPASYNC) { if (lane == 0) mbar_arrive_expect_tx(&full[s], ROWS * W); __syncwarp(); }
      if (FORM == GATHER4) {
        if (lane < ROWS / 4) {
          uint32_t y[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) y[i] = row_of<FORM>(j, lane * 4 + i, bits);
          asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                       ::"r"(smem_u32(d + lane * 4 * W)), "l"((uint64_t)&map), "r"(0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]), "r"(smem_u32(&full[s])) : "memory");
        }
      } else if (FORM == BULK) {
#pragma unroll
        for (int i = 0; i < ROWS / 32; ++i) { const uint32_t r = lane + 32 * i; bulk_g2s(d + r * W, src + (size_t)row_of<FORM>(j, r, bits) * W, W, &full[s]); }
      } else if (FORM == CPASYNC) {
#pragma unroll
        for (int i = 0; i < ROWS / 32; ++i) { const uint32_t r = lane + 32 * i; const uint8_t* a = src + (size_t)row_of<FORM>(j, r, bits) * W;
#pragma unroll
          for (int c = 0; c < W / 16; ++c) cp_async16(d + r * W + c * 16, a + c * 16); }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&full[s])) : "memory");
      } else if (lane == 0) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(smem_u32(d)), "l"((uint64_t)&map), "r"(0), "r"(row_of<FORM>(j, 0, bits)), "r"(smem_u32(&full[s])) : "memory");
      }
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
    // wait for the last lap: slot s was used last in the previous lap if fewer tiles than stages remain
    const uint32_t cnt = blockIdx.x < tiles ? (tiles - 1 - blockIdx.x) / gridDim.x + 1 : 0;
    for (uint32_t n = cnt > (uint32_t)STAGES ? cnt - STAGES : 0; n < cnt; ++n) mbar_wait(&full[n % STAGES], (n / STAGES) & 1);
    if (FORM == CPASYNC) asm volatile("cp.async.wait_all;" ::: "memory");
  } else if (CHECK) {
    unsigned long long bad = 0, seen = 0; uint32_t j = blockIdx.x; int s = 0; uint32_t ph = 0;
    for (; j < tiles; j += gridDim.x) {
      mbar_wait(&full[s], ph);
      const uint32_t* d = (const uint32_t*)(sm + s * ROWS * W);
      for (uint32_t w = threadIdx.x; w < ROWS * W / 4; w += 128) { const uint32_t r = w / (W / 4), c = w % (W / 4); bad += d[w] != fmix(row_of<FORM>(j, r, bits)) + c; ++seen; }
      fence_proxy_async_smem(); mbar_arrive(&empty[s]);
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
    atomicAdd(&res[0], bad); atomicAdd(&res[1], seen);
  }
  __syncthreads();
  if (threadIdx.x == 0) { times[2 * blockIdx.x] = t0; times[2 * blockIdx.x + 1] = gtimer(); }
}
__global__ void k_fillr(uint32_t* p, size_t words, int w) { for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x) p[i] = fmix((uint32_t)(i / w)) + (uint32_t)(i % w); }
__global__ void k_flush(uint32_t* p, size_t n) { uint32_t a = 0; for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a ^= p[i]; if (a == 1u) p[0] = a; }

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                                CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiled encode_tiled; static uint32_t *d_src, *d_other; static uint64_t* d_t; static unsigned long long* d_res; static int nsm;
constexpr size_t BYTES = 1ull << 30;
template <int FORM, int W> void go() {
  const uint32_t nrows = BYTES / W, bits = __builtin_ctz(nrows), tiles = (uint32_t)(BYTES / W / ROWS);
  CUtensorMap m; const cuuint64_t dims[2] = {(cuuint64_t)W, nrows}, strides[1] = {(cuuint64_t)W}; const cuuint32_t box[2] = {(cuuint32_t)W, FORM == TILE ? ROWS : 1u}, es[2] = {1, 1};
  if (encode_tiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, d_src, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) { printf("encode failed\n"); exit(1); }
  const int sm = STAGES * (ROWS * W + 16);
  auto kc = k_gather<FORM, W, true>; auto kt = k_gather<FORM, W, false>;
  CK(cudaFuncSetAttribute(kc, cudaFuncAttributeMaxDynamicSharedMemorySize, sm)); CK(cudaFuncSetAttribute(kt, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  CK(cudaMemset(d_res, 0, 16)); kc<<<nsm, 160, sm>>>(m, (const uint8_t*)d_src, bits, tiles, d_t, d_res); CK(cudaGetLastError());
  unsigned long long h[2]; CK(cudaMemcpy(h, d_res, 16, cudaMemcpyDeviceToHost));
  const bool ok = h[0] == 0 && h[1] == BYTES / 4;
  std::vector<double> v; std::vector<uint64_t> t(2 * nsm);
  for (int r = 0; r < 6; ++r) {
    k_flush<<<nsm, 1024>>>(d_other, (512u << 20) / 4);
    kt<<<nsm, 160, sm>>>(m, (const uint8_t*)d_src, bits, tiles, d_t, d_res); CK(cudaGetLastError());
    CK(cudaMemcpy(t.data(), d_t, nsm * 16, cudaMemcpyDeviceToHost)); uint64_t a = ~0ull, b = 0; for (int i = 0; i < nsm; ++i) { a = std::min(a, t[2 * i]); b = std::max(b, t[2 * i + 1]); }
    if (r) v.push_back((double)(b - a));
  }
  printf("rows of %3d B, %-7s: %.2f TB/s   check %s (%llu of %llu words wrong)\n", W, kF[FORM], (double)tiles * ROWS * W / stat_of(v).med / 1e3, ok ? "PASS" : "FAIL", h[0], h[1]); fflush(stdout);
}
template <int W> void width() {
  k_fillr<<<nsm, 1024>>>(d_src, BYTES / 4, W / 4); CK(cudaDeviceSynchronize());
  go<GATHER4, W>(); go<BULK, W>(); go<CPASYNC, W>(); go<TILE, W>();
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  nsm = print_env("gather");
  cudaDriverEntryPointQueryResult q; CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode_tiled, 12000, cudaEnableDefault, &q));
  CK(cudaMalloc(&d_src, BYTES)); CK(cudaMalloc(&d_other, 512u << 20)); CK(cudaMemset(d_other, 0, 512u << 20)); CK(cudaMalloc(&d_t, nsm * 16)); CK(cudaMalloc(&d_res, 16));
  width<64>(); width<128>(); width<256>();
  return 0;
}
