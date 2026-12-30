// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// smem_feed.cu: can shared memory feed the sm_120 tensor cores? mma.sync takes A and B from registers only, so every
// operand crosses the shared-memory port through ldmatrix (or LDS) first.
//   port:  bytes per clock per SM of ldmatrix (x1, x2, x4; swizzled, linear 128-B rows, linear 16-B rows), LDS and STS.
//   tile:  one CTA of W warps, each computing an MT x NT tile: per K step ldmatrix.x4 of A (MT / 16) and B (NT / 16),
//          then (MT / 16) (NT / 8) mma.sync. Operands in 128-B swizzled K-major rows, 32 bytes per K step.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o smem_feed smem_feed.cu
#include "micro.cuh"

enum Op { LDM4_SW = 0, LDM4_ROW128, LDM4_ROW16, LDM2_SW, LDM1_SW, LDS16, LDS8, LDS4, STS16, STS4, OPS };
static const char* const kOp[OPS] = {"ldmatrix.x4 swizzled 128-B rows", "ldmatrix.x4 linear 128-B rows", "ldmatrix.x4 linear 16-B rows",
                                     "ldmatrix.x2 swizzled 128-B rows", "ldmatrix.x1 swizzled 128-B rows", "LDS.128", "LDS.64", "LDS.32", "STS.128", "STS.32"};
__host__ __device__ constexpr int kBytesOf(int op) { return op == LDM2_SW || op == LDS8 ? 256 : op == LDM1_SW || op == LDS4 || op == STS4 ? 128 : 512; }

// Address of row r, byte x (multiple of 16) in 128-B rows with the 128B swizzle: 16-B chunk XOR (row mod 8).
DEVI uint32_t sw128(uint32_t base, uint32_t r, uint32_t x) { return base + r * 128 + (x ^ ((r & 7) << 4)); }

template <int OP, bool DEP>
__global__ void k_port(int iters, long long* span, uint32_t* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = smem_u32(sm);
  const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t* s4 = (uint32_t*)sm;
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) s4[i] = 0;
  __syncthreads();
  uint32_t ad[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {  // 8 different 512-B pieces per warp inside 32 KB
    const uint32_t row0 = (warp * 16 + (j >> 1) * 32) & 255, col = (j & 1) * 32, m = lane >> 3, r = lane & 7;
    if (OP == LDM4_SW || OP == LDM2_SW || OP == LDM1_SW) ad[j] = sw128(base, row0 + r + 8 * (m & 1), col + 16 * (m >> 1));
    else if (OP == LDM4_ROW128) ad[j] = base + (row0 + r + 8 * (m & 1)) * 128 + col + 16 * (m >> 1);
    else if (OP == LDM4_ROW16) ad[j] = base + (((warp * 8 + j) * 512) & 32767) + lane * 16;
    else ad[j] = base + (((warp * 8 + j) * 512) & 32767) + lane * (kBytesOf(OP) / 32);
  }
  uint32_t acc = 0, dep = 0;
  __syncthreads();
  const long long t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t p = DEP ? ad[j] + dep : ad[j];
      uint32_t r[4] = {0, 0, 0, 0};
      if (OP == LDM4_SW || OP == LDM4_ROW128 || OP == LDM4_ROW16) ldm_x4(p, r);
      if (OP == LDM2_SW) asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(p) : "memory");
      if (OP == LDM1_SW) asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0},[%1];" : "=r"(r[0]) : "r"(p) : "memory");
      if (OP == LDS16) asm volatile("ld.volatile.shared.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p) : "memory");
      if (OP == LDS8) asm volatile("ld.volatile.shared.v2.b32 {%0,%1},[%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(p) : "memory");
      if (OP == LDS4) asm volatile("ld.volatile.shared.b32 %0,[%1];" : "=r"(r[0]) : "r"(p) : "memory");
      if (OP == STS16) asm volatile("st.volatile.shared.v4.b32 [%0],{%1,%1,%1,%1};" ::"r"(p), "r"(acc) : "memory");
      if (OP == STS4) asm volatile("st.volatile.shared.b32 [%0],%1;" ::"r"(p), "r"(acc) : "memory");
      if (DEP) dep = r[0];
      acc ^= r[0] ^ r[1];
      acc ^= r[2] ^ r[3];
    }
  }
  __syncthreads();
  const long long t1 = clock64();
  if (acc == 0x12345678u) sink[0] = acc;
  if (threadIdx.x == 0) *span = t1 - t0;
}

template <int KIND, int MT, int NT>
__global__ void k_tile(int iters, long long* span, uint32_t* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int NA = MT / 16, NB = NT / 16;
  const uint32_t base = smem_u32(sm), lane = threadIdx.x & 31, warp = threadIdx.x >> 5, m = lane >> 3, r = lane & 7;
  uint32_t* s4 = (uint32_t*)sm;
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) s4[i] = i * 0x01010101u & (kind_k(KIND) == 16 ? 0x3FFF3FFFu : 0x77777777u);
  __syncthreads();
  uint32_t c[NA][2 * NB][4], pa[NA], pb[NB];
#pragma unroll
  for (int i = 0; i < NA; ++i) pa[i] = sw128(base, ((warp * MT + 16 * i) & 127) + r + 8 * (m & 1), 16 * (m >> 1));
#pragma unroll
  for (int i = 0; i < NB; ++i) pb[i] = sw128(base + 16384, ((warp * NT + 16 * i) & 127) + r + 8 * (m >> 1), 16 * (m & 1));
#pragma unroll
  for (int i = 0; i < NA * 2 * NB * 4; ++i) c[i / (8 * NB)][(i / 4) % (2 * NB)][i & 3] = 0;
  const uint32_t one = KIND == NVF4 ? 0x38383838u : 0x7F7F7F7Fu;
  __syncthreads();
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it)
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // four K steps of 32 bytes: one 128-B row; XOR 32 k moves the swizzled address
      uint32_t a[NA][4], b[NB][4];
#pragma unroll
      for (int i = 0; i < NA; ++i) ldm_x4(pa[i] ^ (32 * k), a[i]);
#pragma unroll
      for (int i = 0; i < NB; ++i) ldm_x4(pb[i] ^ (32 * k), b[i]);
#pragma unroll
      for (int i = 0; i < NA; ++i)
#pragma unroll
        for (int j = 0; j < 2 * NB; ++j) {
          const uint32_t bb[2] = {b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]};
          mma_op<KIND>(c[i][j], a[i], bb, one, one);
        }
    }
  uint32_t x = 0;
#pragma unroll
  for (int i = 0; i < NA * 2 * NB * 4; ++i) x ^= c[i / (8 * NB)][(i / 4) % (2 * NB)][i & 3];
  __syncwarp();
  if (x == 0x12345678u) sink[0] = x;
  __syncthreads();
  const long long t1 = clock64();
  if (threadIdx.x == 0) *span = t1 - t0;
}

static long long* d_span; static uint32_t* d_sink;
template <class K> double med(K k, int warps, int iters) {
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768));
  std::vector<double> v; long long h;
  for (int r = 0; r < 7; ++r) {
    k<<<1, warps * 32, 32768>>>(iters, d_span, d_sink);
    CK(cudaGetLastError()); CK(cudaMemcpy(&h, d_span, 8, cudaMemcpyDeviceToHost)); v.push_back((double)h);
  }
  return stat_of(v).med;
}
template <int OP> void port() {
  printf("port  %-32s B/clk/SM at 1/2/4/8/16 warps:", kOp[OP]);
  for (int w : {1, 2, 4, 8, 16}) printf(" %6.1f", 128.0 * 8 * w * kBytesOf(OP) / (med(k_port<OP, false>, w, 192) - med(k_port<OP, false>, w, 64)));
  if (OP < STS16) printf("  latency %5.1f cycles", (med(k_port<OP, true>, 1, 192) - med(k_port<OP, true>, 1, 64)) / (128.0 * 8));
  printf("\n");
}
template <int KIND, int MT, int NT> void tile() {
  const double n = (MT / 16) * (NT / 8) * 4 * 64.0, bytes = 512.0 * (MT / 16 + NT / 16) / ((MT / 16) * (NT / 8));
  printf("tile  %-22s %2d x %2d  operand bytes per MMA %5.0f | cycles per MMA per SM at 4/8/12/16 warps:", kKindName[KIND], MT, NT, bytes);
  for (int w : {4, 8, 12, 16}) {
    if (w * 32 * (MT * NT / 32 + 40) > 65536) { printf("     -"); continue; }
    printf(" %5.2f", (med(k_tile<KIND, MT, NT>, w, 96) - med(k_tile<KIND, MT, NT>, w, 32)) / (n * w));
  }
  printf("\n"); fflush(stdout);
}
template <int KIND> void tiles() {
  tile<KIND, 16, 16>(); tile<KIND, 16, 32>(); tile<KIND, 32, 16>(); tile<KIND, 32, 32>(); tile<KIND, 32, 64>(); tile<KIND, 64, 32>(); tile<KIND, 64, 64>();
}
template <int OP> void ports() { port<OP>(); if constexpr (OP + 1 < OPS) ports<OP + 1>(); }
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("smem_feed");
  CK(cudaMalloc(&d_span, 64)); CK(cudaMalloc(&d_sink, 64));
  ports<0>();
  tiles<BF16>(); tiles<E4M3>(); tiles<MXF8>(); tiles<NVF4>();
  return 0;
}
