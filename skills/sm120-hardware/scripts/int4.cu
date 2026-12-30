// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// int4.cu: signed 4-bit operands through the INT8 tensor core of sm_120.
// ldmatrix.sync.aligned.m8n16.{x1,x2,x4}.shared.s8.s4 (PTX 9.4, CUDA 13.4; sm_120f, sm_120a, sm_121a) reads 8 bytes of
// packed signed 4-bit values per row, the first value in the low nibble, and delivers 16 sign-extended bytes: lane
// 4 g + t gets bytes 4 t .. 4 t + 3 of row g of each matrix. An m16n8k32 s8 MMA then runs on INT4 data at the INT8 rate.
//   check: 1,024 random 16 x 16 x 32 products per mix (INT8 x INT8, INT8 x INT4, INT4 x INT8, INT4 x INT4), exact
//   load:  cycles per ldmatrix.x4 per SM, .s8.s4 against .b16, 1 to 16 warps
//   rate:  cycles per MMA per SM with both operands read from shared memory (8 warps, warp tile 32 x 32), against the
//          u4 MMA (k64, two IMMAs and shifts) on packed nibbles and against INT8 x INT8
// Build: needs a ptxas of CUDA 13.4 or newer. With an older toolkit the program builds and says so; to try it then:
//          PTXAS=<newer ptxas> ./with_ptxas.sh -O3 -std=c++17 -I. -gencode arch=compute_120a,code=sm_120a -DHAVE_LDMATRIX_S4 -o int4 int4.cu
#include "micro.cuh"
#if defined(HAVE_LDMATRIX_S4) || __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4)
DEVI void ldm_s4_x4(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.s8.s4 {%0,%1,%2,%3},[%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
// A: 16 rows; B: 16 columns (two tiles of 8). INT8 rows are 32 bytes, INT4 rows 16 bytes, linear: the eight rows of a
// matrix then hit eight banks. Matrix 0 and 1 of an INT4 load are the first eight bytes of the rows, 2 and 3 the second.
template <int A4> DEVI void load_a(uint32_t base, int lane, uint32_t (&a)[4]) {   // register r: row g + 8 (r & 1), word t + 4 (r >> 1)
  const uint32_t rr = lane & 7, mx = lane >> 3;
  if (A4) ldm_s4_x4(base + (rr + 8 * (mx & 1)) * 16 + 8 * (mx >> 1), a);
  else ldm_x4(base + (rr + 8 * (mx & 1)) * 32 + 16 * (mx >> 1), a);
}
template <int B4> DEVI void load_b(uint32_t base, int lane, uint32_t (&b)[4]) {   // b[0], b[1]: columns 0-7; b[2], b[3]: columns 8-15
  const uint32_t rr = lane & 7, mx = lane >> 3;
  if (B4) ldm_s4_x4(base + (rr + 8 * (mx >> 1)) * 16 + 8 * (mx & 1), b);
  else ldm_x4(base + (rr + 8 * (mx >> 1)) * 32 + 16 * (mx & 1), b);
}
template <int A4, int B4> __global__ void k_check(const uint8_t* A, const uint8_t* B, int32_t* D) {
  __shared__ __align__(128) uint8_t sa[512], sb[512];
  const int ra = A4 ? 16 : 32, rb = B4 ? 16 : 32;
  for (int i = threadIdx.x; i < 16 * ra; i += 32) sa[i] = A[(size_t)blockIdx.x * 16 * ra + i];
  for (int i = threadIdx.x; i < 16 * rb; i += 32) sb[i] = B[(size_t)blockIdx.x * 16 * rb + i];
  __syncthreads();
  uint32_t a[4], b[4], c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
  load_a<A4>(smem_u32(sa), threadIdx.x, a); load_b<B4>(smem_u32(sb), threadIdx.x, b);
  const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
  mma_op<I8>(c0, a, b0); mma_op<I8>(c1, a, b1);
  const int g = threadIdx.x >> 2, t = threadIdx.x & 3;
  for (int i = 0; i < 4; ++i) {
    D[blockIdx.x * 256 + (g + 8 * (i >> 1)) * 16 + 2 * t + (i & 1)] = c0[i];
    D[blockIdx.x * 256 + (g + 8 * (i >> 1)) * 16 + 8 + 2 * t + (i & 1)] = c1[i];
  }
}
template <int S4> __global__ void k_load(int iters, long long* span, uint32_t* sink) {
  __shared__ __align__(1024) uint8_t sm[32768];
  for (int i = threadIdx.x; i < 32768; i += blockDim.x) sm[i] = (uint8_t)(i * 37 + 11);
  __syncthreads();
  const uint32_t base = smem_u32(sm), warp = threadIdx.x >> 5, lane = threadIdx.x & 31; uint32_t acc = 0;
  const long long t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      uint32_t r[4]; const uint32_t a = base + ((warp * 2048 + u * 256 + (lane >> 3) * 1024) & 32767) + (lane & 7) * 16;   // eight banks per matrix
      if (S4) ldm_s4_x4(a, r); else ldm_x4(a, r);
      acc ^= r[0] ^ r[1] ^ r[2] ^ r[3];
    }
  __syncwarp();
  if (acc == 0x12345678u) sink[0] = acc;
  __syncthreads();
  if (threadIdx.x == 0) *span = clock64() - t0;
}
// MODE 0: INT8 x INT8 (.b16 loads, s8 MMA)  1: INT4 x INT4 (.s8.s4 loads, s8 MMA)  2: INT4 x INT4 (.b16 loads of packed nibbles, u4 MMA k64)  3: INT8 x INT4
template <int MODE> __global__ void __launch_bounds__(256, 1) k_rate(int iters, long long* span, uint32_t* sink) {
  __shared__ __align__(1024) uint8_t sm[16384];
  for (int i = threadIdx.x; i < 16384; i += blockDim.x) sm[i] = (uint8_t)(i * 37 + 11);
  __syncthreads();
  const uint32_t base = smem_u32(sm) + (threadIdx.x >> 5) * 1024, lane = threadIdx.x & 31;
  uint32_t c[2][4][4];
#pragma unroll
  for (int i = 0; i < 32; ++i) c[i >> 4][(i >> 2) & 3][i & 3] = 0;
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    uint32_t a[2][4], b[2][4];   // warp tile 32 x 32: two row tiles of 16, two loads of 16 columns
#pragma unroll
    for (int i = 0; i < 2; ++i) { if (MODE == 1) load_a<1>(base + i * 256, lane, a[i]); else load_a<0>(base + i * 512, lane, a[i]); }
#pragma unroll
    for (int j = 0; j < 2; ++j) { if (MODE == 1 || MODE == 3) load_b<1>(base + j * 256, lane, b[j]); else load_b<0>(base + j * 512, lane, b[j]); }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t bb[2] = {b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]};
        if (MODE == 2) mma_op<U4>(c[i][j], a[i], bb); else mma_op<I8>(c[i][j], a[i], bb);
      }
  }
  uint32_t x = 0;
#pragma unroll
  for (int i = 0; i < 32; ++i) x ^= c[i >> 4][(i >> 2) & 3][i & 3];
  __syncwarp();
  if (x == 0x12345678u) sink[0] = x;
  __syncthreads();
  if (threadIdx.x == 0) *span = clock64() - t0;
}
static uint32_t rnd() { static uint64_t s = 88172645463325252ull; s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
template <int A4, int B4> void check() {
  const int CASES = 1024, ra = A4 ? 16 : 32, rb = B4 ? 16 : 32;
  std::vector<uint8_t> A((size_t)CASES * 16 * ra), B((size_t)CASES * 16 * rb); std::vector<int32_t> D(CASES * 256);
  for (auto& v : A) v = (uint8_t)rnd();
  for (auto& v : B) v = (uint8_t)rnd();
  uint8_t *dA, *dB; int32_t* dD; CK(cudaMalloc(&dA, A.size())); CK(cudaMalloc(&dB, B.size())); CK(cudaMalloc(&dD, D.size() * 4));
  CK(cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, B.data(), B.size(), cudaMemcpyHostToDevice));
  k_check<A4, B4><<<CASES, 32>>>(dA, dB, dD); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost));
  auto val = [](const uint8_t* row, int k, int four) { return four ? (int)((int8_t)((row[k / 2] >> (4 * (k & 1))) << 4) >> 4) : (int)(int8_t)row[k]; };
  size_t bad = 0;
  for (int c = 0; c < CASES; ++c) for (int m = 0; m < 16; ++m) for (int n = 0; n < 16; ++n) {
    int ref = 0; for (int k = 0; k < 32; ++k) ref += val(&A[((size_t)c * 16 + m) * ra], k, A4) * val(&B[((size_t)c * 16 + n) * rb], k, B4);
    bad += D[c * 256 + m * 16 + n] != ref;
  }
  printf("check %s x %s through the s8 MMA: %s, %zu wrong of %d\n", A4 ? "INT4" : "INT8", B4 ? "INT4" : "INT8", bad ? "FAIL" : "PASS", bad, CASES * 256);
  for (void* p : {(void*)dA, (void*)dB, (void*)dD}) cudaFree(p);
  if (bad) exit(2);
}
static long long* d_span; static uint32_t* d_sink;
template <int S4> void load(const char* what) {
  printf("load  %-44s cycles per ldmatrix per SM at 1/2/4/8/16 warps:", what);
  for (int w : {1, 2, 4, 8, 16}) {
    auto run = [&](int it) { std::vector<double> v; long long x; for (int r = 0; r < 7; ++r) { k_load<S4><<<1, w * 32>>>(it, d_span, d_sink); CK(cudaGetLastError()); CK(cudaMemcpy(&x, d_span, 8, cudaMemcpyDeviceToHost)); v.push_back((double)x); } return stat_of(v).med; };
    printf(" %5.2f", (run(192) - run(64)) / (128.0 * 8 * w));
  }
  printf("   (512 B of registers each)\n");
}
template <int MODE> void rate(const char* what, int macs) {
  auto run = [&](int it) { std::vector<double> v; long long x; for (int r = 0; r < 7; ++r) { k_rate<MODE><<<1, 256>>>(it, d_span, d_sink); CK(cudaGetLastError()); CK(cudaMemcpy(&x, d_span, 8, cudaMemcpyDeviceToHost)); v.push_back((double)x); } return stat_of(v).med; };
  const double cyc = (run(1536) - run(512)) / (1024.0 * 8 * 8);
  printf("rate  %-60s %5.2f cycles per MMA per SM = %4.0f MAC per clock\n", what, cyc, macs / cyc);
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("int4");
  CK(cudaMalloc(&d_span, 8)); CK(cudaMalloc(&d_sink, 64));
  check<0, 0>(); check<0, 1>(); check<1, 0>(); check<1, 1>();
  load<1>("ldmatrix.m8n16.x4 .s8.s4 (256 B of shared memory)"); load<0>("ldmatrix.m8n8.x4 .b16 (512 B of shared memory)");
  rate<0>("INT8 x INT8, ldmatrix .b16, s8 MMA (k32)", 4096);
  rate<3>("INT8 x INT4, B by ldmatrix .s8.s4, s8 MMA (k32)", 4096);
  rate<1>("INT4 x INT4, ldmatrix .s8.s4, s8 MMA (k32)", 4096);
  rate<2>("INT4 x INT4, packed nibbles by ldmatrix .b16, u4 MMA (k64)", 8192);
  return 0;
}
#else
int main() {
  print_env("int4");
  printf("ldmatrix .s8.s4 needs a ptxas of CUDA 13.4 or newer (PTX 9.4); this toolkit is %d.%d. See the header of int4.cu.\n", __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
  return 0;
}
#endif
