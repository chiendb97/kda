// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// mma_kinds.cu: every mma.sync kind on sm_120: numerical check against a double-precision reference, where the scale
// factors of the block-scaled kinds come from, dependent latency, throughput of one SM and of the whole GPU.
//   check:  1,024 random 16 x 8 products per kind (two accumulating MMAs), fragments built with the layout in micro.cuh.
//   map:    all scale factors 1 except one byte of one lane, which is 2; the changed elements of D name its row / column
//           and its K block. A[k] = 2^(K block), B = 1.
//   rate:   slope between two iteration counts of 4 independent accumulator chains per warp, operands in registers.
//   pairs:  the same slope for every pair of FP8, FP6 and FP4 operand types of the two m16n8k32 kinds.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o mma_kinds mma_kinds.cu
#include "micro.cuh"
#include <cmath>

template <int KIND>
__global__ void k_check(const uint32_t* A, const uint32_t* B, const uint8_t* SA, const uint8_t* SB, uint32_t* D) {
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  A += blockIdx.x * 2 * 16 * 8; B += blockIdx.x * 2 * 8 * 8; SA += blockIdx.x * 2 * 64; SB += blockIdx.x * 2 * 32;
  uint32_t c[4] = {0, 0, 0, 0};
  for (int s = 0; s < 2; ++s) {
    uint32_t a[4], b[2], sfa = 0, sfb = 0;
    for (int r = 0; r < 4; ++r) a[r] = A[s * 128 + (g + 8 * (r & 1)) * 8 + t + 4 * (r >> 1)];
    for (int r = 0; r < 2; ++r) b[r] = B[s * 64 + g * 8 + t + 4 * r];
    // lanes t = 0, 1 carry A's scale factors of rows g, g + 8; lane t = 0 carries B's of column g; byte = K block
    if (t < 2) for (int k = 0; k < 4; ++k) sfa |= (uint32_t)SA[s * 64 + (g + 8 * t) * 4 + k] << (8 * k);
    if (t == 0) for (int k = 0; k < 4; ++k) sfb |= (uint32_t)SB[s * 32 + g * 4 + k] << (8 * k);
    mma_op<KIND>(c, a, b, sfa, sfb);
  }
  uint32_t* d = D + blockIdx.x * 128;
  if (kind_acc16(KIND)) {
    uint16_t* h = (uint16_t*)c;
    for (int i = 0; i < 4; ++i) d[(g + 8 * (i >> 1)) * 8 + 2 * t + (i & 1)] = h[i];
  } else {
    for (int i = 0; i < 4; ++i) d[(g + 8 * (i >> 1)) * 8 + 2 * t + (i & 1)] = c[i];
  }
}

// CTA b perturbs byte (b & 3) of lane (b >> 2) & 31 of A's (b < 128) or B's scale-factor register.
template <int KIND, int BA, int TA, int BB, int TB>
__global__ void k_map(float* D) {
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3, blk = blockIdx.x;
  const uint32_t one = KIND == NVF4 ? 0x38383838u : 0x7F7F7F7Fu, inc = KIND == NVF4 ? 0x08u : 0x01u;  // 1.0; 2.0 - 1.0
  uint32_t a[4], b[2], c[4] = {0, 0, 0, 0};
  for (int r = 0; r < 4; ++r) {
    const int word = t + 4 * (r >> 1);
    if (KIND == MXF8) a[r] = 0x38383838u;                          // e4m3 1.0
    else a[r] = (word >> 1) == 0 ? 0x11111111u : (word >> 1) == 1 ? 0x22222222u : (word >> 1) == 2 ? 0x44444444u : 0x66666666u;  // e2m1 0.5, 1, 2, 4
  }
  for (int r = 0; r < 2; ++r) b[r] = KIND == MXF8 ? 0x38383838u : 0x22222222u;  // 1.0
  uint32_t sfa = one, sfb = one;
  if (((blk >> 2) & 31) == lane) (blk < 128 ? sfa : sfb) += inc << (8 * (blk & 3));
  mma_op<KIND, BA, TA, BB, TB>(c, a, b, sfa, sfb);
  for (int i = 0; i < 4; ++i) D[blk * 128 + (g + 8 * (i >> 1)) * 8 + 2 * t + (i & 1)] = __uint_as_float(c[i]);
}

template <int KIND, int CH>
__global__ void k_rate(int iters, const uint32_t* src, long long* span, uint32_t* sink, unsigned long long* tm) {
  uint32_t a[CH][4], b[CH][2], c[CH][4], sa = 0x7F7F7F7Fu, sb = 0x7F7F7F7Fu;
  if (KIND == NVF4) sa = sb = 0x38383838u;
#pragma unroll
  for (int j = 0; j < CH; ++j) {
#pragma unroll
    for (int r = 0; r < 4; ++r) { a[j][r] = src[(threadIdx.x * 24 + j * 6 + r) & 16383]; c[j][r] = 0; }
    b[j][0] = src[(threadIdx.x * 24 + j * 6 + 4) & 16383]; b[j][1] = src[(threadIdx.x * 24 + j * 6 + 5) & 16383];
  }
  __syncthreads();
  const uint64_t g0 = gtimer();
  const long long t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i)
#pragma unroll 4
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int j = 0; j < CH; ++j) mma_op<KIND>(c[j], a[j], b[j], sa, sb);
  uint32_t x = 0;
#pragma unroll
  for (int j = 0; j < CH; ++j) x ^= c[j][0] ^ c[j][1] ^ c[j][2] ^ c[j][3];
  __syncwarp();
  if (x == 0x12345678u) sink[0] = x;
  __syncthreads();
  const long long t1 = clock64();
  if (threadIdx.x == 0) {
    span[blockIdx.x] = t1 - t0;
    if (tm) { atomicMin(&tm[0], (unsigned long long)g0); atomicMax(&tm[1], (unsigned long long)gtimer()); }
  }
}

// Every operand pair of kind::f8f6f4 (SC = 0) and kind::mxf8f6f4 (SC = 1), FP32 accumulation.
static const char* const kT[5] = {"e4m3", "e5m2", "e3m2", "e2m3", "e2m1"};
template <int IA, int IB, int SC> DEVI void mma_pair(uint32_t (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa, uint32_t sfb) {
  constexpr int BA = 0, TA = 0, BB = 0, TB = 0;
  float f0 = __uint_as_float(c[0]), f1 = __uint_as_float(c[1]), f2 = __uint_as_float(c[2]), f3 = __uint_as_float(c[3]);
#define PAIR_(ia, ib, ta, tb) if constexpr (IA == ia && IB == ib) { \
    if constexpr (SC) MMA_BS_("m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32." ta "." tb ".f32.ue8m0"); \
    else MMA_F32_("m16n8k32.row.col.kind::f8f6f4.f32." ta "." tb ".f32"); }
#define ROW_(ia, ta) PAIR_(ia, 0, ta, "e4m3") PAIR_(ia, 1, ta, "e5m2") PAIR_(ia, 2, ta, "e3m2") PAIR_(ia, 3, ta, "e2m3") PAIR_(ia, 4, ta, "e2m1")
  ROW_(0, "e4m3") ROW_(1, "e5m2") ROW_(2, "e3m2") ROW_(3, "e2m3") ROW_(4, "e2m1")
  c[0] = __float_as_uint(f0); c[1] = __float_as_uint(f1); c[2] = __float_as_uint(f2); c[3] = __float_as_uint(f3);
}
template <int IA, int IB, int SC>
__global__ void k_pair(int iters, const uint32_t* src, long long* span, uint32_t* sink) {
  uint32_t a[4][4], b[4][2], c[4][4]; const uint32_t one = 0x7F7F7F7Fu;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int r = 0; r < 4; ++r) { a[j][r] = src[(threadIdx.x * 24 + j * 6 + r) & 16383] & 0x3C3C3C3Cu; c[j][r] = 0; }
    b[j][0] = src[(threadIdx.x * 24 + j * 6 + 4) & 16383] & 0x3C3C3C3Cu; b[j][1] = src[(threadIdx.x * 24 + j * 6 + 5) & 16383] & 0x3C3C3C3Cu;
  }
  __syncthreads();
  const long long t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int j = 0; j < 4; ++j) mma_pair<IA, IB, SC>(c[j], a[j], b[j], one, one);
  uint32_t x = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) x ^= c[j][0] ^ c[j][1] ^ c[j][2] ^ c[j][3];
  __syncwarp();
  if (x == 0x12345678u) sink[0] = x;
  __syncthreads();
  if (threadIdx.x == 0) span[0] = clock64() - t0;
}

static double dec(int e, int m, int bias, uint32_t v) {  // e exponent bits, m mantissa bits, sign on top
  const int ex = (v >> m) & ((1 << e) - 1), ma = v & ((1 << m) - 1);
  const double s = (v >> (e + m)) & 1 ? -1 : 1;
  return s * (ex ? ldexp(1.0 + ma / double(1 << m), ex - bias) : ldexp(ma / double(1 << m), 1 - bias));
}
struct Fmt { int bits, e, m, bias; };
static Fmt fmt_a(int k) {
  switch (k) {
    case F16: case F16_ACC16: return {16, 5, 10, 15}; case BF16: return {16, 8, 7, 127}; case TF32: return {32, 8, 10, 127};
    case E5M2: return {8, 5, 2, 15}; case F4PAD: return {-4, 2, 1, 1};
    case MXF6: return {8, 3, 2, 3};
    case MXF4: case NVF4: case NVF4_UE8: return {4, 2, 1, 1};
    default: return {8, 4, 3, 7};
  }
}
static Fmt fmt_b(int k) { return k == F8F6 ? Fmt{8, 2, 3, 1} : k == MXF8F4 ? Fmt{-4, 2, 1, 1} : k == MXF8F6 ? Fmt{8, 3, 2, 3} : fmt_a(k); }
static uint32_t rnd() { static uint64_t s = 88172645463325252ull; s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
// Fill rows of 32 bytes with random finite values of moderate size; val[row * K + k] is the decoded value.
static void fill(std::vector<uint32_t>& w, std::vector<double>& val, int kind, bool is_b, int K, size_t rows) {
  const Fmt f = is_b ? fmt_b(kind) : fmt_a(kind);
  uint8_t* p = (uint8_t*)w.data();
  for (size_t r = 0; r < rows; ++r)
    for (int k = 0; k < K; ++k) {
      double v; uint32_t bits;
      if (kind == I8) { bits = rnd() & 255; v = (int8_t)bits; p[r * 32 + k] = bits; }
      else if (kind == U4) { bits = rnd() & 15; v = bits; p[r * 32 + k / 2] |= bits << (4 * (k & 1)); }
      else {
        const int sh = f.e + f.m;
        uint32_t ex = f.e >= 4 ? f.bias - 2 + rnd() % 4 : rnd() & ((1 << f.e) - 1);  // FP6 and FP4 have no NaN or infinity
        bits = ((rnd() & 1) << sh) | (ex << f.m) | (rnd() & ((1 << f.m) - 1));
        v = dec(f.e, f.m, f.bias, bits);
        if (kind == TF32) { uint32_t x = bits << 13; memcpy(p + r * 32 + 4 * k, &x, 4); }
        else if (f.bits == 16) { uint16_t x = bits; memcpy(p + r * 32 + 2 * k, &x, 2); }
        else if (f.bits == 4) p[r * 32 + k / 2] |= bits << (4 * (k & 1));
        else if (f.bits == -4) p[r * 32 + k] = bits << 2;  // e2m1 in bits 5:2 of a byte
        else p[r * 32 + k] = bits;
      }
      val[r * K + k] = v;
    }
}

template <int KIND> void check() {
  constexpr int K = kind_k(KIND), CASES = 1024;
  const int nsf = KIND == NVF4 || KIND == NVF4_UE8 ? 4 : KIND == MXF4 ? 2 : 1;
  std::vector<uint32_t> A(CASES * 2 * 128, 0), B(CASES * 2 * 64, 0), D(CASES * 128);
  std::vector<double> va(CASES * 2 * 16 * K), vb(CASES * 2 * 8 * K);
  std::vector<uint8_t> SA(CASES * 2 * 64), SB(CASES * 2 * 32);
  fill(A, va, KIND, false, K, CASES * 2 * 16);
  fill(B, vb, KIND, true, K, CASES * 2 * 8);
  auto sf = [&](uint8_t& s) { s = KIND == NVF4 ? 0x28 + rnd() % 32 : 125 + rnd() % 5; };
  for (auto& s : SA) sf(s);
  for (auto& s : SB) sf(s);
  auto sv = [&](uint8_t s) { return KIND == NVF4 ? dec(4, 3, 7, s & 0x7F) : ldexp(1.0, s - 127); };
  uint32_t *dA, *dB, *dD; uint8_t *dSA, *dSB;
  CK(cudaMalloc(&dA, A.size() * 4)); CK(cudaMalloc(&dB, B.size() * 4)); CK(cudaMalloc(&dD, D.size() * 4));
  CK(cudaMalloc(&dSA, SA.size())); CK(cudaMalloc(&dSB, SB.size()));
  CK(cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dSA, SA.data(), SA.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dSB, SB.data(), SB.size(), cudaMemcpyHostToDevice));
  k_check<KIND><<<CASES, 32>>>(dA, dB, dSA, dSB, dD);
  CK(cudaGetLastError());
  CK(cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost));
  double worst = 0; size_t bad = 0;
  for (int c = 0; c < CASES; ++c) for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
    double ref = 0, mag = 0;
    for (int s = 0; s < 2; ++s) for (int k = 0; k < K; ++k) {
      double x = va[((c * 2 + s) * 16 + m) * (size_t)K + k] * vb[((c * 2 + s) * 8 + n) * (size_t)K + k];
      if (kind_scaled(KIND)) x *= sv(SA[(c * 2 + s) * 64 + m * 4 + k * nsf / K]) * sv(SB[(c * 2 + s) * 32 + n * 4 + k * nsf / K]);
      ref += x; mag += fabs(x);
    }
    const uint32_t d = D[c * 128 + m * 8 + n];
    double got; float f; memcpy(&f, &d, 4);
    got = KIND == I8 || KIND == U4 ? (double)(int32_t)d : kind_acc16(KIND) ? dec(5, 10, 15, d) : (double)f;
    const double err = fabs(got - ref) / (mag > 0 ? mag : 1);
    worst = std::max(worst, err);
    bad += err > (kind_acc16(KIND) ? 2e-3 : 1e-5);
  }
  printf("check %-22s K=%2d  %s  wrong elements %zu of %d, worst |error| / sum|a b| = %.1e\n", kKindName[KIND], K, bad ? "FAIL" : "PASS", bad, CASES * 128, worst);
  for (void* p : {(void*)dA, (void*)dB, (void*)dD, (void*)dSA, (void*)dSB}) cudaFree(p);
}

template <int KIND, int BA, int TA, int BB, int TB> void map(const char* what) {
  float* d; std::vector<float> h(256 * 128);
  CK(cudaMalloc(&d, h.size() * 4));
  k_map<KIND, BA, TA, BB, TB><<<256, 32>>>(d);
  CK(cudaGetLastError());
  CK(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost)); cudaFree(d);
  // base D without perturbation: lanes that feed nothing leave it unchanged; take the most common value
  std::vector<float> v(h); std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); const float base = v[v.size() / 2];
  // expected: A: lanes with t >> 1 == TA, row = g + 8 (t & 1); B: lanes with t == TB, column g
  int used = 0, wrong = 0;
  for (int blk = 0; blk < 256; ++blk) {
    const int by = blk & 3, lane = (blk >> 2) & 31, g = lane >> 2, t = lane & 3; const bool isA = blk < 128;
    const int nsf = KIND == MXF8 ? 1 : KIND == MXF4 ? 2 : 4, sel = isA ? BA : BB;
    const bool feeds = (isA ? (t >> 1) == TA : t == TB) && by >= sel && by < sel + nsf;
    const int kb = by - sel; // K block fed by this byte
    double add = 0;
    if (feeds) for (int w = 0; w < 8; ++w) if (w * nsf / 8 == kb) add += KIND == MXF8 ? 4.0 : 8 * (w / 2 == 0 ? 0.5 : w / 2 == 1 ? 1.0 : w / 2 == 2 ? 2.0 : 4.0);
    bool any = false;
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
      const bool here = feeds && (isA ? m == g + 8 * (t & 1) : n == g);
      const float got = h[blk * 128 + m * 8 + n], want = base + (here ? add : 0);
      wrong += got != want; any |= got != base;
    }
    used += any;
  }
  printf("map   %-28s byte,thread A {%d,%d} B {%d,%d}: %3d of 256 (lane, byte) pairs feed the MMA; formula %s\n", what, BA, TA, BB, TB, used, wrong ? "WRONG" : "holds for every element");
}

static long long* d_span; static uint32_t *d_sink, *d_src; static unsigned long long* d_tm;
template <int KIND, int CH> double cycles(int warps, int it) {
  std::vector<double> v; long long h;
  for (int r = 0; r < 7; ++r) {
    k_rate<KIND, CH><<<1, warps * 32>>>(it, d_src, d_span, d_sink, nullptr);
    CK(cudaGetLastError()); CK(cudaMemcpy(&h, d_span, 8, cudaMemcpyDeviceToHost)); v.push_back((double)h);
  }
  return stat_of(v).med;
}
template <int KIND> void rate(int nsm) {
  // SM cost: slope over iterations; 16 MMAs per warp per iteration
  std::vector<uint32_t> src(16384);
  std::vector<double> val(16384 / 8 * kind_k(KIND)); fill(src, val, KIND, false, kind_k(KIND), 16384 / 8);
  CK(cudaMemcpy(d_src, src.data(), 65536, cudaMemcpyHostToDevice));
  auto slope = [&](int w) { return (cycles<KIND, 4>(w, 192) - cycles<KIND, 4>(w, 64)) / (128.0 * 16 * w); };
  const double lat = (cycles<KIND, 1>(1, 192) - cycles<KIND, 1>(1, 64)) / (128.0 * 4);
  const double w1 = slope(1), w4 = slope(4), w8 = slope(8), w16 = slope(16), w32 = slope(32);
  const double best = std::min({w4, w8, w16, w32}), macs = 16.0 * 8 * kind_k(KIND);
  // whole GPU: one CTA of 16 warps per SM, ~20 ms
  const int it = (int)(20e-3 * 2.5e9 / (w16 * 16 * 16));
  std::vector<double> tf, mhz;
  for (int r = 0; r < 4; ++r) {
    unsigned long long tm[2] = {~0ull, 0}; std::vector<long long> sp(nsm);
    CK(cudaMemcpy(d_tm, tm, 16, cudaMemcpyHostToDevice));
    k_rate<KIND, 4><<<nsm, 512>>>(it, d_src, d_span, d_sink, d_tm);
    CK(cudaGetLastError()); CK(cudaMemcpy(tm, d_tm, 16, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sp.data(), d_span, nsm * 8, cudaMemcpyDeviceToHost));
    const double ns = double(tm[1] - tm[0]);
    if (r) { tf.push_back(2 * macs * it * 16 * 16 * nsm / ns / 1e3); mhz.push_back(*std::max_element(sp.begin(), sp.end()) / ns * 1e3); }
  }
  printf("rate  %-22s K=%2d  latency %5.1f | cycles per MMA per SM, warps 1/4/8/16/32: %6.2f %6.2f %6.2f %6.2f %6.2f | %5.0f MAC/clk/SM | GPU %6.1f T%s at %4.0f MHz\n",
         kKindName[KIND], kind_k(KIND), lat, w1, w4, w8, w16, w32, macs / best, stat_of(tf).med, KIND == I8 || KIND == U4 ? "OPS  " : "FLOPS", stat_of(mhz).med);
  fflush(stdout);
}
template <int I, int SC> void pairs() {   // I counts the 25 pairs
  auto run = [&](int it) {
    std::vector<double> v; long long h;
    for (int r = 0; r < 5; ++r) { k_pair<I / 5, I % 5, SC><<<1, 512>>>(it, d_src, d_span, d_sink); CK(cudaGetLastError()); CK(cudaMemcpy(&h, d_span, 8, cudaMemcpyDeviceToHost)); v.push_back((double)h); }
    return stat_of(v).med;
  };
  if (I % 5 == 0) printf("pairs %-9s A = %s, B = e4m3 e5m2 e3m2 e2m3 e2m1:", SC ? "mxf8f6f4" : "f8f6f4", kT[I / 5]);
  printf(" %5.2f", (run(192) - run(64)) / (128.0 * 16 * 16));
  if (I % 5 == 4) printf("  cycles per MMA per SM\n");
  if constexpr (I < 24) pairs<I + 1, SC>();
}
template <int K0> void all_check() { check<K0>(); if constexpr (K0 + 1 < KINDS) all_check<K0 + 1>(); }
template <int K0> void all_rate(int nsm) { rate<K0>(nsm); if constexpr (K0 + 1 < KINDS) all_rate<K0 + 1>(nsm); }
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  const int nsm = print_env("mma_kinds");
  CK(cudaMalloc(&d_span, 8 * 1024)); CK(cudaMalloc(&d_sink, 64)); CK(cudaMalloc(&d_src, 65536)); CK(cudaMalloc(&d_tm, 16));
  all_check<0>();
  map<MXF8, 0, 0, 0, 0>("mxf8f6f4 1X ue8m0"); map<MXF8, 1, 1, 2, 1>("mxf8f6f4 1X ue8m0"); map<MXF8, 2, 0, 1, 2>("mxf8f6f4 1X ue8m0"); map<MXF8, 3, 1, 3, 3>("mxf8f6f4 1X ue8m0");
  map<MXF4, 0, 0, 0, 0>("mxf4 2X ue8m0"); map<MXF4, 2, 1, 2, 1>("mxf4 2X ue8m0"); map<MXF4, 0, 1, 2, 2>("mxf4 2X ue8m0"); map<MXF4, 2, 0, 0, 3>("mxf4 2X ue8m0");
  map<NVF4, 0, 0, 0, 0>("mxf4nvf4 4X ue4m3"); map<NVF4, 0, 1, 0, 1>("mxf4nvf4 4X ue4m3"); map<NVF4, 0, 0, 0, 2>("mxf4nvf4 4X ue4m3"); map<NVF4, 0, 1, 0, 3>("mxf4nvf4 4X ue4m3");
  all_rate<0>(nsm);
  pairs<0, 0>(); pairs<0, 1>();
  return 0;
}
