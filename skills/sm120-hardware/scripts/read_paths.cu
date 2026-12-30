// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// read_paths.cu: global-memory read bandwidth on sm_120 by path, access width, bytes in flight and working-set size.
//   path    ldg4 / ldg16 / ldg32: ld.global .b32 / .v4.b32 / .v8.b32 (256 bits); ldgna: 32-byte load with L1 no-allocate
//           cpasync: cp.async 16 B into shared memory, 8 groups in flight; bulk: cp.async.bulk (TMA), ring of slots
//   dram    1 GiB, grid-stride, one pass, after reading another 512 MiB buffer (L2 holds none of it)
//   width   DRAM bandwidth by loads kept in flight per SM (threads x bytes per load)
//   copies  DRAM, cp.async and bulk copies by slot size and slots in flight
//   l2      each SM reads the whole working set in its own rotated order for several passes (all SMs hit L2 when it
//           fits); sets of 17 to 200 MB show the effective L2 capacity
//   sms     L2-resident sets of 512 KB per active SM on 1 to all SMs: what one SM can take, and where the L2 saturates
// Timing: %globaltimer span in the kernel, first CTA start to last CTA end; median of 5 after a warm-up.
// Check: the XOR of all words read equals the host's value for one pass over the buffer.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o read_paths read_paths.cu
#include "micro.cuh"

enum Path { LDG4 = 0, LDG16, LDG32, LDGNA, CPASYNC, BULK, PATHS };
static const char* const kPath[PATHS] = {"ldg4", "ldg16", "ldg32", "ldg32 L1-no-alloc", "cp.async 16 B", "bulk 4 KB"};

DEVI void ld32(const uint32_t* p, uint32_t (&r)[8]) {
  asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]),
               "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "l"(p) : "memory");
}
DEVI void ld32na(const uint32_t* p, uint32_t (&r)[8]) {
  asm volatile("ld.global.nc.L1::no_allocate.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]),
               "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "l"(p));
}

// Every CTA reads the words [lo, hi) of its share: thread i of a CTA owns the bytes at i * W, stride = threads * W.
// passes > 1 with rotate: each pass over the whole buffer starts at another CTA's share (all SMs cover all of it).
template <int P, int UNROLL>
__global__ void k_ldg(const uint32_t* buf, size_t bytes, int passes, int rotate, unsigned long long* tm, uint32_t* sum) {
  constexpr int W = P == LDG4 ? 4 : P == LDG16 ? 16 : 32;
  const uint64_t t0 = gtimer(); const long long c0 = clock64();
  const size_t chunk = (size_t)blockDim.x * W * UNROLL;                 // bytes one CTA reads per iteration
  const size_t iters = bytes / chunk / gridDim.x;                       // full iterations per CTA
  uint32_t acc = 0;
  size_t cta = blockIdx.x;
  const size_t step = rotate ? chunk : chunk * gridDim.x, share = iters * chunk;
#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const uint8_t* q = (const uint8_t*)buf + (rotate ? cta * share : (size_t)blockIdx.x * chunk) + threadIdx.x * W;
#pragma unroll 1
    for (size_t it = 0; it < iters; ++it, q += step) {
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        const uint32_t* p = (const uint32_t*)(q + (size_t)u * blockDim.x * W);
        if constexpr (P == LDG4) { uint32_t v; asm volatile("ld.global.b32 %0,[%1];" : "=r"(v) : "l"(p) : "memory"); acc ^= v; }
        else if constexpr (P == LDG16) {
          uint32_t r[4];
          asm volatile("ld.global.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(p) : "memory");
          acc ^= r[0] ^ r[1] ^ r[2] ^ r[3];
        } else {
          uint32_t r[8];
          if constexpr (P == LDG32) ld32(p, r); else ld32na(p, r);
          acc ^= r[0] ^ r[1] ^ r[2] ^ r[3] ^ r[4] ^ r[5] ^ r[6] ^ r[7];
        }
      }
    }
    cta += 37 % gridDim.x; if (cta >= gridDim.x) cta -= gridDim.x;
  }
  // tail: the words no full iteration covers, read once per pass
  for (size_t w = (size_t)gridDim.x * iters * chunk / 4 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; w < bytes / 4; w += (size_t)gridDim.x * blockDim.x)
    if (passes & 1) acc ^= buf[w];
  acc ^= __shfl_xor_sync(~0u, acc, 16); acc ^= __shfl_xor_sync(~0u, acc, 8); acc ^= __shfl_xor_sync(~0u, acc, 4);
  acc ^= __shfl_xor_sync(~0u, acc, 2); acc ^= __shfl_xor_sync(~0u, acc, 1);
  if ((threadIdx.x & 31) == 0) atomicXor(sum, acc);
  __syncthreads();
  if (threadIdx.x == 0) { const uint64_t t1 = gtimer(); atomicMin(&tm[0], (unsigned long long)t0); atomicMax(&tm[1], (unsigned long long)t1);
    if (blockIdx.x == 0) { tm[2] = clock64() - c0; tm[3] = t1 - t0; } }
}

// cp.async / bulk: a ring of SLOTS slots of SLOT bytes in shared memory: wait, XOR the slot (16-byte loads), fence, refill.
// Positions advance by increment: a 64-bit division per slot costs more than the slot itself.
template <int P>
__global__ void k_copy(const uint8_t* buf, size_t bytes, int slot, int slots, int passes, int rotate, unsigned long long* tm, uint32_t* sum) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint64_t t0 = gtimer(); const long long c0 = clock64();
  uint64_t* bars = (uint64_t*)(sm + (size_t)slot * slots);
  if (P == BULK && threadIdx.x == 0) { for (int s = 0; s < slots; ++s) mbar_init(&bars[s], 1); fence_barrier_init(); }
  __syncthreads();
  const uint32_t G = gridDim.x, per = (uint32_t)(bytes / slot / G), total = per * passes;
  const size_t step = (size_t)slot * (rotate ? 1 : G), share = (size_t)per * slot;
  uint32_t cta = blockIdx.x, left_in_pass = per, acc = 0, phase = 0, head = 0;
  const uint8_t* src = buf + (rotate ? cta * share : (size_t)cta * slot);
  const uint32_t base = smem_u32(sm);
  auto issue = [&](uint32_t s) {
    if (P == BULK) {
      if (threadIdx.x == 0) { mbar_arrive_expect_tx(&bars[s], slot); bulk_g2s(sm + s * slot, src, slot, &bars[s]); }
    } else {
      for (int o = threadIdx.x * 16; o < slot; o += blockDim.x * 16) cp_async16(sm + s * slot + o, src + o);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    src += step;
    if (--left_in_pass == 0) {              // next pass: the share of the CTA 37 further on
      left_in_pass = per;
      cta += 37 % G; if (cta >= G) cta -= G;
      src = buf + (rotate ? cta * share : (size_t)blockIdx.x * slot);
    }
    ++head;
  };
  while (head < total && head < (uint32_t)slots) issue(head);
  uint32_t s = 0;
  for (uint32_t j = 0; j < total; ++j) {
    if (P == BULK) mbar_wait(&bars[s], (phase >> s) & 1);
    else {
      const uint32_t later = min((uint32_t)slots, total - j) - 1;   // groups committed after slot s
      switch (later) { case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break; case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
        case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break; case 7: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 0;" ::: "memory"); }
      __syncthreads();
    }
    phase ^= 1u << s;
    for (uint32_t o = threadIdx.x * 16; o < (uint32_t)slot; o += blockDim.x * 16) {
      uint32_t r[4];
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(base + s * slot + o) : "memory");
      acc ^= r[0] ^ r[1] ^ r[2] ^ r[3];
    }
    fence_proxy_async_smem();
    __syncthreads();                      // all reads of slot s are done before it is refilled
    if (head < total) issue(s);
    if (++s == (uint32_t)slots) s = 0;
  }
  for (size_t t = (size_t)per * G * slot / 4 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < bytes / 4; t += (size_t)G * blockDim.x)
    if (passes & 1) acc ^= ((const uint32_t*)buf)[t];
  acc ^= __shfl_xor_sync(~0u, acc, 16); acc ^= __shfl_xor_sync(~0u, acc, 8); acc ^= __shfl_xor_sync(~0u, acc, 4);
  acc ^= __shfl_xor_sync(~0u, acc, 2); acc ^= __shfl_xor_sync(~0u, acc, 1);
  if ((threadIdx.x & 31) == 0) atomicXor(sum, acc);
  __syncthreads();
  if (threadIdx.x == 0) { const uint64_t t1 = gtimer(); atomicMin(&tm[0], (unsigned long long)t0); atomicMax(&tm[1], (unsigned long long)t1);
    if (blockIdx.x == 0) { tm[2] = clock64() - c0; tm[3] = t1 - t0; } }
}
__global__ void k_fill(uint32_t* p, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 7);
}
static int nsm; static double g_mhz;      // SM clock inside the last timed kernels, from CTA 0
static uint32_t *d_buf, *d_flush, *d_sum; static unsigned long long* d_tm; static size_t flush_bytes = 512ull << 20;
static uint32_t want_of(size_t bytes) { uint32_t x = 0; for (size_t i = 0; i < bytes / 4; ++i) x ^= (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 7); return x; }
template <class F> double run(F launch, size_t bytes, int passes, uint32_t want, bool flush) {
  std::vector<double> v, f;
  for (int r = 0; r < 6; ++r) {
    unsigned long long tm[4] = {~0ull, 0, 0, 0}; uint32_t z = 0;
    if (flush) { k_ldg<LDG16, 4><<<nsm * 4, 512>>>(d_flush, flush_bytes, 1, 0, d_tm, d_sum); CK(cudaDeviceSynchronize()); }
    CK(cudaMemcpy(d_tm, tm, 32, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_sum, &z, 4, cudaMemcpyHostToDevice));
    launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(tm, d_tm, 32, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&z, d_sum, 4, cudaMemcpyDeviceToHost));
    if ((passes & 1) && z != want) { printf("CHECK FAILED %08x %08x\n", z, want); exit(2); }
    if (r) { v.push_back((double)bytes * passes / (tm[1] - tm[0]) / 1e3); f.push_back(tm[2] * 1e3 / (double)tm[3]); }
  }
  g_mhz = stat_of(f).med;
  return stat_of(v).med;
}
template <int P, int U = 4> double ldg(size_t bytes, int cps, int thr, int passes, int rot, uint32_t want, bool flush) {
  return run([&] { k_ldg<P, U><<<nsm * cps, thr>>>(d_buf, bytes, passes, rot, d_tm, d_sum); }, bytes, passes, want, flush);
}
template <int P> double copyb(size_t bytes, int slot, int slots, int cps, int passes, int rot, uint32_t want, bool flush) {
  const int sm = slot * slots + 8 * slots;
  CK(cudaFuncSetAttribute(k_copy<P>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  return run([&] { k_copy<P><<<nsm * cps, 256, sm>>>((const uint8_t*)d_buf, bytes, slot, slots, passes, rot, d_tm, d_sum); }, bytes, passes, want, flush);
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  nsm = print_env("read_paths");
  const size_t GiB = 1ull << 30;
  CK(cudaMalloc(&d_buf, GiB)); CK(cudaMalloc(&d_flush, flush_bytes)); CK(cudaMalloc(&d_sum, 4)); CK(cudaMalloc(&d_tm, 32));
  k_fill<<<nsm * 8, 256>>>(d_buf, GiB / 4); k_fill<<<nsm * 8, 256>>>(d_flush, flush_bytes / 4); CK(cudaDeviceSynchronize());
  const uint32_t wg = want_of(GiB);
  printf("## dram: 1 GiB, one pass, grid stride. bytes in flight per SM = CTAs x threads x bytes x 4 loads per iteration\n");
  for (int cps : {1, 2, 4}) for (int thr : {256, 512}) {
    printf("dram  %d CTA x %3d threads per SM: %-18s %5.2f | %-18s %5.2f | %-18s %5.2f | %-18s %5.2f TB/s\n", cps, thr,
           kPath[LDG4], ldg<LDG4>(GiB, cps, thr, 1, 0, wg, true), kPath[LDG16], ldg<LDG16>(GiB, cps, thr, 1, 0, wg, true),
           kPath[LDG32], ldg<LDG32>(GiB, cps, thr, 1, 0, wg, true), kPath[LDGNA], ldg<LDGNA>(GiB, cps, thr, 1, 0, wg, true));
    fflush(stdout);
  }
  printf("## width: DRAM, 32-byte loads, one load per thread per iteration (k_ldg<LDG32, 1>)\n");
  for (int thr : {32, 64, 128, 256, 512, 1024}) printf("width %4d threads per SM, %6d B in flight: %5.2f TB/s\n", thr, thr * 32, ldg<LDG32, 1>(GiB, 1, thr, 1, 0, wg, true));
  printf("## copies: DRAM, 1 GiB, one CTA per SM, bytes in flight = slot x slots\n");
  for (auto& c : std::vector<std::pair<int, int>>{{4096, 2}, {4096, 4}, {4096, 8}, {8192, 4}, {8192, 8}, {16384, 4}})
    printf("copies slot %5d x %d: cp.async 16 B %5.2f | bulk %5.2f TB/s\n", c.first, c.second, copyb<CPASYNC>(GiB, c.first, c.second, 1, 1, 0, wg, true), copyb<BULK>(GiB, c.first, c.second, 1, 1, 0, wg, true));
  fflush(stdout);
  // l2: every pass reads the whole working set once over all SMs, each SM another share per pass (37 CTAs further on), about
  // 4 GiB in total and no flush: a set that fits stays in L2. Sets are multiples of SMs x 32 KB, so no share is cut short.
  const size_t unit = (size_t)nsm * 32768;
  auto exact = [&](size_t bytes, int cps, int thr, int loads_bytes) { return bytes % ((size_t)nsm * cps * thr * loads_bytes) == 0; };
  printf("## l2: working set read in rotated shares; TB/s of bytes read (sets are multiples of %zu B)\n", unit);
  for (int k : {3, 6, 9, 12, 14, 16, 17, 18, 19, 20, 24, 36}) {
    const size_t b = k * unit; const uint32_t w = want_of(b); const int ps = (int)((4ull << 30) / b) | 1;
    if (!exact(b, 1, 1024, 32)) { printf("set not divisible\n"); return 2; }
    printf("l2 %6.1f MB: ldg16 %5.2f | ldg32 %5.2f | cp.async 8 x 4 KB %5.2f | bulk 8 x 4 KB %5.2f | bulk 4 x 16 KB %5.2f TB/s\n", b / 1e6,
           ldg<LDG16, 2>(b, 1, 1024, ps, 1, w, false), ldg<LDG32, 1>(b, 1, 1024, ps, 1, w, false),
           copyb<CPASYNC>(b, 4096, 8, 1, ps, 1, w, false), copyb<BULK>(b, 4096, 8, 1, ps, 1, w, false), copyb<BULK>(b, 16384, 4, 1, ps, 1, w, false));
    fflush(stdout);
  }
  printf("## sms: L2-resident set of 512 KB per active SM, 129 passes: bytes per clock per SM at the clock inside the kernel\n");
  const int all = nsm;
  for (int g : {1, 5, 10, 20, 40, 85, 128, all}) {
    nsm = g;
    const size_t b = (size_t)g * 524288; const uint32_t w = want_of(b);
    const double l16 = ldg<LDG16, 2>(b, 1, 1024, 129, 1, w, false), f16 = g_mhz, l32 = ldg<LDG32, 1>(b, 1, 1024, 129, 1, w, false), f32 = g_mhz,
                 bk = copyb<BULK>(b, 16384, 4, 1, 129, 1, w, false), fbk = g_mhz;
    printf("sms %3d: ldg16 %6.2f TB/s %5.1f B/clk/SM at %4.0f MHz | ldg32 %6.2f TB/s %5.1f at %4.0f | bulk 4 x 16 KB %6.2f TB/s %5.1f at %4.0f\n", g, l16, l16 * 1e6 / f16 / g, f16,
           l32, l32 * 1e6 / f32 / g, f32, bk, bk * 1e6 / fbk / g, fbk);
    fflush(stdout);
  }
  nsm = all;
  printf("done\n");
  return 0;
}
