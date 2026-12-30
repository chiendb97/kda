// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pdl_carveout.cu: three launch-level facts on sm_120.
//   pdl:      gap between the end of kernel A and the first useful cycle of kernel B on one stream, B launched normally or
//             with programmatic dependent launch (B's CTAs start while A drains; B waits in griddepcontrol.wait);
//             B reads a flag A writes last, so a broken dependency shows as a wrong value
//   carve:    back-to-back kernels A, B on one stream using different amounts of shared memory: gap A end -> B start when
//             the shared-memory configuration of the SMs has to change, and when a preferred carveout keeps it constant
//   l1:       what is left as L1: largest warm buffer one thread chases pointers through without leaving L1, by the shared
//             memory the kernel asks for and by cudaFuncAttributePreferredSharedMemoryCarveout (percent)
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o pdl_carveout pdl_carveout.cu
#include "micro.cuh"
__global__ void k_first(unsigned long long* tm, int* flag, long long spin, int v, int trigger) {
  if (trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const long long c0 = clock64(); while (clock64() - c0 < spin) {}
  if (threadIdx.x == 0) { flag[blockIdx.x] = v; asm volatile("fence.acq_rel.gpu;" ::: "memory"); atomicMax(&tm[0], (unsigned long long)gtimer()); }
}
template <bool PDL> __global__ void k_second(unsigned long long* tm, const int* flag, int v, int nflag, int* bad) {
  if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
  const unsigned long long t = gtimer();
  int e = 0;
  for (int i = threadIdx.x; i < nflag; i += blockDim.x) e += ((volatile const int*)flag)[i] != v;
  if (e) atomicAdd(bad, e);
  if (threadIdx.x == 0) atomicMin(&tm[1], t);
}
__global__ void k_smem(unsigned long long* tm, int slot, long long spin) {
  extern __shared__ volatile char s[];
  s[threadIdx.x] = 1;
  const unsigned long long a = gtimer();
  const long long c0 = clock64(); while (clock64() - c0 < spin) {}
  __syncthreads();
  if (threadIdx.x == 0) { atomicMin(&tm[2 * slot], a); atomicMax(&tm[2 * slot + 1], (unsigned long long)gtimer()); }
}
__global__ void k_chase(uint64_t* p, int warm, int n, long long* out) {
  extern __shared__ char sc_[]; sc_[0] = 0;
  if (threadIdx.x) return;
  uint64_t* q = p;
  for (int i = 0; i < warm; ++i) q = (uint64_t*)*(volatile uint64_t*)q;
  const long long t0 = clock64();
  for (int i = 0; i < n; ++i) asm volatile("ld.global.b64 %0,[%1];" : "=l"(q) : "l"(q) : "memory");
  out[0] = clock64() - t0; out[1] = (long long)q;
}
int main() {
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  const int nsm = print_env("pdl_carveout");
  unsigned long long* tm; int *flag, *bad; CK(cudaMalloc(&tm, 256)); CK(cudaMalloc(&flag, 4 * nsm)); CK(cudaMalloc(&bad, 4)); CK(cudaMemset(bad, 0, 4));
  cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto second = [&](int pdl, int v) {
    cudaLaunchConfig_t c = {}; c.gridDim = dim3(nsm); c.blockDim = dim3(256); c.stream = s;
    cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a[0].val.programmaticStreamSerializationAllowed = pdl; c.attrs = a; c.numAttrs = 1;
    CK(cudaLaunchKernelEx(&c, pdl ? k_second<true> : k_second<false>, tm, (const int*)flag, v, nsm, bad));
  };
  for (long long spin : {30000LL, 300000LL}) for (int mode : {0, 1, 2}) {
    std::vector<double> g;
    for (int r = 0; r < 41; ++r) {
      unsigned long long h[2] = {0, ~0ull}; CK(cudaMemcpy(tm, h, 16, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
      clocklock_trigger<<<1, 1, 0, s>>>();
      k_first<<<nsm, 256, 0, s>>>(tm, flag, spin, 100 * mode + r + 1, mode == 2);
      second(mode > 0, 100 * mode + r + 1); CK(cudaGetLastError()); CK(cudaStreamSynchronize(s));
      CK(cudaMemcpy(h, tm, 16, cudaMemcpyDeviceToHost)); if (r) g.push_back(((double)h[1] - (double)h[0]) / 1e3);
    }
    int b; CK(cudaMemcpy(&b, bad, 4, cudaMemcpyDeviceToHost));
    printf("pdl: A runs %6.1f us, %-52s: B starts %6.2f us [%.2f, %.2f] after A's last write; stale reads %d\n", spin / 2.9e3,
           mode == 0 ? "B launched normally" : mode == 1 ? "B with PDL, A without launch_dependents" : "B with PDL, A calls launch_dependents at its start", stat_of(g).med, stat_of(g).lo, stat_of(g).hi, b);
  }
  // shared-memory reconfiguration
  for (int pref : {-1, 100}) {
    const int small = 1024, big = 98 * 1024;
    CK(cudaFuncSetAttribute(k_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
    CK(cudaFuncSetAttribute(k_smem, cudaFuncAttributePreferredSharedMemoryCarveout, pref));
    for (int kind : {0, 1, 2}) {
      const int sa = kind == 2 ? big : small, sb = kind == 0 ? small : big;
      std::vector<double> g;
      for (int r = 0; r < 41; ++r) {
        unsigned long long h[8]; for (int i = 0; i < 4; ++i) { h[2 * i] = ~0ull; h[2 * i + 1] = 0; } CK(cudaMemcpy(tm, h, 64, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
        for (int k = 0; k < 4; ++k) { const int sm = k & 1 ? sb : sa; k_smem<<<nsm, 256, sm, s>>>(tm, k, 60000); }
        CK(cudaStreamSynchronize(s)); CK(cudaGetLastError()); CK(cudaMemcpy(h, tm, 64, cudaMemcpyDeviceToHost));
        if (r) g.push_back(((double)h[4] - h[3] + (double)h[6] - h[5]) / 2e3);
      }
      printf("carve: kernels alternate %2d KB and %2d KB of shared memory, preferred carveout %4s: gap end -> start %.2f us [%.2f, %.2f]\n", sa >> 10, sb >> 10, pref < 0 ? "none" : "100%", stat_of(g).med, stat_of(g).lo, stat_of(g).hi);
    }
  }
  // L1 capacity by carveout
  uint64_t* d; const size_t cap = 1 << 20; CK(cudaMalloc(&d, cap)); long long* o; CK(cudaMalloc(&o, 16));
  // Largest warm set (steps of 4 KB) that a pointer chase finds entirely in L1: 43 to 112 cycles per load, beyond that L2
  auto chase = [&](int set, int smem, int carve) {
    const int lines = set * 8; std::vector<uint64_t> h(lines * 16);
    for (int i = 0; i < lines; ++i) h[(size_t)i * 16] = (uint64_t)(d + (size_t)((i + 1) % lines) * 16);
    CK(cudaMemcpy(d, h.data(), h.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaFuncSetAttribute(k_chase, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); CK(cudaFuncSetAttribute(k_chase, cudaFuncAttributePreferredSharedMemoryCarveout, carve));
    k_chase<<<1, 1, (size_t)smem>>>(d, lines * 3, 4096, o); CK(cudaGetLastError());
    long long r[2]; CK(cudaMemcpy(r, o, 16, cudaMemcpyDeviceToHost)); return r[0] / 4096.0;
  };
  for (int smem : {1024, 7168, 8192, 15360, 16384, 31744, 32768, 64512, 65536, 101376}) {
    printf("l1: %6d B of dynamic shared memory; largest set held by L1, KB, by preferred carveout:", smem);
    for (int c : {-1, 0, 7, 8, 15, 16, 31, 32, 63, 64, 100}) {
      int best = 0; for (int set = 8; set <= 128; set += 4) if (chase(set, smem, c) < 120) best = set; else break;
      if (c < 0) printf("  default %d", best); else printf("  %d%% %d", c, best);
    }
    printf("\n"); fflush(stdout);
  }
  return 0;
}
