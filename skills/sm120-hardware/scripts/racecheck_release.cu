// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// racecheck_release.cu: what does compute-sanitizer's racecheck say about the release of a TMA-filled stage? One warp fills
// a ring of two stages by bulk copies, one warp reads each stage with ldmatrix and releases it in one of these forms:
//   0 every reader fences, __syncwarp, lane 0 arrives      1 the same without the fence
//   2 __syncwarp, lane 0 arrives, then the loads (wrong)   3 every reader fences and arrives
//   4 every reader arrives, no fence                       5 every reader: release.sync_restrict::shared::cta fence, arrives
//   6 every reader arrives, the producer fences after its wait
// Forms 1, 2 and 4 are races (stage_release.cu shows stale data for them); 0, 3, 5 and 6 are not.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o racecheck_release racecheck_release.cu
// Run:   compute-sanitizer --tool racecheck --racecheck-report all ./racecheck_release <form>      (record.sh runs all)
#include "micro.cuh"

constexpr int STAGE = 4096, LAPS = 64;

template <int FORM>
__global__ void __launch_bounds__(64, 1) k_ring(const uint8_t* src, uint32_t* out) {
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t *full = (uint64_t*)(sm + 2 * STAGE), *empty = full + 2;
  if (threadIdx.x == 0) {
    for (int s = 0; s < 2; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], FORM >= 3 ? 32 : 1); }
    fence_barrier_init();
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  if (threadIdx.x < 32) {
    for (int i = 0; i < LAPS; ++i) {
      const int s = i & 1;
      if (i >= 2) { mbar_wait(&empty[s], ((i >> 1) - 1) & 1); if (FORM == 6) fence_proxy_async_smem(); }
      if (lane == 0) { mbar_arrive_expect_tx(&full[s], STAGE); bulk_g2s(sm + s * STAGE, src + (size_t)i * STAGE, STAGE, &full[s]); }
    }
  } else {
    uint32_t h = 0;
    for (int i = 0; i < LAPS; ++i) {
      const int s = i & 1;
      mbar_wait(&full[s], (i >> 1) & 1);
      if (FORM == 2) { __syncwarp(); if (lane == 0) mbar_arrive(&empty[s]); }
      const uint32_t base = smem_u32(sm) + s * STAGE;
      uint32_t r[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) ldm_x4(base + j * 1024 + (lane & 7) * 128 + (lane >> 3) * 16, r[j]);
      if (FORM == 0 || FORM == 3) fence_proxy_async_smem();
      if (FORM == 5) asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;" ::: "memory");
      if (FORM >= 3) mbar_arrive(&empty[s]);
      if (FORM < 2) { __syncwarp(); if (lane == 0) mbar_arrive(&empty[s]); }
#pragma unroll
      for (int j = 0; j < 16; ++j) h = h * 31 + r[j >> 2][j & 3];
    }
    out[lane] = h;
  }
  __syncthreads();
}

int main(int argc, char** argv) {
  const int form = argc > 1 ? atoi(argv[1]) : 0;
  uint8_t* src; uint32_t* out;
  CK(cudaMalloc(&src, LAPS * STAGE)); CK(cudaMemset(src, 7, LAPS * STAGE)); CK(cudaMalloc(&out, 128));
#define RUN(f) if (form == f) k_ring<f><<<1, 64, 2 * STAGE + 64>>>(src, out);
  RUN(0) RUN(1) RUN(2) RUN(3) RUN(4) RUN(5) RUN(6)
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  static const char* name[] = {"readers fence, syncwarp, one arrive   (correct)", "syncwarp, one arrive, no fence        (race)", "released before the loads             (race)",
                               "every reader fences and arrives       (correct)", "every reader arrives, no fence        (race)", "release.sync_restrict, all arrive     (correct)",
                               "producer fences, every reader arrives (correct)"};
  printf("form %d %s\n", form, name[form]);
  return 0;
}
