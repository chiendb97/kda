// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// stress.cu: the stress test of stress.cuh, applied to the kernels of ../examples. Build it three times:
//   nvcc -O3 -std=c++17 -I. -gencode arch=compute_120a,code=sm_120a -o stress stress.cu
//   ... -DUNFENCED -o stress_unfenced        the positive control: no proxy fence before the stage release
//   ... -DRACECHECK -o stress_racecheck      one small launch of every kernel, for compute-sanitizer --tool racecheck
//   ./stress [seconds per row, default 1]
#include <cuda.h>
#include <cuda/atomic>
#include <cmath>
#include <type_traits>
#include "stress.cuh"
#define main gemm_main
#include "../examples/gemm.cu"
#undef main
namespace w4 {
#define main w4_main
#include "../examples/w4a16_gemm.cu"
#undef main
}
#ifdef RACECHECK
constexpr int M = 256, N = 256, SHRINK = 8;   // two to four tiles, a few laps of the ring
#else
constexpr int M = 2048, N = 2560, SHRINK = 1;
#endif

template <int KIND, int DATA, int TM> void one(int K, double seconds) {
  Prob p = make(DATA, M, N, K / SHRINK);
  char name[96]; snprintf(name, sizeof name, "%-5s tile %d x 128, %d x %d x %d", nm(KIND), TM, M, N, p.K);
  stress(name, p.dD, (size_t)M * N / 2, seconds, [&](cudaStream_t s) { launch<KIND, TM, uint16_t>(p, s); });
  drop(p);
}
int main(int argc, char** argv) {
  const double sec = argc > 1 ? atof(argv[1]) : 1;
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  nsm = w4::nsm = print_env("stress");
  cudaDriverEntryPointQueryResult q; CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode_tiled, 12000, cudaEnableDefault, &q));
  one<MXF8, MXF8, 128>(4096, sec); one<MXF8, MXF8, 256>(4096, sec);
  one<NVF4, NVF4, 128>(8192, sec); one<NVF4, NVF4, 256>(8192, sec);
  one<BF16, BF16, 128>(2048, sec);
  w4::Prob p = w4::make(M, N, 2048 / SHRINK * (SHRINK > 1 ? 2 : 1));
  char name[96]; snprintf(name, sizeof name, "W4A16 tile 128 x 128, %d x %d x %d", M, N, p.K);
  stress(name, p.dD, p.out() / 2, sec, [&](cudaStream_t s) { w4::launch(p, s); });
  w4::drop(p);
  return 0;
}
