// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// gemm_power.cu: the example GEMMs in a burst and held at the power cap: rate, SM clock while they run, share of the MMA
// rate at that clock, and bytes per clock per SM taken from L2. The clock comes from a one-warp kernel in a second stream
// that samples clock64 against the global timer every millisecond. It occupies one SM (a GEMM CTA leaves too few registers
// for even one more warp), so the GEMMs run on the others, with a tile count that is a multiple of their number.
// Usage: ./gemm_power [seconds per kernel, default 2.5]     or  ./gemm_power sms   (bursts on 1 to all but one SM)
#define main gemm_main
#include "../examples/gemm.cu"
#undef main
#include <chrono>

constexpr int SAMPLES = 6000;
__global__ void __launch_bounds__(32, 1) monitor(volatile long long* out, volatile int* stop) {   // out[2 i], out[2 i + 1]: clock, ns
  if (threadIdx.x) return;
  uint64_t t = gtimer();
  for (int i = 0; i < SAMPLES && !*stop; ++i, t += 1000000) {
    while (gtimer() < t) {}
    out[2 * i + 1] = gtimer(); out[2 * i] = clock64(); out[2 * SAMPLES] = i + 1;
  }
}
static double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Monitor {
  cudaStream_t st; long long *h, *d; int *stop, *dstop;
  Monitor() {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); CK(cudaHostAlloc((void**)&h, (2 * SAMPLES + 1) * 8, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&d, h, 0));
    CK(cudaHostAlloc((void**)&stop, 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&dstop, stop, 0));
  }
  void start() { *stop = 0; h[2 * SAMPLES] = 0; monitor<<<1, 32, 0, st>>>(d, dstop); CK(cudaGetLastError()); while (((volatile long long*)h)[2 * SAMPLES] < 3) {} }
  int now() const { return (int)((volatile long long*)h)[2 * SAMPLES] - 1; }
  double mhz(int a, int b) const { return (double)(h[2 * b] - h[2 * a]) * 1e3 / (double)(h[2 * b + 1] - h[2 * a + 1]); }
  void end() { *stop = 1; CK(cudaStreamSynchronize(st)); }
};
template <int KIND, int DATA, int TM> void run(Monitor& mon, int M, int N, int K, int cycles, double hold) {
  Prob p = make(DATA, M, N, K);
  const double mmas = (double)M * N * p.rb / 32 / 128, bytes = (double)(p.rb + p.rb / KB * spr(KIND)) * (TM + TN) * ((double)M / TM * (N / TN));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  launch<KIND, TM, uint16_t>(p); CK(cudaDeviceSynchronize());   // loading a kernel synchronizes the context: before the monitor runs
  mon.start();
  for (int held = 0; held < 2; ++held) {
    std::vector<double> ms, clk;
    for (double t0 = seconds(); held ? seconds() - t0 < hold : ms.size() < 3;) {
      const int n = held ? 64 : 16;                         // 16 launches: ~8 ms, too short for the power controller to act
      launch<KIND, TM, uint16_t>(p); CK(cudaEventRecord(e0));
      const int a = mon.now();
      for (int i = 0; i < n; ++i) launch<KIND, TM, uint16_t>(p);
      CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
      const int b = mon.now(); float t; CK(cudaEventElapsedTime(&t, e0, e1));
      if (!held || seconds() - t0 > 0.6 * hold) { ms.push_back(t / n); clk.push_back(mon.mhz(a + 1, b)); }
      if (!held) { const double w = seconds(); while (seconds() - w < 0.3) {} }
    }
    const double t = stat_of(ms).med, f = stat_of(clk).med;
    printf("%-30s tile %d x 128, %s: %.3f ms = %5.0f TFLOPS at %4.0f MHz, %4.1f %% of the MMA rate, %.2f TB/s from L2 = %4.1f B/clk per SM\n", nm(KIND), TM,
           held ? "held " : "burst", t, 2.0 * M * N * K / t / 1e9, f, 100 * mmas * cycles / nsm / (t * f * 1e3), bytes / t / 1e9, bytes / (t * f * 1e3) / nsm);
    fflush(stdout);
  }
  mon.end(); drop(p);
}
// Tiles of 256 rows x columns of 128: whole waves on n SMs, about the shape of the example
static void shape(int n, int& M, int& N) {
  for (int w = 3; w < 40; ++w) for (int m = 12; m <= 20; ++m)
    if (w * n % m == 0 && w * n / m >= 32 && w * n / m <= 48) { M = m * 256; N = w * n / m * 128; return; }
  M = 256; N = n * 128;
}
// Share of the MMA rate on n SMs at the clock of the run
template <int KIND, int DATA, int TM> void sweep(Monitor& mon, int K, int cycles) {
  const int all = nsm;
  printf("%-30s tile %d x 128, %% of the MMA rate @ MHz on n SMs:", nm(KIND), TM);
  for (int n : {1, 34, 85, 136, all}) {
    nsm = n; int M, N; shape(n, M, N);
    Prob p = make(DATA, M, N, K); const double mmas = (double)M * N * p.rb / 32 / 128;
    launch<KIND, TM, uint16_t>(p); CK(cudaDeviceSynchronize()); mon.start();
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); std::vector<double> v, clk;
    for (int r = 0; r < 3; ++r) {
      const double w = seconds(); while (seconds() - w < 0.1) {}
      const int a = mon.now(), reps = std::max(4, (int)(8e6 / (mmas * cycles / n / 2.4e3)) / 1000 + 1); launch<KIND, TM, uint16_t>(p); CK(cudaEventRecord(e0));
      for (int i = 0; i < reps; ++i) launch<KIND, TM, uint16_t>(p);
      CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); const int b = mon.now(); float t; CK(cudaEventElapsedTime(&t, e0, e1));
      const double f = mon.mhz(a + 1, b); clk.push_back(f); v.push_back(100 * mmas * cycles / n / (t / reps * f * 1e3));
    }
    printf("  %d: %.0f @ %.0f", n, stat_of(v).med, stat_of(clk).med); fflush(stdout); mon.end(); drop(p);
  }
  printf("\n"); nsm = all;
}
int main(int argc, char** argv) {
  const bool sms = argc > 1 && !strcmp(argv[1], "sms");
  const double hold = argc > 1 && !sms ? atof(argv[1]) : 2.5;
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  nsm = print_env("gemm_power") - 1;
  int M, N; shape(nsm, M, N);
  printf("# %d x %d on %d SMs; K = 4096 (BF16), 8192 (FP8), 16384 (NVFP4)\n", M, N, nsm);
  cudaDriverEntryPointQueryResult q; CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode_tiled, 12000, cudaEnableDefault, &q));
  Monitor mon;
  if (sms) {
    sweep<BF16, BF16, 128>(mon, 4096, 8); sweep<FP8_UNIT, E4M3, 128>(mon, 8192, 4); sweep<FP8_UNIT, E4M3, 256>(mon, 8192, 4);
    sweep<MXF8, MXF8, 128>(mon, 8192, 4); sweep<MXF8, MXF8, 256>(mon, 8192, 4); sweep<NVF4, NVF4, 128>(mon, 16384, 4); sweep<NVF4, NVF4, 256>(mon, 16384, 4);
    return 0;
  }
  run<BF16, BF16, 128>(mon, M, N, 4096, 8, hold);
  run<FP8_UNIT, E4M3, 128>(mon, M, N, 8192, 4, hold); run<FP8_UNIT, E4M3, 256>(mon, M, N, 8192, 4, hold);
  run<MXF8, MXF8, 128>(mon, M, N, 8192, 4, hold); run<MXF8, MXF8, 256>(mon, M, N, 8192, 4, hold);
  run<NVF4, NVF4, 128>(mon, M, N, 16384, 4, hold); run<NVF4, NVF4, 256>(mon, M, N, 16384, 4, hold);
  return 0;
}
