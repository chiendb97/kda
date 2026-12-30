// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cluster_memory.cu: device memory the driver takes when a program first launches a kernel in which one bulk copy names
// .shared::cluster as its destination, although the grid has no clusters, against the same copy to .shared::cta.
// `first` picks which of the two is launched first, so that a cost of "any first launch" would show.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o cluster_memory cluster_memory.cu
// Usage: ./cluster_memory [first: 0 = .shared::cta (default), 1 = .shared::cluster]
#include "micro.cuh"

template <int CLUSTER>
__global__ void k_copy(const uint8_t* src, uint32_t* out) {
  __shared__ __align__(16) uint8_t buf[1024];
  __shared__ uint64_t bar;
  if (threadIdx.x == 0) { mbar_init(&bar, 1); fence_barrier_init(); }
  __syncthreads();
  if (threadIdx.x == 0) {
    mbar_arrive_expect_tx(&bar, 1024);
    if constexpr (CLUSTER)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];"
                   ::"r"(smem_u32(buf)), "l"(src), "r"(smem_u32(&bar)) : "memory");
    else
      bulk_g2s(buf, src, 1024, &bar);
  }
  mbar_wait(&bar, 0);
  out[threadIdx.x] = buf[threadIdx.x];
}

static double used_mib() { size_t f, t; CK(cudaMemGetInfo(&f, &t)); return (t - f) / 1048576.0; }

int main(int argc, char** argv) {
  const int first = argc > 1 ? atoi(argv[1]) : 0;
  uint8_t* src; uint32_t* out; uint32_t host[32];
  CK(cudaMalloc(&src, 1024)); CK(cudaMemset(src, 5, 1024)); CK(cudaMalloc(&out, 128));
  clocklock_trigger<<<1, 1>>>(); CK(cudaDeviceSynchronize());
  print_env("cluster_memory");
  double before = used_mib();
  for (int i = 0; i < 2; ++i) {
    const int cluster = i ^ first;
    if (cluster) k_copy<1><<<1, 32>>>(src, out); else k_copy<0><<<1, 32>>>(src, out);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(host, out, 128, cudaMemcpyDeviceToHost));
    int bad = 0; for (uint32_t h : host) bad += h != 5;
    const double after = used_mib();
    printf("launch %d, copy to %-16s: %7.0f MiB more device memory in use, %d wrong bytes\n", i + 1, cluster ? ".shared::cluster" : ".shared::cta", after - before, bad);
    before = after;
  }
  return 0;
}
