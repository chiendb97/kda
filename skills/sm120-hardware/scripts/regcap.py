#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# regcap.py: registers per thread ptxas grants a kernel that wants many, by __launch_bounds__(threads, blocks per SM),
# for several targets. Compares with 65,536 / (threads x blocks) and with a register file split over the four partitions
# of an SM: 512 / ceil(warps / 4), rounded down to a multiple of 8, at most 255. CPU only: python3 regcap.py
import re, subprocess, tempfile, os, math, concurrent.futures as cf
SRC = """
template <int T, int B> __attribute__((global)) void __launch_bounds__(T, B) k(unsigned* out, int n, unsigned p) {
  unsigned x[300];
#pragma unroll
  for (int j = 0; j < 300; ++j) x[j] = threadIdx.x * 2654435761u + j * p;
#pragma unroll 1
  for (int i = 0; i < n; ++i) { const unsigned f = x[0];
#pragma unroll
    for (int j = 0; j < 299; ++j) x[j] = x[j] * p + x[j + 1];
    x[299] = x[299] * p + f; }
  unsigned h = 0;
#pragma unroll
  for (int j = 0; j < 300; ++j) h = h * 31 + x[j];
  out[threadIdx.x] = h;
}
template __attribute__((global)) void k<%d, %d>(unsigned*, int, unsigned);
"""
def used(job):
    arch, t, b, tmp = job
    f = os.path.join(tmp, f"k_{arch}_{t}_{b}.cu"); open(f, "w").write(SRC % (t, b))
    r = subprocess.run(["nvcc", "-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}", "-Xptxas", "-v", "-c", f, "-o", f + ".o"], capture_output=True, text=True)
    m = re.search(r"Used (\d+) registers", r.stdout + r.stderr)
    return arch, t, b, int(m.group(1)) if m else r.stderr[-200:]
shapes = [(32, 1), (128, 1), (256, 1), (288, 1), (320, 1), (384, 1), (416, 1), (512, 1), (544, 1), (640, 1), (768, 1), (1024, 1), (128, 2), (128, 4), (256, 2), (256, 4), (512, 2), (128, 8)]
archs = ["90a", "100a", "120a"]
with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(12) as ex:
    res = {(a, t, b): u for a, t, b, u in ex.map(used, [(a, t, b, tmp) for a in archs for t, b in shapes])}
print("threads blocks | registers granted on " + ", ".join("sm_" + a for a in archs) + " | 65,536 / threads / blocks | 512 / ceil(warps / 4), multiple of 8")
for t, b in shapes:
    w = t // 32 * b
    print(f"{t:7d} {b:6d} | " + " ".join(f"{res[a, t, b]!s:>5}" for a in archs) + f" | {min(255, 65536 // (t * b)):5d} | {min(255, 512 // math.ceil(w / 4) // 8 * 8):5d}")
