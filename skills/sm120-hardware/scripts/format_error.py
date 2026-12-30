#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# format_error.py: relative L2 error of C = A B^T when the operands are rounded to each format, nothing else.
# A: 1024 x 4096 activations, B: 1024 x 4096 weights, products in FP32. It ranks formats for a data distribution; it is no
# model-accuracy test. Two activation sets: standard normal, and the same with 8 of 4096 channels 30 times larger.
#   python3 format_error.py            needs torch; uses the GPU if there is one
import torch

dev = "cuda" if torch.cuda.is_available() else "cpu"

def minifloat(x, mant, emin, vmax):
    """Nearest value of a float with `mant` mantissa bits and smallest normal 2^emin; ties to even, saturating."""
    e = torch.floor(torch.log2(x.abs().clamp_min(1e-30))).clamp_min(emin)
    step = torch.exp2(e - mant)
    return (torch.round(x / step) * step).clamp(-vmax, vmax)

E4M3 = lambda x: minifloat(x, 3, -6, 448.0)
E2M1 = lambda x: minifloat(x, 1, 0, 6.0)
E2M3 = lambda x: minifloat(x, 3, 0, 7.5)
E3M2 = lambda x: minifloat(x, 2, -2, 28.0)
INT = lambda bits: lambda x: torch.round(x).clamp(-(2 ** (bits - 1)) + 1, 2 ** (bits - 1) - 1)

def blocks(x, g):
    return x.reshape(x.shape[0], -1, g)

def scaled(x, g, codec, vmax, kind):
    """One scale per g values along K (g = 0: per tensor), chosen so that the largest value maps to vmax or below."""
    b = blocks(x, g) if g else x.reshape(1, 1, -1)
    amax = b.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    if kind == "fp32":
        s = amax / vmax
    elif kind == "ue8m0":  # next power of two at or above, as cvt.rp
        s = torch.exp2(torch.ceil(torch.log2(amax / vmax)))
    else:  # NVFP4: E4M3 block scale times one FP32 scale per tensor
        glob = x.abs().max() / (vmax * 448.0)
        s = E4M3(amax / vmax / glob).clamp_min(2.0 ** -9) * glob
    return (codec(b / s) * s).reshape(x.shape)

F = {
    "BF16": lambda x: x.to(torch.bfloat16).float(),
    "FP8 E4M3, one scale per tensor": lambda x: scaled(x, 0, E4M3, 448.0, "fp32"),
    "FP8 E4M3, FP32 scale per 128": lambda x: scaled(x, 128, E4M3, 448.0, "fp32"),
    "MXFP8 E4M3, UE8M0 per 32": lambda x: scaled(x, 32, E4M3, 448.0, "ue8m0"),
    "INT8, one scale per tensor": lambda x: scaled(x, 0, INT(8), 127.0, "fp32"),
    "MXFP6 E2M3, UE8M0 per 32": lambda x: scaled(x, 32, E2M3, 7.5, "ue8m0"),
    "MXFP6 E3M2, UE8M0 per 32": lambda x: scaled(x, 32, E3M2, 28.0, "ue8m0"),
    "NVFP4 E2M1, E4M3 per 16": lambda x: scaled(x, 16, E2M1, 6.0, "nvfp4"),
    "MXFP4 E2M1, UE8M0 per 32": lambda x: scaled(x, 32, E2M1, 6.0, "ue8m0"),
    "INT4, FP32 scale per 32": lambda x: scaled(x, 32, INT(4), 7.0, "fp32"),
}
torch.manual_seed(0)
A, B = (torch.randn(1024, 4096, device=dev) for _ in range(2))
A2 = A.clone(); A2[:, torch.randperm(4096, device=dev)[:8]] *= 30.0
rel = lambda a, b, ref: ((a @ b.T - ref).norm() / ref.norm()).item()
print(f"{'format':34s} {'normal: A and B':>16s} {'B only':>8s} {'outliers: A and B':>18s} {'B only':>8s}")
for name, q in F.items():
    qb, r1, r2 = q(B), A @ B.T, A2 @ B.T
    print(f"{name:34s} {rel(q(A), qb, r1):16.4f} {rel(A, qb, r1):8.4f} {rel(q(A2), qb, r2):18.4f} {rel(A2, qb, r2):8.4f}")
