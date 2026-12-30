#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# isa_probe.py: which PTX forms ptxas accepts for each target. CPU only. A form that assembles need not be fast: FP64 and
# INT4 mma.sync, packed fma.f32x2, or a copy to .shared::cluster on sm_120 and sm_121, assemble and are emulated or slow.
#   python3 isa_probe.py [--targets sm_90a,sm_120a,...] [--ptx 9.5]      needs ptxas on PATH
# Forms marked (PTX 9.x) need that .version and a ptxas that knows it (9.3: CUDA 13.3, 9.4: 13.4, 9.5: 13.5): with an
# older ptxas they show "-" everywhere. recorded/isa_probe_ptxas1351.out is the table of ptxas 13.5.79 with --ptx 9.5.
import argparse, concurrent.futures as cf, os, re, subprocess, sys, tempfile
F4 = "{f0,f1,f2,f3}"
P = {  # name: PTX body
 # warp-level MMA
 "mma f16 k16":            f"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4};",
 "mma bf16 k16":           f"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4};",
 "mma tf32 k8":            f"mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4};",
 "mma e4m3 k32 f32acc":    f"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4};",
 "mma e4m3 k32 f16acc":    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {r10,r11},{r0,r1,r2,r3},{r4,r5},{r10,r11};",
 "mma e4m3 k16 f16acc":    "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {r10,r11},{r0,r1},{r4},{r10,r11};",
 "mma kind::f8f6f4 e4m3 x e2m1": f"mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e2m1.f32 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4};",
 "mma kind::f8f6f4 e2m3":  f"mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m3.e2m3.f32 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4};",
 "mma mxf8f6f4 e4m3 1X":   f"mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4},r6,{{0,0}},r7,{{0,0}};",
 "mma mxf4 2X ue8m0":      f"mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4},r6,{{0,0}},r7,{{0,0}};",
 "mma mxf4nvf4 4X ue4m3":  f"mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4},r6,{{0,0}},r7,{{0,0}};",
 "mma mxf4nvf4 4X ue8m0":  f"mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4},r6,{{0,0}},r7,{{0,0}};",
 "mma mxf4nvf4 2X ue8m0":  f"mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {F4},{{r0,r1,r2,r3}},{{r4,r5}},{F4},r6,{{0,0}},r7,{{0,0}};",
 "mma s8 k32":             "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {r10,r11,r12,r13},{r0,r1,r2,r3},{r4,r5},{r10,r11,r12,r13};",
 "mma u4 k64":             "mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {r10,r11,r12,r13},{r0,r1,r2,r3},{r4,r5},{r10,r11,r12,r13};",
 "mma f64 k16":            "mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 {e0,e1,e2,e3},{e4,e5,e6,e7,e8,e9,e10,e11},{e12,e13,e14,e15},{e0,e1,e2,e3};",
 "pragma mma_throughput (PTX 9.3; older ptxas ignore it)": ".pragma \"mma_throughput\";",
 # asynchronous tensor cores
 "wgmma bf16":             "wgmma.fence.sync.aligned; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {f0,f1,f2,f3}, d0, d1, 1, 1, 1, 0, 0;",
 "tcgen05.fence":          "tcgen05.fence::before_thread_sync;",
 "tcgen05.alloc":          "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [sm], 32;",
 "tcgen05.mma f16":        "tcgen05.mma.cta_group::1.kind::f16 [r0], d0, d1, r1, 1;",
 # register reallocation, reductions, election
 "setmaxnreg.inc":         "setmaxnreg.inc.sync.aligned.u32 64;",
 "setmaxnreg.dec":         "setmaxnreg.dec.sync.aligned.u32 24;",
 "redux.sync s32":         "redux.sync.add.s32 r0, r1, 0xffffffff;",
 "redux.sync f32":         "redux.sync.max.NaN.f32 f0, f1, 0xffffffff;",
 "elect.sync":             "elect.sync r0|p0, 0xffffffff;",
 # clusters and distributed shared memory
 "barrier.cluster":        "barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;",
 "mapa":                   "mapa.shared::cluster.u32 r0, r1, r2;",
 "st.async":               "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [r0], r1, [r2];",
 "bulk smem->cluster":     "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [r0], [r1], 1024, [r2];",
 "bulk global->cluster multicast": "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [r0], [d0], 1024, [r2], h0;",
 "clc.try_cancel":         "clusterlaunchcontrol.try_cancel.async.mbarrier::complete_tx::bytes.b128 [r0], [r2];",
 "clc.try_cancel multicast": "clusterlaunchcontrol.try_cancel.async.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [r0], [r2];",
 # bulk copies (TMA)
 "bulk global->smem":      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [r0], [d0], 1024, [r2];",
 "bulk smem->global":      "cp.async.bulk.global.shared::cta.bulk_group [d0], [r0], 1024; cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0;",
 "bulk global->smem .ignore_oob": "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.ignore_oob [r0], [d0], 1024, 3, 5, [r2];",
 "bulk smem->global .cp_mask": "cp.async.bulk.global.shared::cta.bulk_group.cp_mask [d0], [r0], 1024, h0;",
 "st.bulk (zero shared memory)": "st.bulk.weak.shared::cta [r0], 1024, 0;",
 "tensor tile load":       "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [r0], [d0, {r3,r4}], [r2];",
 "tensor tile store":      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [d0, {r3,r4}], [r0];",
 "tensor tile::gather4 to cta": "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [r0], [d0, {r3,r4,r5,r6,r7}], [r2];",
 "tensor tile::scatter4":  "cp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4.bulk_group [d0, {r3,r4,r5,r6,r7}], [r0];",
 "bulk prefetch.L2":       "cp.async.bulk.prefetch.L2.global [d0], 1024;",
 "tensor prefetch":        "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [d0, {r3,r4}];",
 "tensormap.replace":      "tensormap.replace.tile.global_address.global.b1024.b64 [d0], d1;",
 "tensormap.replace .alloc_small (PTX 9.5)": "tensormap.replace.tile.global_address.alloc_small.global.b1024.b64 [d0], d1;",
 "cp.async 16B":           "cp.async.cg.shared.global [r0], [d0], 16; cp.async.commit_group; cp.async.wait_group 0;",
 # shared-memory matrix moves
 "ldmatrix x4 b16":        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {r0,r1,r2,r3},[r4];",
 "ldmatrix x4 trans b16":  "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {r0,r1,r2,r3},[r4];",
 "ldmatrix m16n16 x2 trans b8": "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {r0,r1,r2,r3},[r4];",
 "ldmatrix m8n16 x4 FP4 -> b8x16": "ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {r0,r1,r2,r3},[r4];",
 "ldmatrix m8n16 x4 FP6 -> b8x16": "ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b6x16_p32 {r0,r1,r2,r3},[r4];",
 "ldmatrix m16n16 x2 trans FP4 -> b8x16": "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8x16.b4x16_p64 {r0,r1,r2,r3},[r4];",
 "ldmatrix m8n16 x4 INT4 -> s8 (PTX 9.4)": "ldmatrix.sync.aligned.m8n16.x4.shared.s8.s4 {r0,r1,r2,r3},[r4];",
 "stmatrix x4 b16":        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [r4],{r0,r1,r2,r3};",
 "stmatrix m16n8 x4 b8":   "stmatrix.sync.aligned.m16n8.x4.trans.shared.b8 [r4],{r0,r1,r2,r3};",
 # wide loads, conversions, packed math
 "ld.global v8.b32 (256-bit)": "ld.global.v8.b32 {r0,r1,r2,r3,r4,r5,r6,r7},[d0];",
 "st.global v8.b32 (256-bit)": "st.global.v8.b32 [d0],{r0,r1,r2,r3,r4,r5,r6,r7};",
 "cvt f32->e2m1x2":        "cvt.rn.satfinite.e2m1x2.f32 b0, f0, f1;",
 "cvt e2m1x2->f16x2":      "cvt.rn.f16x2.e2m1x2 r0, b0;",
 "cvt e2m1x2->bf16x2":     "cvt.rn.bf16x2.e2m1x2 r0, b0;",
 "cvt bf16x2->e2m1x2":     "cvt.rn.satfinite.e2m1x2.bf16x2 b0, r0;",
 "cvt f32->e4m3x2":        "cvt.rn.satfinite.e4m3x2.f32 h0, f0, f1;",
 "cvt bf16x2->e4m3x2":     "cvt.rn.satfinite.e4m3x2.bf16x2 h0, r0;",
 "cvt ue8m0x2->bf16x2":    "cvt.rn.bf16x2.ue8m0x2 r0, h0;",
 "cvt e4m3x2->bf16x2":     "cvt.rn.bf16x2.e4m3x2 r0, h0;",
 "cvt bf16x2->ue8m0x2":    "cvt.rp.satfinite.ue8m0x2.bf16x2 h0, r0;",
 "cvt e2m1x2->bf16x2 * ue8m0x2": "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 r0, b0, h0;",
 "cvt e4m3x2->bf16x2 * ue8m0x2": "cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 r0, h0, h1;",
 "cvt f32->s2f6x2 (MXINT8)": "cvt.rn.satfinite.s2f6x2.f32 h0, f0, f1;",
 "cvt s2f6x2->bf16x2 * ue8m0x2": "cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 r0, h0, h1;",
 "fma bf16x2":             "fma.rn.bf16x2 r0, r1, r2, r3;",
 "fma f32 = bf16 * bf16 + f32": "fma.rn.f32.bf16 f0, h0, h1, f1;",
 "add f32 = f32 + f16":    "add.rn.f32.f16 f0, h0, f1;",
 "add.sat u8x4":           "add.sat.u8x4 r0, r1, r2;",
 "fma f32x2 (packed FP32)": "fma.rn.f32x2 d1, d2, d3, d4;",
 # sparse A, atomics, copies with memory order
 "mma.sp bf16 k32":        f"mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 {F4},{{r0,r1,r2,r3}},{{r4,r5,r8,r9}},{F4},r10,0;",
 "mma.sp e4m3 k64":        f"mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.e4m3.e4m3.f32 {F4},{{r0,r1,r2,r3}},{{r4,r5,r8,r9}},{F4},r10,0;",
 "mma.sp mxf8f6f4 k64":    f"mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {F4},{{r0,r1,r2,r3}},{{r4,r5,r8,r9}},{F4},r10,0,r6,{{0,0}},r7,{{0,0}};",
 "mma.sp mxf4 k128":       f"mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {F4},{{r0,r1,r2,r3}},{{r4,r5,r8,r9}},{F4},r10,0,r6,{{0,0}},r7,{{0,0}};",
 "mma.sp mxf4nvf4 k128":   f"mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {F4},{{r0,r1,r2,r3}},{{r4,r5,r8,r9}},{F4},r10,0,r6,{{0,0}},r7,{{0,0}};",
 "atom.cas b128":          ".reg .b128 q0, q1, q2; atom.cas.acq_rel.gpu.global.b128 q0, [d0], q1, q2;",
 "fence.proxy.async.shared::cta": "fence.proxy.async.shared::cta;",
 "fence release sync_restrict::shared::cta": "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;",
 "fence acquire sync_restrict::shared::cluster": "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;",
 "fence read-scoped release (PTX 9.4)": "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;",
 "fence.proxy.tensormap":  "fence.proxy.tensormap::generic.release.sys;",
 "multimem reduction":     "multimem.red.relaxed.sys.global.add.f32 [d0], f0;",
 # launch dependency
 "griddepcontrol":         "griddepcontrol.wait; griddepcontrol.launch_dependents;",
}
HEAD = """.version {ver}
.target {tgt}
.address_size 64
.visible .entry k(.param .u64 p) {{
 .reg .b32 r<32>; .reg .b64 d<8>; .reg .f64 e<16>; .reg .f32 f<16>; .reg .pred p<4>; .reg .b16 h<4>; .reg .b8 b<4>;
 .shared .align 128 .b8 sm[4096];
 {body}
 ret;
}}
"""
def run(job):
    name, body, tgt, ver, tmp = job
    base = os.path.join(tmp, re.sub(r"\W+", "_", name) + "_" + tgt)
    open(base + ".ptx", "w").write(HEAD.format(ver=ver, tgt=tgt, body=body))
    r = subprocess.run(["ptxas", "-arch=" + tgt, base + ".ptx", "-o", base + ".cubin"], capture_output=True, text=True)
    err = (r.stderr + r.stdout).strip().splitlines()
    msg = next((re.sub(r"^ptxas \S+, line \d+; ", "", l) for l in err if "error" in l.lower()), "")
    return name, tgt, r.returncode == 0, re.sub(r"^.*?error\s*:\s*", "", msg)[:150]
ap = argparse.ArgumentParser()
ap.add_argument("--targets", default="sm_90a,sm_100a,sm_103a,sm_120,sm_120f,sm_120a,sm_121a")
ap.add_argument("--ptx", default="9.2"); ap.add_argument("--jobs", type=int, default=16)
ap.add_argument("--errors", default="sm_120a")
a = ap.parse_args(); T = a.targets.split(",")
print("#", subprocess.run(["ptxas", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-2], "| .version", a.ptx)
with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(a.jobs) as ex:
    res = {(n, t): (ok, m) for n, t, ok, m in ex.map(run, [(n, b, t, a.ptx, tmp) for n, b in P.items() for t in T])}
w = max(map(len, P)) + 1
print("instruction".ljust(w), *[t.ljust(8) for t in T])
for n in P: print(n.ljust(w), *[("yes" if res[n, t][0] else "-").ljust(8) for t in T])
print(f"\n# why {a.errors} rejects")
for n in P:
    ok, m = res[n, a.errors]
    if not ok: print(f"{n}: {m}")
