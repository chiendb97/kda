# RTX 5090 (sm_120a) measurements

Measurements used two GeForce RTX 5090s (170 SMs each, 575 W limit) in one machine, driver 595.58.03, CUDA 13.2 (nvcc
and ptxas 13.2.51) and Nsight Compute 2026.1.0, at free clocks, with nothing else on the GPU unless a row says so. MMA
cycle counts are the same on both boards; power-limited kernels run up to 10 % faster on one of them, whose numbers are
given. Where a row names `compute-sanitizer` 2026.3 or 2026.4 or ptxas 13.4 or 13.5, they came from NVIDIA's
redistributable archives. No RTX PRO, smaller GeForce or GB10 board was measured: numbers for those are in the other
files, with their origin.

**Toolkit.** 13.2.51 is older than the fix of 13.2 Update 2 for nested thread divergence (`transfer.md` §6). Every probe
that checks values passes with it, and the release tests, both examples and the stress test give the same picture when
assembled by ptxas 13.5.79 (`scripts/with_ptxas.sh`).

**Probe (last column).** The program in `scripts/` that reproduces the row; its output is in `scripts/recorded/`,
written by `scripts/record.sh` (§16). Blank: no shipped reproducer.

**Timing (column T).** clk: `clock64` cycles in the kernel. K: in-kernel `%globaltimer` span, first CTA start to last
CTA end. E: CUDA events around one launch that follows an identical one. N: Nsight Compute. smi: nvidia-smi. A: no
timing, a count or an answer.

## 1. Device and toolchain

| Value | Condition | T | Probe |
|---|---|---|---|
| 170 SMs, L2 100,663,296 B, 512-bit bus, 33.67 GB; FP32 : FP64 rate 64 : 1 | device attributes | A | `device_probe.cu` |
| Shared memory per CTA 49,152 B, 101,376 B with opt-in; 102,400 B per SM | device attributes; CUTLASS carries the same 101,376 (`arch/arch.h:47`) | A | `device_probe.cu` |
| 101,376 B of static shared memory launches without opt-in and holds correct data | `sm_120a` target; `sm_120f` and `sm_120` stop in ptxas above 49,152 B | A | `device_probe.cu` |
| 49,156 B dynamic without opt-in, or 101,380 B with it: "invalid argument" | | A | `device_probe.cu` |
| 65,536 registers, 1,536 threads and 24 CTAs per SM | device attributes | A | `device_probe.cu` |
| CTAs resident on one SM by dynamic shared memory per CTA: 1 KB 24; 7 KB 12; 15 KB 6; 23.5 KB 4; 31.5 KB 3; 49 KB 2; 49.5 KB and more 1 | one-warp CTAs; the driver adds 1 KB per CTA | A | `device_probe.cu` |
| Largest cluster 16 CTAs (above 8 with the non-portable attribute) | RTX PRO 2000 reports 12 (FlashInfer #8752) | A | `device_probe.cu` |
| Which PTX forms each target assembles (89 forms × 7 targets) | ptxas 13.2.51; ptxas 13.5.79 for the forms of PTX 9.3–9.5 (`recorded/isa_probe_ptxas1351.out`) | A | `isa_probe.py` |
| A tensor map twice as long as its allocation: the copies read beyond it without an error. memcheck is silent by default and names the copy with `--check-tensor-ops yes` | `compute-sanitizer` 2026.4.0; the option exists from 2026.2.0 on and is in no manual | A | |
| `cuTensorMapEncodeTiled` returns "invalid value" for a box width or a row stride that is not a multiple of 16 bytes (tried 1–32 and 8–48) | as documented (CUDA Driver API) | A | |
| `-gencode arch=compute_120a,code=sm_120a`, `compute_120f` with `sm_120f` or `sm_120` build a block-scaled MMA; `-arch=sm_120a`, `-arch=sm_120` and `compute_120` do not | the shorthand also builds a `compute_120` image; guarded by `__CUDA_ARCH_FAMILY_SPECIFIC__` it builds | A | |
| `cuda::memcpy_async`, `cuda::ptx::cp_async_bulk`, `cp_async_bulk_tensor` and `…_tile_gather4` with `space_shared`: one native copy, no call. `space_cluster` and the deprecated `cp_async_bulk_tensor_2d_global_to_shared`: native copy plus `CALL.ABS` to `__cuda_syscall_cp_async_bulk…` | CCCL 3.2 of CUDA 13.2; static and dynamic addresses alike; name visible with `cuobjdump -elf`, not `-sass` | A | |

## 2. Clock and power

| Value | Condition | T | Probe |
|---|---|---|---|
| Maximum SM clock 3,090 MHz (nvidia-smi), 2,467 (CUDA attribute); memory 14,001 MHz | | smi | `device_probe.cu` |
| 2,880–2,973 MHz in light kernels, L2 and DRAM streams included | | clk/K | several |
| Clock at the start of a GEMM on 169 SMs, ms by ms: MXFP8 2,943 → 2,490 → 2,430 MHz, NVFP4 2,941 → 2,529 → 2,490, BF16 2,940 → 2,900 | timers inside the GEMM agree within 0.3 % with a monitor kernel on the 170th SM | clk/K | |
| GEMMs held at 575 W: 2,020–2,180 MHz (FP8, NVFP4), 2,725 (BF16); other board 1,810–1,950 and 2,680 | §14 | clk/K | `gemm_power.cu` |
| Held for 4 s, registers only: BF16 2,894 MHz, 251 TFLOPS, 371 W; MXFP8 2,794 MHz, 969 TFLOPS, 575 W; NVFP4 2,823 MHz, 1,958 TFLOPS, 575 W | every SM saturated | clk/K, smi | `sustained.cu` |
| Held for 4 s beside a DRAM stream on every SM: BF16 2,893 MHz, 251 TFLOPS, 1.70 TB/s, 568 W; FP8 with FP16 accumulators 2,615, 904, 1.64; MXFP8 2,486, 856, 1.67; NVFP4 2,565, 1,767, 1.61; INT8 2,623, 901 TOPS, 1.64; all but BF16 at 575 W | | clk/K, smi | `sustained.cu` |
| Why the clock falls: all 163 samples in which the driver names a reason say `SW Power Cap` (0x4), at 526–528 W and 2,010–2,200 MHz on average and 38–56 °C; none says thermal or hardware slowdown. 34 busy samples at 407–424 W name no reason | both boards, `clocks_event_reasons.*` every 200 ms beside `gemm_power.cu` | smi | |
| After a GPU core dump (user-triggered or on an exception) the board stays at 2,947 MHz, 130 W and 100 % utilization with no process on it; the next CUDA program that ends clears it | 3 of 3 dumps observed, CUDA 13.2 | smi | |
| The same binary on the other board: FP8 and NVFP4 GEMMs 3–7 % slower in bursts, 9–10 % held; BF16 equal | both idle and cool before | E | `gemm_power.cu` |

## 3. DRAM (GDDR7) reads

| Value | Condition | T | Probe |
|---|---|---|---|
| 1.70–1.71 TB/s, 95 % of the rated 1.792 | TMA, copies of 2–32 KB, 32–96 KB in flight per SM, 2 GiB | K | `tma_sweep.cu` |
| Bytes in flight per SM, 1–4 KB copies: 8 KB 1.65–1.69, 16 KB 1.68–1.70, 32 KB and more 1.68–1.71 TB/s | one issuing thread per SM, no consumer | K | `tma_sweep.cu` |
| The same with one handoff per copy to four consumer warps that read it: 1 KB copies 1.20 (bulk) and 1.27 (tensor), 2 KB 1.61–1.71, 4 KB 1.62–1.70, 8 KB and more 1.69–1.71 TB/s | | K | `tma_sweep.cu` |
| Bulk vs tensor copies, box width 32–128 B, no swizzle to 128B, tiles interleaved or in one run per CTA, lane 0 or `elect.sync`, 1–4 CTAs per SM: 1.66–1.71 TB/s throughout | 64 KB in flight, 4–16 KB tiles | K | `tma_sweep.cu` |
| Stream length: 32 MiB 1.61–1.63, 128 MiB 1.68–1.69, 512 MiB and more 1.70–1.71 TB/s | 16 KB copies, consumer reads | K | `tma_sweep.cu` |
| Global loads: 16 or 32 bytes per thread 1.69–1.70, 4 bytes 1.57–1.69 TB/s; an L1 no-allocate hint changes nothing | 256–2,048 threads per SM, 4 loads each | K | `read_paths.cu` |
| Global loads by bytes in flight per SM: 1 KB 0.43, 2 KB 0.86, 4 KB 1.44, 8 KB 1.68, 16 KB 1.69 TB/s | 32-byte loads, one per thread | K | `read_paths.cu` |
| `cp.async` (16 bytes) 1.65–1.70, bulk copies 1.66–1.70 TB/s | the same stages | K | `read_paths.cu` |
| Scattered rows, 64 / 128 / 256 B: `gather4` 0.80 / 1.53 / 1.66; one bulk copy per row 0.30 / 0.59 / 1.10; `cp.async` 0.60 / 0.60 / 0.60; contiguous tile 1.61 / 1.67 / 1.68 TB/s | 1 GiB, every row once in random order, 1 CTA per SM, 4 stages of 64 rows | K | `gather.cu` |

## 4. L2

| Value | Condition | T | Probe |
|---|---|---|---|
| 7.3–7.4 TB/s for sets of 17–95 MB; 7.3 at 100, 6.9 at 111, 6.2 at 134, 2.7 at 200 MB | all SMs read the whole set in rotated order, 16- or 32-byte loads | K | `read_paths.cu` |
| Bulk copies: 4 × 16 KB in flight 7.3, 8 × 4 KB 3.6 TB/s; `cp.async` 8 × 4 KB 2.9 | same | K | `read_paths.cu` |
| Per SM: 31.9 B/clk by loads and 21.0 by 4 × 16 KB bulk copies on 1–40 SMs; 19.8 on 128 and 14.8 on 170 SMs for both | L2-resident; the aggregate saturates at 7.4 TB/s, from about 85 SMs on by loads; clock in the kernel 2.93 GHz | K | `read_paths.cu` |

## 5. Shared memory and L1

| Value | Condition | T | Probe |
|---|---|---|---|
| `ldmatrix.x4` 39 / 77 / 113 / 128 B/clk per SM at 1 / 2 / 4 / 8 warps, latency 43.9 cycles | 128B-swizzled or linear 16-byte rows | clk | `smem_feed.cu` |
| `ldmatrix.x4` on linear 128-byte rows 16 B/clk, latency 99.9 | eight rows in one bank | clk | `smem_feed.cu` |
| `ldmatrix.x2` 128 B/clk, 39.4 cycles; `.x1` 64, 35.0 | 8 warps | clk | `smem_feed.cu` |
| `LDS.128` 127, 49.9 cycles; `LDS.64` 128, 41.4; `LDS.32` 64, 35.2; `STS.128` 128 (one warp 64); `STS.32` 64 B/clk | 8 warps | clk | `smem_feed.cu` |
| `ldmatrix.m8n16.x4 … .s8.s4` (INT4 to INT8) 13.4 / 6.8 / 4.3 / 4.0 / 4.0 cycles per instruction per SM at 1 / 2 / 4 / 8 / 16 warps; `.b16` beside it 13.3 / 6.6 / 4.5 / 4.0 / 4.0. Each fills 512 B of registers, from 256 and 512 B of shared memory | conflict-free rows; ptxas 13.5.79 | clk | `int4.cu` |
| MMA fed from shared memory, cycles per MMA per SM at 4 / 8 / 12 / 16 warps. 4-cycle kinds: warp tile 16 × 16 6.22 / 4.56 / 4.2 / 4.1; 16 × 32 7.31 / 4.47 / 4.1 / 4.0; 32 × 32 5.47 / 4.10 / 4.01 / 4.01; 32 × 64 and 64 × 32 4.21 / 4.00 / 4.1 / 4.0; 64 × 64 4.53 / 4.02 / 4.02. 8-cycle kinds: 8.0–8.1 from 8 warps for every tile | operands resident in shared memory, `ldmatrix.x4`, no scales loaded | clk | `smem_feed.cu` |
| L1 left (KB) by dynamic shared memory per CTA, at default / 0 % / 32 % / 100 % preferred carveout: 1 KB 56 / 112 / 56 / 20; 7 KB 20 / 112 / 88 / 20; 8 KB 20 / 104 / 56 / 20; 15 KB 20 / 104 / 88 / 20; 16 KB 20 / 88 / 56 / 20; 31 KB 20 / 88 / 88 / 20; 32 KB 20 / 56 / 56 / 20; 63 KB 56 / 56 / 56 / 20; 64 KB and more 20 always | one CTA, one thread chasing pointers; largest set that stays in L1; every percentage in the recorded output | clk | `pdl_carveout.cu` |

## 6. Tensor cores (`mma.sync`)

Every kind was checked against a host model on 1,024 random products (131,072 elements, 0 wrong) before it was timed.

| Kind | K | Cycles per MMA per SM at 1 / 4 / 8 / 16 warps | MAC per clock per SM | Latency | All 170 SMs |
|---|---|---|---|---|---|
| `f16`, `bf16`, FP32 acc | 16 | 32.3 / 8.0–8.1 / 8.0 / 8.0 | 256 | 34.4 | 254–255 TFLOPS |
| `f16`, FP16 acc | 16 | 16.8 / 4.2 / 4.0 / 4.0 | 512 | 29.0 | 495 |
| `tf32` | 8 | 32.3 / 8.1 / 8.0 / 8.0 | 128 | 34.4 | 127 |
| `e4m3`, `e5m2`, `kind::f8f6f4` (any pair), FP32 acc | 32 | 32.3 / 8.1 / 8.0 / 8.0 | 512 | 34.4 | 502–504 |
| `e4m3`, FP16 acc | 32 | 16.8 / 4.2 / 4.0 / 4.0 | 1,024 | 29.0 | 1,001 |
| `kind::mxf8f6f4`, an FP8 operand on at least one side | 32 | 17.3 / 4.3 / 4.0 / 4.0 | 1,024 | 29.0 | 948–973 |
| `kind::mxf8f6f4`, FP6 or FP4 on both sides | 32 | 32.5 / 8.1 / 8.0 / 8.0 | 512 | 34.4 | 502 |
| `kind::mxf4` 2X; `kind::mxf4nvf4` 4X (UE4M3 or UE8M0) | 64 | 17.3 / 4.3 / 4.0 / 4.0 | 2,048 | 29.0 | 1,984–2,003 |
| `s8` | 32 | 16.7 / 4.2 / 4.0 / 4.0 | 1,020 | 27.0 | 1,000 TOPS |
| `u4` (two IMMAs and shifts) | 64 | 163.5 / 40.9 / 23.2 / 16.8 (32 warps 16.0) | 512 | 136.5 | 478 TOPS |

Probe: `mma_kinds.cu`, clk and K; four independent accumulator chains per warp. The same program checks the scale
selectors (12 of 12 maps) and times all 25 operand-type pairs of the two 8-bit kinds. Worst error of one MMA relative to
Σ|a·b|: FP32 accumulators ≤ 1.6 × 10⁻⁷, FP16 accumulators 4 to 5 × 10⁻⁴.

**INT4 through the INT8 tensor core.** `ldmatrix.sync.aligned.m8n16.x4.shared.s8.s4` (PTX 9.4) followed by the `s8` MMA:
INT8 × INT4, INT4 × INT8 and INT4 × INT4 are exact on 1,024 random 16 × 16 × 32 products each (262,144 elements, 0
wrong). A row is 8 bytes of shared memory, the first value in the low nibble; lane 4 g + t receives the sign-extended
bytes 4 t to 4 t + 3 of row g. Fed from shared memory, 8 warps, warp tiles of 32 × 32: 4.03 cycles per MMA per SM (1,016
MAC per clock) for INT8 × INT8, INT8 × INT4 and INT4 × INT4 alike; the `u4` MMA on the same packed data 23.45 (349).
Probe: `int4.cu`, assembled by ptxas 13.5.79, clk.

**2:4 sparse MMAs** (`mma.sp::ordered_metadata`). Operands in registers; timed, values not checked. "Effective" counts
the zeros of A as work, as NVIDIA's sparse TFLOPS do. Probe: `sparse.cu`, clk and K.

| Kind | K | Cycles per MMA per SM at 1 / 4 / 8 / 16 warps | Effective MAC per clock per SM | Latency | All 170 SMs, effective |
|---|---|---|---|---|---|
| `bf16`, FP32 acc | 32 | 32.5 / 8.05 / 8.0 / 8.0 | 512 | 34.4 | 511–512 TFLOPS |
| `f16`, FP16 acc | 32 | 17.3 / 4.3 / 4.0 / 4.0 | 1,024 | 29.0 | 976–988 |
| `tf32` | 16 | 32.4 / 8.07 / 8.0 / 8.0 | 256 | 34.4 | 255–256 |
| `e4m3`, FP32 acc | 64 | 32.1 / 8.1 / 8.0 / 8.0 | 1,024 | 34.4 | 1,021–1,024 |
| `kind::f8f6f4` `e4m3`, FP16 acc | 64 | 17.3 / 4.3 / 4.0 / 4.0 | 2,047 | 29.0 | 2,002–2,012 |
| `kind::mxf8f6f4`, `e4m3` × `e4m3` or `e2m1` | 64 | 17.3 / 4.3 / 4.03 / 4.03 | 2,032 | 29.0 | 1,902–1,997 |
| `kind::mxf4` 2X; `kind::mxf4nvf4` 4X | 128 | 17.3 / 4.3 / 4.03 / 4.03 | 4,065 | 29.0 | 3,976–3,994 |
| `s8` | 64 | 17.1 / 4.3 / 4.02 / 4.02 | 2,040 | 27.0 | 1,993–2,003 TOPS |

## 7. CUDA cores

Lane operations per clock per SM (32 = one warp instruction per clock) with 8 warps, and dependent latency in cycles.
Probe: `op_rates.cu`, clk.

| Instruction | Rate | Latency |
|---|---|---|
| `add/mul/fma/max.f32`, `add.u32`, `add.sat.u8x4` | 117 | 6–6.8 |
| `mad.lo.u32`, `mul.lo.u32`, 3-input `lop3`, shifts, `prmt`, `fma.bf16x2`, `fma.f16x2`, `mul.bf16x2`, `cvt` f32 → bf16x2 | 64 | 6–6.5 |
| `cvt` e2m1x2 or e4m3x2 → bf16x2, with or without a UE8M0 scale per element (`.scaled::n2::ue8m0`) | 63–64 | 6–6.5 |
| `mad24.lo` | 51 | 12 |
| `cvt` bf16x2 or two f32 → e2m1x2, e4m3x2 or ue8m0x2 | 32 | 9.8 |
| `cvt` s2f6x2 → bf16x2, with or without a UE8M0 scale per element | 63–64 | 6–6.5 |
| `cvt` bf16x2 → s2f6x2 | 32 | 10 |
| `add.f32x2`, `mul.f32x2`: two FP32 operations per lane, 98–101 per clock | 49–51 | 6.2 |
| `fma.f32x2`: two FP32 operations per lane, 78–82 per clock | 39–41 | 6.2–6.5 |
| `mad.hi.u32`; `vabsdiff4.add` | 24 | 11.5; 23 |
| `ex2`, `rsqrt`, `lg2`, `tanh`, `sin` (approx), `popc` | 16 | 18 (`sin` 22.5) |
| `shfl.sync` | 16 | 31 |
| `fma.f64` | 2 | 62 |

What the conversions compute (`convert.cu`, every input code against a host model): FP4 and FP8 to BF16, plain or
scaled, exact for every normal result; the low nibble or byte goes to the low half. BF16 to E2M1 and E4M3 with
`.rn.satfinite`: nearest, ties to even, saturating at 6 and 448, NaN becomes the largest value of E2M1 and NaN of E4M3.
BF16 to UE8M0: `.rp` the next power of two at or above |x|, `.rz` at or below; the sign is ignored, 0 gives code 0,
infinity 0xFE, NaN 0xFF. E2M1 times E4M3 in BF16 is exact for all pairs. S2F6, the element of MXINT8, is a signed byte
divided by 64: to BF16 exact for all codes, with a UE8M0 scale exact for every normal result; BF16 to S2F6 rounds 64 x
to the nearest integer, ties to even, clamps to −128…127 and turns NaN into 127.

The packed two-wide FP32 forms (`add`, `mul`, `fma` with `.f32x2`, PTX 8.6) assemble for `sm_120` and compute what two
scalar instructions compute (`fma.rn.f32x2` against `fmaf` on 524,288 pairs, 0 wrong). ptxas emits `FADD2`, `FMUL2` and
`FFMA2` for `sm_100a` and two scalar `FADD`, `FMUL` or `FFMA` for `sm_120a`: there they are slower than the scalar form.

## 8. Work beside a full-rate MMA stream

One CTA of 16 warps: 8 run MMAs on registers, 8 run the work, sized to take equally long alone. Factor on the MMA
stream; 1.00 means free overlap, 1.95–2.00 none. Probe: `overlap.cu`, clk.

| Work (rate alone) | BF16 | MXFP8 | NVFP4 |
|---|---|---|---|
| MUFU.EX2 or .RSQ (16 lanes/clk) | 1.00 | 1.01 | 1.01 |
| `ldmatrix.x4` (128 B/clk) | 1.05 | 1.18 | 1.18 |
| `LDS.128` (125 B/clk) | 1.05 | 1.19 | 1.19 |
| Shifts and logic (21 lanes/clk) | 1.05 | 1.20 | 1.20 |
| IMAD (60 lanes/clk) | 1.09 | 1.27 | 1.25 |
| INT4 → BF16 by bit operations and `fma.bf16x2` (42 values/clk) | 1.20 | 1.42 | 1.42 |
| FP4 → BF16 times a UE8M0 scale by `cvt` (117 values/clk) | 1.05 | 1.15 | 1.15 |
| FFMA (117 lanes/clk) | 1.74, span 1.95 | 1.74, span 1.95 | 1.71, span 1.95 |

The share of a work's time that adds to the total falls with its density: FFMA at 1.5 / 2.6 / 3.9 warp instructions per
clock 0.28 / 0.43 / 1.00 beside BF16 and 0.52 / 0.66 / 1.00 beside MXFP8; IADD at 1.5 / 3.8 0.11 / 0.25 and 0.24 / 0.55;
`fma.bf16x2` at 2.0 0.21 and 0.40; shifts at 2.0 0.09 and 0.16.

The same question inside one loop: 8 warps run m16n8k16 MMAs and rebuild every B fragment from packed 4-bit words.
Cycles per MMA per SM when 1 / 2 / 4 row tiles of 16 use each fragment. Probe: `w4a16.cu`, clk.

| Route from 4 bits to BF16 | 8-cycle MMA (`bf16`) | 4-cycle MMA (`f16`, FP16 acc) |
|---|---|---|
| B already in registers | 8.01 / 8.00 / 8.00 | 4.06 / 4.03 / 4.02 |
| MXFP4: `cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2` | 8.05 / 8.15 / 8.04 | 4.16 / 4.14 / 4.07 |
| NVFP4: `cvt` of values and scale, `mul.bf16x2` | 8.51 / 8.27 / 8.14 | 4.47 / 4.16 / 4.06 |
| INT4: mask, or, `fma.bf16x2` | 8.54 / 8.19 / 8.11 | 4.92 / 4.42 / 4.08 |
| FP4: shift, mask, `mul.bf16x2` | 8.55 / 8.26 / 8.13 | 5.41 / 4.67 / 4.30 |

## 9. Registers

| Value | Condition | T | Probe |
|---|---|---|---|
| Registers granted per thread: up to 256 threads per SM 255; 288–384 168; 416–512 128; 544–640 96; 768 80; 1,024 64 | `__launch_bounds__(threads, blocks)`, threads × blocks per SM; the same on `sm_90a`, `sm_100a`, `sm_120a` | A | `regcap.py` |
| 8 warps that need more than 168 registers in a 384-thread CTA: 1,806 cycles per iteration with 168 for everyone (279 spill instructions; 1,795–1,825 in repeats), 834 with `setmaxnreg` 232 / 40 (none); 832 is the instruction bound | | clk | `regalloc.cu` |
| `__launch_bounds__(384)` without a block count: ptxas ignores `setmaxnreg` (warning C7508); with a call in the kernel, too (C7506) | ptxas 13.2 | A | `regalloc.cu` |
| Producer and compute code merged after `setmaxnreg`: 1.4–4.8 KB of spills, BF16 GEMM 0.65 → 8.13 ms, NVFP4 (256-row tile) to 24.7 ms | earlier version of the example | E | |

## 10. Latencies and handoffs

| Value | Condition | T | Probe |
|---|---|---|---|
| Dependent loads: 16 KB set 59 cycles, 64 KB 120, L2 (1–64 MB) 365 (124 ns), DRAM 655 (222 ns) | one thread, 2,949 MHz | clk | `latency.cu` |
| `bar.sync` 15 cycles for 1 warp, +2 per further warp (16 warps 45) | | clk | `latency.cu` |
| `elect.sync` 9, shared store and load 33, `shfl` 42, ballot + popc 43, `redux.sync.add.s32` 45, shared atomic 97 cycles | with the loop | clk | `latency.cu` |
| Global atomics: add relaxed 425, compare-and-swap 402, add acq_rel.gpu 957; `fence.acq_rel.gpu` 287 cycles | one warp, uncontended | clk | `latency.cu` |
| Handoff between warps: named barrier 71–76, beside MMAs 72–79; mbarrier 195–202 (every thread arrives), 211–221 (one arrive per warp), beside MMAs 194–226 cycles | half a round trip, 1 or 4 warps per side | clk | `handoff.cu` |
| Bulk copy, issue to visible: 459 cycles for 16 B, 481 for 1 KB, 565 for 4 KB, 948 for 16 KB from L2; 1,044 / 1,303 / 1,401 / 1,648 from DRAM | one at a time | clk | `handoff.cu` |
| Ring of ≥ 4 slots: ≥ 232 cycles per slot; with the slot read by four warps 295–305 (1–2 KB), 366–372 (4 KB), 500 (8 KB), 773 (16 KB) | L2-resident source, linear loads | clk | `handoff.cu` |
| The proxy fence before the release: 0–8 cycles per slot | | clk | `handoff.cu` |

## 11. Stage release without a proxy fence

Consumers read 8 KB stages (2 per CTA) with `ldmatrix.x4`, release them, then use the registers. "Stale" counts words
that belong to the next lap. No other kind of wrong word appeared in any run. Rows are linear 128 B, all in one bank, so
the loads queue; with 16-byte rows even the deliberately wrong form shows 0. Probe: `stage_release.cu`, 2 s per variant,
A.

| Release | Quiet GPU | 11 other warps load shared memory | The same plus a second stream |
|---|---|---|---|
| released before the loads (positive control) | – | 1.3 × 10¹¹ of 6 × 10⁸ stage reads | – |
| every reader arrives, no fence | 4.1 × 10⁷ of 5.9 × 10⁹ | 2.3 × 10¹⁰ | 1.2 × 10¹⁰ of 3 × 10⁸; 4 stages 1.1 × 10¹⁰ |
| `__syncwarp()`, lane 0 arrives | 3.8 × 10⁷ | 2.8 × 10¹⁰ | 1.4 × 10¹⁰ |
| named barrier over all readers, then arrive | 1.5 × 10⁹ of 4.2 × 10⁹ | 2.0 × 10¹⁰ | 1.0 × 10¹⁰ |
| producer fences after its empty wait | 0 of 5.8 × 10⁹ | 0 | 0 |
| every reader `fence.proxy.async.shared::cta`, `__syncwarp()`, lane 0 arrives | 0 of 3.6 × 10⁹ | 0 | 0 |
| every reader `…release.sync_restrict::shared::cta.cluster`, arrives | 0 of 3.6 × 10⁹ | 0 | 0 |
| read-scoped fence of PTX 9.4, a later shared load follows the stage loads † | 3.3 × 10⁶ of 5.9 × 10⁹ | 2.0 × 10¹⁰ | 9.9 × 10⁹ |
| read-scoped fence, no later shared load † | 0 of 3.5 × 10⁹ | 0 | 0 |
| read-scoped fence in the readers and `…acquire.sync_restrict::shared::cluster.cluster` in the producer after its empty wait, a later shared load follows † | 3.8 × 10⁶ of 5.9 × 10⁹ | 2.0 × 10¹⁰ | 9.9 × 10⁹ |

† PTX from nvcc 13.2 raised to version 9.4 or 9.5 and assembled by ptxas 13.5.79, run on the same driver; output
`recorded/stage_release_ptxas1351.out` (second board). ptxas 13.4.59, 13.4.92 and 13.5.79 all turn that fence into a
`NOP` that waits for scoreboards, and give a load no scoreboard when a later shared load covers it. In the SASS of
13.5.79 the stage `LDSM`s then name no scoreboard and the `NOP` before `SYNCS.ARRIVE` has nothing to wait for; the
producer's acquire fence is a `NOP` as well, while `…release.sync_restrict::shared::cta.cluster` becomes
`MEMBAR.ALL.CTA` and `FENCE.VIEW.ASYNC.S`, for whose scoreboard the arrive waits.

**Not an assembler bug of 13.2.** ptxas 13.4 fixed a missing ordering between a TMA load and its flush (`transfer.md`
§6). The same probe assembled by ptxas 13.5.79 fails as before: bare release 5.3 × 10⁷ stale words quiet and 2.4 × 10¹⁰
beside eleven loading warps, `__syncwarp()` 9.5 × 10⁷ and 2.4 × 10¹⁰, named barrier 2.9 × 10⁹ and 2.0 × 10¹⁰; the fenced
forms 0.

**The same omission in whole GEMMs.** `examples/gemm.cu` and `examples/w4a16_gemm.cu` replayed in a CUDA graph, each
output compared bitwise with a quiet run; the second stream copies 256 MB and runs a kernel on 85 SMs whose warps load
shared memory. 2048 × 2560 × K, 1 s per row. Probe: `stress.cu`, A.

| Kernel | Without the fence: wrong of all replays, quiet | Beside the second stream | With the fence, both |
|---|---|---|---|
| NVFP4, 128 × 128 tile | 722 of 12,416 | 108 of 8,960 | 0 of 21,504 |
| BF16, 128 × 128 | 1 of 9,216 | 47 of 7,296 | 0 of 16,512 |
| MXFP8, 128 × 128 | 0 of 12,544 | 0 of 9,088 | 0 of 21,632 |
| MXFP8, 256 × 128 | 0 of 13,312 | 0 of 9,472 | 0 of 22,912 |
| NVFP4, 256 × 128 | 0 of 13,696 | 0 of 9,600 | 0 of 23,296 |
| BF16 × MXFP4, 128 × 128 | 0 of 9,600 | 0 of 7,552 | 0 of 17,280 |

Two more runs, one on the other board: NVFP4 0.7–6 %, BF16 0.02–0.08 % quiet and 0.5–0.8 % beside the stream, 0
elsewhere. With one arrive per warp after `__syncwarp()` (five runs) NVFP4 failed 2–28 % and BF16 0.1 %.
`release_audit.py` reports a `PENDING` arrive in every unfenced kernel and none in the fenced ones. Assembled by ptxas
13.5.79, on the other board, 2 s per row: NVFP4 128 × 128 7 of 23,808 quiet and 25 of 17,792 beside the stream, BF16 1
of 18,176 and 88 of 14,464, the other four 0; fenced 0 of all.

**Cost of the forms.** Fence and arrive in every reader vs fence, `__syncwarp()` and one arrive per warp: BF16 −0.1 %
time, unit-scaled FP8 −0.4 to −0.6, MXFP8 −0.1 to −1.4, NVFP4 −0.5 to −1.8 (`examples/gemm.cu` in both forms,
alternating in one process, two runs, E).

**What racecheck sees.** Probes: `racecheck_release.cu` (a ring in seven release forms) and the examples through
`stress.cu`, A; `recorded/racecheck_release.out` and `racecheck_release_san2026.4.out`.

| Kernel | `compute-sanitizer` 2026.1.0 and 2026.3.0 (CUDA 13.2, 13.4) | 2026.4.0 (CUDA 13.5 and 13.5 Update 1) |
|---|---|---|
| Plain bulk copies, every reader arrives, no fence | 0 hazards | hazards, "missing fence.proxy.async.shared" |
| The same with a fence in every reader: `fence.proxy.async`, `…shared::cta`, `…shared::cluster`, `.sync_restrict` or read-scoped | 0 | 0 |
| Fence in the producer only | 0 | hazards, "missing …" |
| One arrive per warp after `__syncwarp()` | 123,024 hazards, fenced or not | the same with the fence, twice as many without |
| Stages filled by tensor copies, even released *before* the loads | 0 | 0, also with `--check-tensor-ops yes` |
| The six example kernels without the fence, tensor copies replaced by plain ones (`-DRACECHECK`) | 0 | all six reported, 6–10 races each, 3 s in total; 3 min with `--racecheck-report hazard`, which names the missing fence |
| The same with the fence | 0 | 0 |

`synccheck` (2026.1.0 and 2026.4.0) reports 0 errors for the seven release forms and for 18 of the probes. For a
`__syncthreads()` that the two warp roles of a kernel reach at different call sites it reports "Barrier error detected.
Divergent thread(s) in block": 192 to 288 errors per run of the examples and of `regalloc.cu` when they end with
`__syncthreads()`, and 0 when they end with `__barrier_sync(0)`, as they do (same speed, stress and racecheck results
unchanged).

## 12. Clusters and distributed shared memory

| Value | Condition | T | Probe |
|---|---|---|---|
| Clusters of 2–16 launch, each CTA on its own SM; resident at 98 KB per CTA: size 2 85 clusters, 4 41, 8 19, 16 8 (170, 164, 152, 128 CTAs) | | A | `cluster.cu` |
| Loads from the neighbor's shared memory: latency 221 cycles (own 29), 2.7–3.8 B/clk per CTA (own 127) | `LDS.128`, 8 warps | clk | `cluster.cu` |
| One copy, cycles until the destination sees it, for 16 B / 1 KB / 16 KB: global to own `.shared::cta` 959 / 988 / 1,508; the same written `.shared::cluster` 1,068 / 1,097 / 1,617; to the neighbor 1,579 / 13,415 / 207,779; multicast to both 2,240 / 62,407 / 997,201; shared to neighbor's shared 843 / 1,261 / 8,471 | each round includes an acknowledging remote arrive; another run: 1,671 to the own CTA, 213,154 to the neighbor, 1,007,756 by multicast for 16 KB | clk | `cluster_copy.cu` |
| `st.async` of 4 bytes to the neighbor 805 cycles | same | clk | `cluster_copy.cu` |
| A stream in which every CTA loads its own copy delivers 3.1 TB/s (pairs), multicast 0.01 TB/s; no wrong words | 1 GiB, 16 KB copies | K | `cluster.cu` |
| First launch of a kernel with one copy to `.shared::cluster`: 3,386 MiB more device memory in use, for the rest of the process; to `.shared::cta` 0 | no clusters launched, both launch orders | A | `cluster_memory.cu` |

## 13. Launch, PDL, cluster launch control

| Value | Condition | T | Probe |
|---|---|---|---|
| Period per empty kernel 2.9–3.3 µs when the host launches one by one, 0.81 queued, 0.66 in a graph | 200 launches | K | `launch_cost.cu` |
| `cudaEventElapsedTime` moves in steps of 2.048 µs (± 0.03): average over ten launches or more | 400 pairs of events around one launch of 1,000 to 39,700 cycles | E | |
| The next kernel's first cycle: 0.77 µs after the last write of the kernel before it; 0.51 with PDL; 0 stale reads | medians; timer steps of 0.26 µs | K | `pdl_carveout.cu` |
| Alternating 1 KB and 98 KB of shared memory between kernels: no measurable cost | | K | `pdl_carveout.cu` |
| Cluster launch control: every tile exactly once for grids of 1 to 100,000 CTAs, 20 launches each | | A | `clc.cu` |
| First `try_cancel` to visible answer 440 cycles [436, 446] | one CTA per SM, all asking at once | clk | `clc.cu` |
| 3,400 tiles of 2,000 / 10,000 cycles: one CTA per tile 19.3 / 73.5 µs, round robin 15.3 / 69.6, CLC one ahead 17.5 / 71.9 | tile = a spin, 60 KB of shared memory per CTA | K | `clc.cu` |
| Tile lengths 1 : 4 : 16 units of 2,000 / 10,000 cycles: one CTA per tile 92.3 / 438, round robin 121 / 599, CLC 97.4 / 471 µs | same | K | `clc.cu` |

## 14. GEMMs

4352 × 5120 × K, BF16 output, operands in L2, all 170 SMs, one CTA of 384 threads per SM. Probe: `../examples/gemm.cu`
(checked against a double-precision reference, 11 of 11 cases), E, median of 11.

| Operands | Tile | K | ms | TFLOPS |
|---|---|---|---|---|
| BF16 | 128 × 128 | 4,096 | 0.735 | 248 |
| FP8, plain `e4m3` MMA | 128 × 128 | 8,192 | 0.743 | 491 |
| FP8, `mxf8f6f4` with unit scales | 128 × 128 / 256 × 128 | 8,192 | 0.520 / 0.467 | 702 / 782 |
| MXFP8 | 128 × 128 / 256 × 128 | 8,192 | 0.532 / 0.477 | 686 / 765 |
| MXFP8 | 256 × 128 | 4,096 | 0.244 | 749 |
| NVFP4 | 128 × 128 / 256 × 128 | 16,384 | 0.547 / 0.463 | 1,335 / 1,578 |
| NVFP4 | 256 × 128 | 4,096 | 0.133 | 1,371 |

The same kernels with the SM clock read while they run: 3328 × 4992 on 169 SMs, the clock sampler on the last one.
Burst: 16 launches, ~8 ms. Held: the last second of 2.5 s without a pause, at 575 W. Probe: `gemm_power.cu`, E and
clk/K.

| Operands, tile | Burst: TFLOPS, MHz, share of the MMA rate at that clock | Held | From L2, B/clk per SM (needed at 100 %) |
|---|---|---|---|
| BF16, 128 | 249, 2,930, 98 % | 232, 2,725, 98 % | 7.9 (8.0) |
| FP8 unit scales, 128 | 718, 2,411, 86 % | 638, 2,120, 87 % | 13.8–13.9 (16.0) |
| FP8 unit scales, 256 | 792, 2,471, 93 % | 700, 2,182, 93 % | 11.1 (12.0) |
| MXFP8, 128 | 692, 2,403, 83 % | 614, 2,092, 85 % | 13.7–14.0 (16.5) |
| MXFP8, 256 | 770, 2,439, 91 % | 677, 2,141, 91 % | 11.3 (12.4) |
| NVFP4, 128 | 1,328, 2,486, 77 % | 1,232, 2,024, 88 % | 13.9–15.8 (18.0) |
| NVFP4, 256 | 1,571, 2,480, 92 % | 1,374, 2,166, 92 % | 12.4 (13.5) |

| Value | Condition | T | Probe |
|---|---|---|---|
| Share of the MMA rate per clock on 1 / 34 / 85 / 136 / 169 SMs. BF16-128 98 / 99 / 99 / 98 / 98 %; FP8 unit-128 93 / 93 / 93 / 89 / 86, -256 96 / 97 / 96 / 94 / 92; MXFP8-128 90 / 91 / 90 / 87 / 83, -256 95 / 95 / 95 / 93 / 91; NVFP4-128 91 / 90 / 90 / 89 / 77, -256 95 / 95 / 95 / 93 / 92. Clock of the 4-cycle kinds 2,945 / 2,942 / 2,907–2,931 / 2,594–2,690 / 2,400–2,486 MHz | bursts, L2-resident, whole waves | clk/K | `gemm_power.cu` |
| BF16 × MXFP4 with dequantization in the loop, 2048 × 4096 × 4096 = 512 tiles of 128 × 128: tiles cut across CTAs (170 CTAs, equal shares) 0.279 ms, 247 TFLOPS, busiest CTA at 97.2 % of the MMA rate of all SMs; whole tiles (128 CTAs × 4) 0.367 ms, 73.7 %. 4096 × 4096 × 4096, cut: 0.555 ms, 97.8 % | 8 of 8 correctness cases, repeats bitwise equal | E, clk | `../examples/w4a16_gemm.cu` |
| The same kernel with fragments copied from 16-byte loads instead of built once: 148 instead of 6 `MOV` per 64 MMAs, 2.0 % more cycles (repeated: 216 vs 60 `MOV` in the kernel, 2.0 %). With the loop state computed before the roles split: 40 B of spills, 0.7 % | 2048 × 4096 × 4096, three alternating runs | clk | |
| Largest \|error\| ÷ Σ\|a·b\| of FP32 accumulation for K = 1,024 / 4,096 / 16,384 / 65,536, in 10⁻⁷: BF16 3.0 / 4.9 / 10 / 22, MXFP8 0.3 / 0.7 / 2.0 / 4.8, NVFP4 0 / 0.3 / 0.7 / 2.9, FP8 with unit scales 0 | 32,768 elements each, random operands of both signs, against float64 | A | |
| Scales in the TMA stage instead of one global load per lane: NVFP4 1,114 → 1,550 TFLOPS, MXFP8 722 → 746, control without scales 772 → 768 | 256 × 128 tile, FP32 output | E | |
| CUTLASS 4.9.1 examples on the same board: 79b (NVFP4) 1,361 TFLOPS at K = 4,096, 1,457 at 16,384, 830 for 2048³; 79c (E4M3 × MXFP6) 755 at 4,096, 763 at 8,192, 549 for 2048³ | `nvcc -O3`, 4352 × 5120 except 2048³, their own timing; 79b also quantizes its output to NVFP4, so it does more than `gemm.cu` | | |
| `examples/gemm.cu` assembled by ptxas 13.5.79 instead of 13.2.51: equal within 1 % (NVFP4 256 × 128 −1 %). With `.pragma "mma_throughput"` (PTX 9.3) in every kernel: FP8 with unit scales 128 × 128 668 → 680 TFLOPS, MXFP8 651 → 663–665, the 256-row FP8 tiles +0.4 to +0.8 %, BF16, plain FP8 and NVFP4 unchanged; each kernel then spills 8 bytes | other board, alternating runs | E | |

## 15. Nsight Compute 2026.1.0

The GEMM example profiled once per data type, `scripts/recorded/ncu_gemm.out` (command and metric names in its header).
Its percentages are shares per clock, within 1 point of §14 for 256-row tiles and 3 for 128-row ones (NVFP4 in bursts:
10).

| Value | Condition | T | Probe |
|---|---|---|---|
| `sm__ops_path_tensor_src_fp8_dst_fp32_sparsity_off.sum` counts FP8 exactly (2 M N K), but takes the halved plain rate as its peak: 98.2 % for the plain MMA, **172–186 %** for unit scales and MXFP8 | all SMs, BF16 output | N | |
| `sm__ops_path_tensor_src_fp4_dst_fp32_sparsity_off` counts NVFP4 exactly: 87.5 % of peak for the 128 × 128 tile, 92.0 % for 256 × 128 | same | N | |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off` 98.2 % | BF16 | N | |
| `sm__inst_executed_pipe_tensor_subpipe_hmma.avg.pct_of_peak_sustained_elapsed` takes one instruction per 4 cycles as 100 %: BF16 and plain FP8 at their limit show 49 %, unit-scale and MXFP8 86–93 %, NVFP4 87–92 % | same | N | |
| SM clock under ncu, `sm__cycles_elapsed.avg.per_second`. `--clock-control boost` (the default): 2,440–2,465 MHz for light kernels, BF16 and plain FP8, 2,080–2,190 for the 4-cycle GEMMs; `base`: 1,975–2,016 and 1,836–1,877 | one launch each, `recorded/ncu_clock.out` | N | |
| With `--kernel-name gemm --filter-mode per-launch-config`, kernels that differ only in template arguments count as one and some are never profiled | `--kernel-name-base demangled` with a regular expression separates them | A | |

## 16. Scripts

Build with `-gencode arch=compute_120a,code=sm_120a` (plain `-arch=sm_120a` also embeds generic PTX, which rejects the
block-scaled MMAs). `scripts/record.sh <folder> [name …]` builds the probes and both examples in a scratch folder, runs
them one after another on the visible GPU and writes `<folder>/<name>.out` for each; every program ends within about a
minute. `int4.cu` and the read-scoped rows of `stage_release.cu` need a ptxas of CUDA 13.4 or newer: with an older
toolkit set `PTXAS` to one, and `record.sh` builds those two through `with_ptxas.sh`. `SANITIZER` names the
`compute-sanitizer` for `racecheck_release`.

| Script | Produced |
|---|---|
| `device_probe.cu` | §1 device rows; §2 maximum clocks |
| `isa_probe.py` | §1 PTX forms by target; `recorded/isa_probe.out`, `isa_probe_ptxas1351.out` |
| `tma_sweep.cu`, `read_paths.cu`, `gather.cu` | §3; `read_paths.cu` also §4 |
| `smem_feed.cu`, `pdl_carveout.cu` | §5 loads and MMA feed; L1 by carveout, and the PDL rows of §13 |
| `mma_kinds.cu`, `sparse.cu`, `int4.cu` | §6 dense kinds and scale selectors; 2:4 sparse; INT4, and its `ldmatrix` row in §5 |
| `op_rates.cu`, `convert.cu` | §7 rates and latencies; what the conversions compute |
| `overlap.cu`, `w4a16.cu` | §8 |
| `regcap.py`, `regalloc.cu` | §9 |
| `latency.cu`, `handoff.cu` | §10 |
| `stage_release.cu` | §11 release forms; `recorded/stage_release.out`, `stage_release_ptxas1351.out` |
| `stress.cu` (+ `stress.cuh`) | §11 whole GEMMs, fenced and built with `-DUNFENCED` |
| `racecheck_release.cu` | §11 racecheck table; `recorded/racecheck_release.out` (2026.1.0), `racecheck_release_san2026.4.out` |
| `cluster.cu`, `cluster_copy.cu`, `cluster_memory.cu` | §12 |
| `launch_cost.cu`, `clc.cu` | §13 |
| `sustained.cu`, `gemm_power.cu` | §2 held rows; §14 clock tables |
| `../examples/gemm.cu`, `../examples/w4a16_gemm.cu` | §14; `recorded/gemm.out`, `w4a16_gemm.out` |
| `format_error.py` | `quantization.md` §1, rounding error by format (needs torch) |
| `release_audit.py` | no measurement: the static check of `validation.md` §2 |

`recorded/` holds each probe's RTX 5090 output; `ncu_gemm.out` and `ncu_clock.out` (§15) carry their commands in their
headers. A second run of every probe on both boards gave identical output where nothing is timed and timings within 2 %;
the boards differ by 4–6 % in bursts of 4-cycle kinds. The outputs of the examples, `stress.cu`, `gemm_power.cu`,
`regalloc.cu` and `racecheck_release.cu` are from the kernels as shipped, which end with `__barrier_sync(0)` (§11); the
rows above quote runs of the same kernels ending with `__syncthreads()`, and the two agree within 1.5 % in every timing.
