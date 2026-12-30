---
name: sm120-hardware
description: >-
  Limits, hardware contracts, instruction notes, data layouts and kernel designs for CUDA kernels on NVIDIA Blackwell
  consumer and workstation GPUs (compute capability 12.x: GeForce RTX 50 and RTX PRO Blackwell on sm_120a, GB10 / DGX
  Spark on sm_121a). Use when writing, porting, reviewing or tuning such a kernel with mma.sync (BF16, FP8, MXFP8,
  NVFP4, INT8, INT4, 2:4 sparse), TMA and mbarriers, shared-memory stages and their release, ldmatrix layouts,
  setmaxnreg and warp roles, named barriers, cluster launch control, PDL or cross-CTA flags; when moving a kernel from
  sm_90 or sm_100 to sm_120; and before claiming a kernel is at the hardware limit.
---

# Blackwell (sm_120 family) kernels: limits, contracts, instruction notes, layouts

sm_120 shares the name Blackwell with sm_100 but not its tensor cores: there is no tensor memory, no `tcgen05` and no
`wgmma`. Every MMA is a warp-level `mma.sync` on registers. It adds block-scaled MMAs, TMA, `setmaxnreg` and cluster
launch control to an Ada-like SM with 100 KB of shared memory. Do not start from an sm_100 kernel, or from its numbers.

Check which GPU you are on (`nvidia-smi --query-gpu=name,compute_cap --format=csv`): §0 lists what differs between the
chips; §1 gives the RTX 5090's limits. Numbers were measured on two RTX 5090s (575 W, driver 595, CUDA 13.2) unless a
sentence names another board or a project: those are reports that were not repeated here (`reference/sources.md`).
Terms: burst = a few milliseconds of launches on an idle board; held = launched back to back for seconds, at the power
limit; 4-cycle and 8-cycle kinds = MMA kinds by their cycles per MMA per SM (§3).

| File | When to read |
|---|---|
| `cases.md` | evidence and incidents behind the contracts (§2) and pitfalls (§5) |
| `reference/measured.md` | every measured number with its conditions and probe |
| `reference/kernel-design.md` | choosing tiles, stages, warp roles, registers, schedule; GEMM, decode, attention, MoE |
| `reference/quantization.md` | FP8, MXFP8, NVFP4, MXFP4, FP6, INT8, INT4: kinds, rates, scale layouts, conversions |
| `reference/transfer.md` | moving a kernel from sm_80/89, sm_90 or sm_100; sm_121; build targets and toolkit versions |
| `reference/validation.md` | correctness and stress tests, SASS checks, benchmarking, ncu metric names, debugging |
| `reference/sources.md` | documents, repositories and reports cited; conflicts between them; gaps and open experiments |
| `examples/` | `gemm.cu`: a checked GEMM for BF16, FP8, MXFP8 and NVFP4; `w4a16_gemm.cu`: BF16 × MXFP4 with dequantization in the loop, tiles cut across CTAs so that no SM idles |
| `scripts/` | `release_audit.py` and `stress.cuh` test your kernel against contract 6; `record.sh` runs the probes behind `measured.md`, to calibrate another board; `with_ptxas.sh` builds a probe with a newer assembler |

## 0. The chips

| | RTX 5090 | RTX 5080 | RTX 5070 Ti / 5070 | RTX PRO 6000 | GB10 (DGX Spark) |
|---|---|---|---|---|---|
| Build target | `sm_120a` (CC 12.0) | `sm_120a` (CC 12.0) | `sm_120a` (CC 12.0) | `sm_120a` (CC 12.0) | `sm_121a` (CC 12.1) |
| SMs, boost clock (MHz) | 170, 2,407 | 84, 2,617 | 70, 2,452 / 48, 2,512 | 188, 2,617 (Max-Q 2,280, Server 2,430) | 48 |
| L2 | 96 MB | 64 MB | 48 MB | 128 MB | 24 MiB reported, ~11 MB effective |
| Memory | 32 GB, 1,792 GB/s | 16 GB, 960 | 16 GB, 896 / 12 GB, 672 | 96 GB, 1,792 (Server 1,597) | unified, 273 GB/s peak, 0.22–0.26 TB/s read |
| Power limit | 575 W | 360 W | 300 / 250 W | 600 W (Max-Q 300) | – |
| Dense FP8, FP32 / FP16 accumulate, TFLOPS | 419 / 838 | 225 / 450 | 176 / 352, 124 / 247 | 1,008 / 1,008 (Server 936) | – |

Rated values are from NVIDIA's RTX Blackwell whitepapers; the GB10 column is what projects report
(`reference/transfer.md` §5). The same on every chip: shared memory (100 KB per SM, 99 KB per CTA), registers and warps
per SM (§1), and the contracts (§2). Other 12.0 boards have as few as 20 SMs: query the SM count, L2 size and memory of
your part.

**GeForce halves plain FP32-accumulating MMAs.** TF32, BF16, FP16 and plain FP8 with FP32 accumulators run at half the
rate of RTX PRO boards per clock per SM; FP4, FP16 accumulators, INT8 and block-scaled FP8 run at full rate on both
(`reference/quantization.md` §1). The best instruction differs by board: §3.

## 1. RTX 5090 limits

| Quantity | RTX 5090 |
|---|---|
| Resources | 170 SMs; per SM 24 CTAs, 48 warps, 65,536 registers, 100 KB shared memory; per CTA 101,376 B shared memory (99 KB, static included; the `a` targets may declare all of it statically, dynamic use above 48 KB needs `cudaFuncAttributeMaxDynamicSharedMemorySize`) |
| Registers | ptxas grants 512 / ceil(warps / 4) per thread, rounded down to a multiple of 8, at most 255: 255 up to 8 warps, 168 up to 12, 128 up to 16 |
| SM clock | 2.88–2.97 GHz in light kernels. A GEMM of 4-cycle MMAs on all SMs pulls it to 2.4–2.5 GHz within a millisecond and to 1.8–2.2 GHz when held for seconds at the 575 W cap; a BF16 GEMM to 2.9 and 2.7 |
| DRAM (GDDR7) | Reads 1.69–1.71 TB/s (95 % of the rated 1.792) with ≥ 16 KB in flight per SM; 8 KB gives 1.65–1.68, 4 KB 1.44. That is 3.4 B per clock per SM at 2.95 GHz |
| L2 | 7.4 TB/s for sets up to ~95 MB, 6.2 at 134 MB, 2.7 at 200 MB. One SM alone ≤ 32 B/clk; with all 170 SMs 14.8 B/clk per SM at 2.93 GHz. The example GEMMs drew at most 5.9 TB/s |
| Shared memory | 128 B per clock per SM, shared by loads, stores and TMA; 16 B/clk when the eight rows of an `ldmatrix` fall in one bank |
| L1 | 20–112 KB, whatever shared memory and carveout leave (§5) |
| MMA | per clock per SM: BF16 256 MAC, FP8 512 (FP32 acc) or 1,024 (block-scaled), NVFP4 2,048, INT8 1,024 (§3) |
| CUDA cores | FFMA, IADD 117 lane operations per clock per SM; IMAD, shifts, logic, `fma.bf16x2` 64; MUFU (exp2, rsqrt), popc, shfl 16; FP64 2 |
| Latency (cycles) | MMA 27–34, `ldmatrix.x4` 44, L1 59, L2 365, DRAM 655, global atomic 425 relaxed / 957 acq_rel |
| Launch | Empty kernel 0.8 µs queued, 0.66 in a graph; next kernel starts 0.77 µs after the last write, 0.51 with PDL |

Dense throughput with all operands in registers, and of the example GEMM (4352 × 5120, operands in L2, BF16 output):

| | BF16 | FP8 plain | FP8 via unit scales | MXFP8 | NVFP4 | INT8 |
|---|---|---|---|---|---|---|
| MMA alone, TFLOPS | 254 | 504 | 973 | 973 | 2,003 | 1,000 |
| `examples/gemm.cu`, TFLOPS | 248 | 491 | 782 | 765 | 1,578 | – |
| … held for seconds at 575 W | 232 | – | 700 | 677 | 1,374 | – |

`examples/w4a16_gemm.cu` (BF16 × MXFP4, K = 4,096): 247 TFLOPS, 97–98 % of the BF16 MMA rate.

**What binds: power.** At the clock the chip really runs, `gemm.cu` is at 91–93 % of the MMA rate with 256 × 128 tiles,
77–88 % with 128 × 128 and 98 % for BF16; the rest of the gap to the first row is the clock. So judge a kernel against
MMA rate × the clock read *inside* it. What remains to be gained is energy, that is bytes moved per FLOP: fewer bytes
raise the clock (`reference/kernel-design.md` §1).

Other boards differ in SMs, clocks, memory and power: rerun `scripts/record.sh` there (outputs in `scripts/recorded/`).

## 2. Hardware contracts

These hold on every chip in §0. Shipped kernels break contract 6 most often.

1. **Barrier lifecycle.** One thread initializes (`init(&bar, n)` on a `cuda::barrier`, or `cuda::ptx::mbarrier_init`),
   adds `cuda::ptx::fence_mbarrier_init(sem_release, scope_cluster)`, and `__syncthreads()` precedes any arrive, wait or
   copy in any warp. Each phase gets exactly its arrivals and bytes, each wait its parity. `cp.async.mbarrier.arrive`
   adds its own arrival to the count unless written `.noinc`: with a barrier already initialized for it, the wait never
   returns. A producer loop that can run zero times (K = 0) needs a consumer that skips its first wait (case 1).
2. **Launch dependency (PDL).** In a PDL-launched kernel every thread calls `cudaGridDependencySynchronize()` before it
   reads anything the predecessor wrote: tensors, scale factors, and scalars such as alpha or a zero point (case 2).
3. **Grid-wide progress.** A wait on another CTA requires that CTA to be resident. A whole-grid barrier needs
   `cudaLaunchCooperativeKernel` and a grid that fits: one large CTA per SM, on boards of 20 to 188 SMs (case 3).
4. **Cluster shared memory.** Stay inside the CTA: write every copy into shared memory with a `.shared::cta`
   destination. Clusters launch and compute correct results, but copies to a neighbor and multicast go through a driver
   routine: for 16 KB, about 130× and 600× the time of loading it from global memory. Naming `.shared::cluster` is
   costly even when the target is the own CTA: ptxas adds a call to that routine and drops `setmaxnreg`, and the first
   launch takes 3.3 GiB of device memory (case 4).
5. **Register pool.** `setmaxnreg` takes 24–256 in steps of 8, is executed by all four warps of a warpgroup, and only
   moves registers the CTA was granted at launch: the sum over all threads must stay within threads × entry registers,
   or `.inc` waits forever (128 × 40 + 256 × 232 = 384 × 168 fits exactly). The kernel must declare
   `__launch_bounds__(threads, 1)`; without a bound ptxas drops the instruction. A warpgroup synchronizes before it
   executes a second `setmaxnreg` (PTX ISA 9.5 §9.7.21.5). Each role keeps its own code path to the exit (case 5).
6. **Async-proxy fences.** Release a TMA-filled stage only after a proxy fence in every reader: loads that read the
   stage may still be in flight when the mbarrier arrive or a named barrier passes, and the next copy then overwrites
   what they read. After the last `ldmatrix` or load from the stage, **every reading thread** executes
   `cuda::ptx::fence_proxy_async(space_shared)` and then arrives itself; initialize the barrier with their number (8
   warps: 256). `__syncwarp()`, a named barrier or one more stage do not replace the fence, and the read-scoped fence of
   CUDA 13.4 counts only if `scripts/release_audit.py` finds no `PENDING` arrive. The same rule covers shared memory
   that a TMA store reads (each writer fences before the barrier that hands it over) and a reused launch-control
   response (case 6).
7. **Named barriers and warp-collectives.** `bar.arrive` counts threads and does not wait, so a side that can run ahead
   may arrive twice in one phase and the CTA hangs later: alternate two IDs by tile parity, or make both sides sync. IDs
   are 1–15 (0 is `__syncthreads()`). `__syncthreads()` is an *aligned* barrier of the whole CTA: every thread has to
   execute that one instruction. Where the roles of a kernel meet at different call sites, as at its exit, use
   `__barrier_sync(0)` (`barrier.sync`, non-aligned). All live lanes named in a warp-collective's mask execute the same
   call (case 7).
8. **State across calls.** Counters, flags and workspaces that outlive a launch are reset on every path or carry a
   generation; tensor maps hold raw pointers, so captured graphs keep old addresses. A tensor map that is edited on the
   device must not be used by a copy still in flight: commit and wait for the issuing thread's bulk copies first, and
   build kernels that replace its address there with CUDA ≥ 13.5 (case 8).
9. **Cross-CTA flags.** Publish with a release store or RMW on `cuda::atomic_ref<T, cuda::thread_scope_device>`; poll
   with relaxed atomic loads, then acquire once. Writers synchronize before one lane releases, readers after one lane
   acquires. Do not poll with plain or `.cg` loads (case 9).
10. **Cluster launch control.** One 16-byte aligned response per request, tracked by an mbarrier with 16 bytes expected;
    after a request came back "not canceled", that CTA issues no further one (undefined otherwise, PTX ISA 9.5
    §9.7.15.18). Fence the response slot as in contract 6 before reusing it (case 10).

## 3. Instruction notes (CUDA C++ first)

- **TMA.** `cuda::memcpy_async(dst, src, cuda::aligned_size_t<16>(n), bar)`, `cuda::ptx::cp_async_bulk(space_shared,
  space_global, …)` and `cp_async_bulk_tensor(space_shared, space_global, …)` compile to native `.shared::cta` copies
  (CUDA 13.2; PTX ≥ 8.6). The deprecated `cuda::device::experimental::cp_async_bulk_tensor_*_global_to_shared` and
  `space_cluster` do not (contract 4; the check: `reference/validation.md` §2). Arm the barrier once per stage for the
  bytes of all its copies. One issuing thread per SM saturates DRAM even with 1 KB copies (1.69 TB/s), but handing over
  every 1 KB copy separately to a consumer limited it to 1.20.
- **Scattered rows.** `cuda::ptx::cp_async_bulk_tensor_tile_gather4` loads four arbitrary rows of a 2-D map (box one row
  high) in one copy: 1.53 TB/s for 128-byte rows, vs 0.59 with a bulk copy per row (`reference/measured.md` §3).
- **MMA cost, every kind** (`reference/measured.md` §6, `scripts/mma_kinds.cu`; the RTX PRO column is computed from
  NVIDIA's rated rates, its FP8 and FP16 rows measured in CUTLASS #3732). Shapes are m16n8, K-major rows of 32 bytes for
  A and B. One warp alone reaches a quarter of the rate; four nearly saturate the SM, eight do.

  | Kind | K | Cycles per MMA per SM, GeForce | RTX PRO | Latency |
  |---|---|---|---|---|
  | `f16`, `bf16`, FP32 acc | 16 | 8 | 4 | 34 |
  | `f16`, FP16 acc | 16 | 4 | 4 | 29 |
  | `tf32` | 8 | 8 | 4 | 34 |
  | `e4m3` / `e5m2` / `kind::f8f6f4`, FP32 acc | 32 | **8** | 4 | 34 |
  | `e4m3`, FP16 acc | 32 | 4 | 4 | 29 |
  | `kind::mxf8f6f4`, at least one FP8 operand | 32 | **4** | 4 | 29 |
  | `kind::mxf8f6f4`, FP6 or FP4 on both sides | 32 | 8 | – | 34 |
  | `kind::mxf4` (2X), `kind::mxf4nvf4` (4X) | 64 | 4 | 4 | 29 |
  | `s8` | 32 | 4 | 4 | 27 |
  | `u4` / `s4` (emulated, two IMMAs), `f64` (minimal hardware) | 64 | 16 (u4) | – | 137 |

  On GeForce run plain FP8 through `kind::mxf8f6f4` with every scale byte 0x7F (2⁰): the result is bitwise identical and
  the MMA twice as fast (also CUTLASS #3732, FlashInfer #5963). On RTX PRO the plain form is as fast or ~1 % faster
  (CUTLASS #3732).
- **INT4 and 2:4 sparse** (`reference/quantization.md` §7). The `u4` / `s4` MMA is emulated (349–512 MAC per clock).
  With CUDA ≥ 13.4, `ldmatrix … .s8.s4` expands packed signed 4-bit values to INT8 while it loads, and the `s8` MMA then
  computes INT4 × INT4 or INT4 × INT8 exactly at the INT8 rate. `mma.sp::ordered_metadata` takes twice the K of the
  dense MMA at its cycles and latency (timed, values not checked).
- **Shared-memory loads.** `ldmatrix.x4` on conflict-free rows feeds 128 B/clk; x2 and `LDS.128` / `LDS.64` match it
  with eight warps, x1 and `LDS.32` stop at 64. A 4-cycle MMA is fed within 3 % of its rate by warp tiles of 32 × 32 or
  larger with 8 warps, or of 16 × 16 with 16 warps.
- **`setmaxnreg`** (`cuda::ptx::setmaxnreg_dec(n32_t<40>{})`, `setmaxnreg_inc(n32_t<232>{})`): the usual split is 8
  consumer warps at 232 and a producer warpgroup at 40. It turned 1,806 cycles per iteration with spills into 834
  without.
- **Work beside the MMA.** MUFU.EX2 does 16 lane operations per clock per SM (half a warp instruction) and overlaps a
  full-rate MMA stream freely (×1.00–1.01). FFMA at full rate does not overlap at all: the two times add up.
  Dequantizing 4-bit weights inside a BF16 MMA loop costs up to 7 % by bit operations, ≤ 2 % with the native scaled
  `cvt`; beside 4-cycle MMAs 33 % and 3 % (`reference/quantization.md` §5).
- **Named barriers vs mbarriers.** A handoff inside a CTA took 71–79 cycles by named barrier and 195–226 by mbarrier.
  Use mbarriers where the async proxy completes something, named barriers elsewhere. A TMA ring slot costs at least ~232
  cycles, 366 with 4 KB read from it, so give a stage ≥ 1,000 cycles of MMA work.
- **Tile scheduling.** `cuda::ptx::clusterlaunchcontrol_try_cancel` works; its first answer takes ~440 cycles. Static
  round robin is cheapest for equal tiles (15.3 µs for 3,400 tiles, vs 17.5 with CLC and 19.3 with one CTA per tile);
  for uneven ones use CLC, which unlike one CTA per tile can load the next tile early (`reference/measured.md` §13).
- **Missing or emulated.** `redux.sync` has no FP32 form (use shuffles, or integer reduxes on order-preserving keys); no
  `tile::scatter4`; `.tile::gather4` only to `.shared::cta`; FP64 at 1/64 rate; no INT4 MMA of its own (above). Packed
  two-wide FP32 (`fma.f32x2`, `add.f32x2`: `FFMA2` on sm_100) assembles, but ptxas splits it into scalar instructions:
  80–100 FP32 operations per clock vs 117 for plain FFMA.

## 4. Layouts

Checked on an RTX 5090: fragments and scale selectors against a host model (`scripts/mma_kinds.cu`,
`reference/measured.md` §6), stage rows by their feed rate (`scripts/smem_feed.cu`, `reference/measured.md` §5).

- **Operand fragments** (`m16n8`, every kind, 32-bit words of a K-major row; lane = 4 g + t):

  | Register | Holds |
  |---|---|
  | A, r = 0..3 | row g + 8 (r & 1), word t + 4 (r >> 1) |
  | B, r = 0..1 | column g, word t + 4 r |
  | D, FP32, i = 0..3 | row g + 8 (i >> 1), column 2 t + (i & 1) |

- **Scale selectors** of block-scaled kinds, `scale_a, {byte, thread}, scale_b, {byte, thread}`: A's scales come from
  the lanes with t >> 1 = thread (0 or 1), for row g + 8 (t & 1); B's from the lanes with t = thread (0–3), for column
  g; the 1, 2 or 4 bytes from `byte` on scale the K blocks in order. One register can thus serve two row tiles of A or
  four column tiles of B (operand syntax: `reference/quantization.md` §3).
- **Stage rows.** Eight consecutive rows of an `ldmatrix` must hit different banks. 128-byte rows need the 128B swizzle
  (16-byte chunk XOR row % 8), 64-byte rows the 64B one (chunk XOR (row >> 1) & 3), 32-byte rows the 32B one (chunk XOR
  (row >> 2) & 1), or a pad of 16 bytes per row. Linear 128-byte rows run at one eighth of the port.
- **Block scales in a stage.** Load them with plain shared loads so that each lane finds its rows' words together, in
  the same stage as the operands. Reading them per lane from global memory cost NVFP4 1.39× (1,114 vs 1,550 TFLOPS). The
  block used by CUTLASS and `examples/gemm.cu`: 128 rows, entry [row % 32][row / 32].
- **Low-bit operands.** `kind::f8f6f4` and `mxf8f6f4` take one value per byte: FP4 in bits 5:2, FP6 in bits 5:0.
  `ldmatrix.m8n16…b8x16.b4x16_p64` puts FP4 in bits 3:0, so shift left by 2 (CUTLASS `mma_traits_sm120.hpp:211-236`).
  `mxf4` and `mxf4nvf4` take FP4 packed two per byte.
- **Epilogue.** The example stores straight from the accumulator registers (8 bytes per thread and store); BF16 and FP32
  output differ by ~1 %. Through shared memory: `stmatrix`, then contract 6, then the TMA store.

## 5. Pitfalls

- **Numbers from the Tuning Guide and from sm_100.** The Blackwell Tuning Guide gives 128 KB of shared memory and 32
  CTAs per SM for compute capability 12.0; the device reports 100 KB and 24. Stage counts sized for that, or for the 227
  KB of sm_100, fail at launch with "invalid argument"; check every launch.
- **Merged roles.** When producer and consumer code share instructions after `setmaxnreg`, ptxas fits them to the
  smaller budget: the example GEMM went from 0.65 to 8.1 ms with 1.4–4.8 KB of spills. Give each role its own path,
  compute the loop's tile and step after the split, and require `0 bytes spill stores` without warning C7506 or C7508
  from `-Xptxas -v` (`reference/validation.md` §2).
- **Moves in the inner loop.** Operands taken from the words of a 128-bit load made ptxas copy every fragment: 148 `MOV`
  per 64 MMAs, 2 % slower. Build each word once (`reference/quantization.md` §5) and count `MOV` in the loop.
- **Carveout.** A kernel with 7–32 KB of shared memory per CTA gets only 20 KB of L1 by default. With
  `cudaFuncAttributePreferredSharedMemoryCarveout` at 0 % it keeps 56–112 KB. Above 64 KB of shared memory L1 is 20 KB
  regardless.
- **Waves.** One CTA beyond the resident count costs a whole wave: 512 equal tiles on 170 SMs took 0.367 ms whole and
  0.279 cut across CTAs, and a kernel with a fixed grid of 128 CTAs, best on 188 SMs, was 1.38× slower than its rival on
  36 (case 11). Size grids, split-K factors and tile swizzles from the queried SM count and L2
  (`reference/kernel-design.md` §5).
- **Weights larger than L2.** Walk tiles so that neighboring CTAs share the larger operand: raster order gained up to
  23 % on an RTX PRO 5000 and 3.3× on GB10. Which order wins depends on which operand fits L2
  (`reference/kernel-design.md` §5).
- **64-byte TMA rows** without L2 promotion become one DRAM request each: 0.85 vs 1.19 TB/s (FlashInfer
  `cudnn_frost/README.md:1013-1021`). Set `CU_TENSOR_MAP_L2_PROMOTION_L2_128B`.
- **Power.** The clock falls as soon as a low-precision kernel starts and further over seconds (§1). Two RTX 5090s side
  by side differed by 3–7 % in bursts and 10 % held on the same binary. Compare variants in one process, alternating, on
  one board, and record the clock inside the kernel.
- **Capability tests.** `cc >= 100` admits 12.0 to sm_100 code; `major == 12` admits 12.1 to `sm_120a` binaries; ROCm
  also reports (12, 0). Test the exact pair (`reference/transfer.md` §6).
- **K = 0 and empty groups** hang CUTLASS 4.8–4.9 sm_120 GEMMs (case 1).
- **Toolchain**: build with `-gencode arch=compute_120a,code=sm_120a` (`compute_120f` for one binary on 12.0 and 12.1;
  an `sm_120a` binary does not load on sm_121) and CUDA ≥ 13.2 Update 2, better ≥ 13.4: older compilers could leave
  stale registers after nested thread divergence or misorder a TMA load and its flush. Plain `sm_120` lacks block-scaled
  MMA and `setmaxnreg`, and libraries built for it compile fallbacks without telling you; `-arch=sm_120a` also embeds
  such an image, which rejects those instructions (`reference/transfer.md` §6).

## 6. Testing synchronization

A quiet GPU hides the stage race of contract 6: published kernels passed their unit tests and failed 5–9 % of replays
beside a second stream, and four of the six example kernels never failed without their fence (case 6). Use all of these,
in this order (`reference/validation.md` §2, §3):

1. **Static:** `python3 scripts/release_audit.py <object or program>` lists every arrive that can pass an unfinished
   shared load. It must report no `PENDING`.
2. **racecheck of CUDA ≥ 13.5**, on a debug build that fills the stages with plain bulk copies instead of tensor copies
   (`-DRACECHECK` in the examples): a clean report counts only if the same build with the fence removed is reported.
3. **synccheck**, on the same debug build: no "Divergent thread(s) in block" (contract 7) and no "Missing wait"
   (contract 1).
4. **Stress** (`scripts/stress.cuh`): replay the kernel in a CUDA graph, thousands of times, bitwise against a quiet
   reference, while a second stream copies memory and loads shared memory on other SMs. A clean run is no proof.
5. **Perturb** one warp role or CTA class with delays sized to reverse the handoff, under a timeout, and count that both
   orders occurred.

## 7. Is the kernel at its limit?

Take `clock64` and the global timer in the kernel, then compare its cycles with, in this order: MMA count × cycles per
MMA (§3); operand bytes ÷ L2 or DRAM rate (§1, in time); shared-memory bytes ÷ 128 B/clk; exponentials ÷ 16 lane
operations per clock. Above 90 % of the first, only fewer bytes and instructions per FLOP help, through the clock. Below
it, run the same kernel on 10–40 SMs: if the share per clock rises, delivery is the limit, not the inner loop
(`scripts/gemm_power.cu`). ncu's "percent of peak" for block-scaled FP8 is wrong on GeForce (172–186 %):
`reference/validation.md` §5.
