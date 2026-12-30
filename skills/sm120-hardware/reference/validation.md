# Validating, benchmarking and debugging sm_120 kernels

When to read: before trusting a kernel's results or its timing, and when it hangs, crashes or returns wrong values. §1
tests values, §2 reads the binary, §3 stresses synchronization, §4 covers timing and §5 Nsight Compute on this chip, §6
debugging, §7 is the list to pass before a kernel ships. Numbers without a source were measured on an RTX 5090
(`measured.md`); a statement with a project named is that project's report and was not repeated here (`sources.md` §2).
General method (graph replay, overlap tests, reading reports) is in the `kernel-profiling` skill, where you have it.

## 1. Values, on a quiet GPU

- **Dense random data of both signs,** and scale bytes that differ from block to block and cover the range real
  checkpoints use (MXFP4 scale bytes sit at 100–130, FlashInfer #6317). Test data of ±0.5 with 1 % nonzeros reported
  "bit-exact" for a tile size that was 8–28 % off on dense data (FlashInfer `sm120_swapab/VENDOR.md:50-67`).
- **Reference:** decode the operands on the host and multiply in float64. Judge |error| ÷ Σ|a·b| per element. In a
  correct kernel the largest ratio grows with K, since every MMA rounds into the FP32 sum: BF16 3 × 10⁻⁷ at K = 1,024,
  10⁻⁶ at 16,384, 2 × 10⁻⁶ at 65,536; block-scaled kinds less, unit-scaled FP8 nothing (`measured.md` §14). Accept 10⁻⁶
  × max(1, √(K / 1024)), and for BF16 output that beyond half a unit in the last place. Round wherever the kernel is
  defined to round (`quantization.md` §6).
- **One exact test for the weights:** with A = identity the output must equal the decoded B. The tolerance cannot see a
  wrong weight in a block whose scale is a millionth of the largest.
- **Count wrong elements and take the maximum.** An aggregate cosine stayed at 0.99999 while the rows of whole experts
  were lost (FlashInfer #6317). Matching NaN or infinity is not a pass.
- **Fill the output with NaN before every run** and keep guard rows around it. Launches that fail and tiles that are
  never written otherwise show the previous, correct result (FlashInfer #7421); a misaligned TMA store wrote outside its
  output (FlashInfer #7182).
- **Do not trust one library as the reference on sm_120:**

  | Library call | What it did |
  |---|---|
  | `F.linear` in BF16 with a large bias, PyTorch 2.14 + cuBLASLt 13 | errors of 4–5.5, correlation 0.10–0.28 with the true product; `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False` reduces them to 1.0 (PyTorch #207005, open) |
  | `torch.mm`, BF16 in and FP32 out, RTX PRO 6000 | other bits for the same row depending on the number of rows; bitwise tests against it pass on one board and fail on another (vLLM #75486) |
  | cuDNN grouped NVFP4 GEMM | 21–50 % off the dequantized reference (FlashInfer `cudnn_frost/README.md:667-670`) |
  | cuBLAS 13.3 Update 1 on 12.x: M or N = 1, transposed, the other dimension > 3,145,680, beta ≠ 0 | may be wrong (CUDA release notes, CUB-10445); gone from 13.4 on |
  | cuBLAS 13.0 Update 2 to 13.3 Update 1 on 12.x | may read alpha and beta on the device before the launch dependency is waited for (contract 2; CUB-10409); batched GEMM with a small shared operand reads beyond it, results unaffected, rarely an illegal access (6040940) (CUDA release notes); both gone from 13.4 on |
  | `cublasLtMatmul` of CUDA 13.5: FP16 or BF16 in, FP32 out, beta ≠ 0 in place, M or N = 1 | may be wrong; fixed in 13.5 Update 1 (CUDA release notes, CUB-10887) |

- **Shapes:** one tile; tiles = SMs, SMs + 1, and fewer than half the SMs; partial last tiles in M and N; K of one
  stage, of one stage more than the ring holds, not a multiple of the scale block; K = 0 and an empty group (case 1);
  row strides that are not multiples of 16 bytes; pointers offset by 8 bytes, which must be rejected
  (FlashInfer #10785).
- **Repeat.** The same input must give the same bits, twice in one process and in a new one. Exceptions, to be
  documented for the kernel: atomic or first-come reductions (FlashInfer #7405) and tuners that may pick another split
  of K (FlashInfer #7819).

## 2. The binary

Run these on the object or executable. They take seconds and find what tests miss.

| Question | Command | Expect |
|---|---|---|
| Every stage release fenced? | `python3 scripts/release_audit.py FILE` | no `PENDING` (§3) |
| Register pool used? | `cuobjdump -sass FILE \| grep USETMAXREG` | one `DEALLOC` and one `TRY_ALLOC` per kernel; `SETMAXNREG` is Hopper's name |
| Barriers used as defined? | `compute-sanitizer --tool synccheck ./program`, one small launch | 0 errors: no "Divergent thread(s) in block" (contract 7), no "Missing wait" (contract 1) |
| Spills? | build with `-Xptxas -v 2>&1 \| grep -E '[1-9][0-9]* bytes spill\|C750[68]'` | nothing (clean kernels print `0 bytes spill stores`) |
| Copies native? | `cuobjdump -elf FILE \| grep __cuda_syscall_cp_async_bulk` | nothing (contract 4) |
| Right target? | `cuobjdump --list-elf FILE` | `….sm_120a.cubin` or `sm_120f`, and `sm_121a` if you ship to GB10 |
| Which MMA? | `cuobjdump -sass FILE \| grep -oE '[A-Z]+MMA[.A-Z0-9]*' \| sort \| uniq -c` | the table below |

| PTX kind | SASS | Cycles per SM on GeForce |
|---|---|---|
| `bf16`; `f16`; `f16` with FP16 acc | `HMMA.16816.F32.BF16`; `HMMA.16816.F32`; `HMMA.16816.F16` | 8; 8; 4 |
| `e4m3`; with FP16 acc | `QMMA.16832.F32.E4M3.E4M3`; `QMMA.16832.F16…` | **8**; 4 |
| `kind::mxf8f6f4`, block-scaled | `QMMA.SF.16832.F32.E4M3.E4M3.E8`, or `….E2M1.E8` and so on | 4 with an FP8 operand |
| `kind::mxf4` 2X; `kind::mxf4nvf4` 4X | `OMMA.SF.16864.F32.E2M1.E2M1.E8`; `….UE4M3.4X` | 4 |
| `s8`; `u4` | `IMMA.16832.S8.S8`; two `IMMA.16832.U8.U8` | 4; 16 |
| `mma.sp` of any kind | the dense name with `.SP`: `HMMA.SP.16832.F32.BF16`, `QMMA.SF.SP.16864…`, `OMMA.SF.SP.168128…`, `IMMA.SP.16864.S8.S8` | as the dense kind |

`.SF` marks the block-scaled forms. An FP8 kernel for GeForce that shows `QMMA.16832.F32` without `.SF` runs at half
speed; a "quantized" kernel that shows `HMMA` is an emulation.

**The audit** follows load scoreboards and fences through the control flow and reports, for each mbarrier arrive a
shared load can reach:

- `PENDING`: a load may be in flight and nothing fences it. Wrong, unless the *producer* fences after its wait for the
  empty stage, which the script cannot see.
- `unfenced`: this compilation waits for the loads, PTX does not promise it. Recheck after every rebuild, or add the
  fence.
- `fenced`: correct (listed with `--all`).

It checks neither the direction shared memory → TMA store (contract 6, writers) nor cross-CTA flags: read those paths by
hand. FlashInfer checks synchronization in the PTX text of two kernels, in host tests without a GPU: the arrive of every
lane, the PDL wait before the first store and the `cp.async` drain (FlashInfer #8081,
`tests/gemm/test_mm_bf16_warp_splitk_sync.py`), and a `membar.gl` before a grid barrier's arrival (FlashInfer #7654,
`tests/moe/test_b12x_w4a16_grid_barrier.py`). Neither asserts a proxy fence.

## 3. Synchronization under stress

**Recipe.** `scripts/stress.cuh` does this for any kernel, `scripts/stress.cu` applies it to the examples (1 s per row):

```cpp
#include "stress.cuh"   // before the kernel, so that -DUNFENCED can remove its fence_proxy_async_smem()
stress("my kernel", out, words, 1.0, [&](cudaStream_t s) { kernel<<<grid, threads, smem, s>>>(…); });
```

1. Run once alone and keep the output as the reference: the comparison is bitwise.
2. Capture a CUDA graph of four rounds of: fill the output with a canary, run the kernel, compare on the GPU, count.
3. Replay it thousands of times while a second stream copies 256 MB and runs a kernel on half of the SMs that loads
   shared memory from every warp. Create both streams with `cudaStreamNonBlocking`: the default stream waits for
   ordinary streams, and nothing overlaps.
4. Launch every kernel once before that. The first launch loads the kernel and synchronizes the context.
5. **Positive control:** build with the fence removed and see the harness catch it. If your kernel passes even so, prove
   the harness with the NVFP4 128 × 128 example.

What it found, wrong replays of 7–14 thousand (`recorded/stress.out`):

| Example kernel, tile | No fence, quiet | No fence, second stream | Fenced, both | Audit and racecheck without the fence |
|---|---|---|---|---|
| NVFP4, 128 × 128 | 722 | 108 | 0 | both report it |
| BF16, 128 × 128 | 1 | 47 | 0 | both |
| MXFP8, 128 × 128; MXFP8 and NVFP4, 256 × 128; BF16 × MXFP4, 128 × 128 | **0** | **0** | 0 | **both** |

- **A clean stress run does not clear a kernel.** Four of the six unfenced kernels never failed, in three runs on two
  boards. The missing fence is the same in all six; whether the refill overtakes a load depends on tile, type, clock and
  neighbors. Audit first, racecheck second, stress third.
- **racecheck** finds the missing fence since `compute-sanitizer` 2026.4 (CUDA 13.5; Compute Sanitizer documentation,
  reproduced here). The check is `--racecheck-fence-proxy-async`, on by default; it needs `--check-bulk-copy yes`, also
  the default. The manual names it for Hopper; it works on 12.0. NVIDIA's archive of the sanitizer runs beside an older
  toolkit and on its binaries. Three steps:
  1. Debug build: replace every tensor copy by a plain bulk copy of the same bytes to the same place. Values become
     wrong; accesses and their order stay. `tensor_g2s` in `scripts/micro.cuh` does it with `-DRACECHECK`.
  2. `compute-sanitizer --tool racecheck ./program`, one launch of a few tiles and a few laps of the ring: 0 hazards.
     The six examples take 3 s together.
  3. The same build with `-DUNFENCED`: it must now report hazards (6–10 in each example), or step 2 proved nothing. The
     report gives the offsets of the copy and of the loads; `--racecheck-report hazard` also names the "missing
     fence.proxy.async.shared", in 3 minutes instead of 3 seconds.
- **What racecheck gets wrong** (`measured.md` §11): it sees nothing in a kernel with tensor copies, not even a release
  *before* the loads, with or without `--check-tensor-ops yes`; versions before 2026.4 report 0 without the fence for
  plain copies too; one arrive per warp after `__syncwarp()` is reported in spite of the fence, so let every reader
  arrive (TensorRT-LLM reports that form clean for one of its kernels, TensorRT-LLM #24526: `sources.md` §3); the
  read-scoped fence passes although ptxas 13.4–13.5 can leave loads uncovered, so the audit remains necessary.
- **synccheck**, on the same debug build, any version: it reports a `__syncthreads()` that different warp roles reach at
  different call sites ("Divergent thread(s) in block": 192–288 reports for the examples of this skill when they end
  with `__syncthreads()` instead of `__barrier_sync(0)`) and a second arrival in one phase ("Missing wait",
  FlashInfer #10115). Nothing else in this list sees the first: such kernels ran correctly through audit, racecheck and
  stress.
- Wrong values equal those of the next lap of the ring at the same place. To see that, make every word encode its tile,
  stage and position (`scripts/stage_release.cu`).
- **Perturb.** Spin 8k–20k cycles in one role (producer, one consumer warp, the epilogue warp), then longer in whole
  CTAs, under a timeout. A delay tests a handoff only if it reverses the order of the two sides: between the CTAs that
  share a cut tile it took 0.4–1 million cycles (`examples/w4a16_gemm.cu`, `-DPERTURB`). Count which side came last and
  require both. For an elected arrive or store delay *the other lanes* with `nanosleep`, so that lane 0 runs ahead: 50
  µs made one latent race fail in 9 of 9 runs; 50 µs in one warp made another fail in 10 of 10 (FlashInfer #10239).
- **PDL.** Put a producer in front that triggers its dependents, spins, and only then writes the scalar or tensor your
  kernel reads (FlashInfer #6322 `tests/utils/test_helpers/pdl.py`: 5 × 10⁷ cycles).
- **Hangs.** Tens of thousands of iterations, on the board with the fewest SMs you support, under `timeout -s KILL`: a
  process waiting for a hung kernel ignores SIGTERM (FlashInfer #4732).
- **memcheck.** `--tool memcheck --check-tensor-ops yes` names the copy whose tensor map extends past its allocation;
  without the option it passes in silence. The option exists from `compute-sanitizer` 2026.2.0 (CUDA 13.3) on and is in
  no manual. Up to CUDA 13.4 memcheck reports false reads out of bounds for `cp.async` with fewer source than
  destination bytes, also inside cuBLAS (CUDA release notes, 6196059).

`cases.md` §12 shows which method found which bug.

## 4. Benchmarking

- **The clock is part of the result.** The same kernel runs at 2.9 GHz for its first millisecond, 2.4–2.5 in a burst and
  2.0–2.2 when held (`SKILL.md` §1), so a clock taken before or after the kernel is 20–60 % too high. Read it inside the
  kernel, MHz = 1000 × Δ`clock64` ÷ Δ`%globaltimer` (ns), or with a one-warp monitor on a spare SM
  (`scripts/gemm_power.cu`). Report cycles, time and clock, for bursts and held.
- **CUDA events move in steps of 2.05 µs**: put ten or more launches between two of them.
- **Decide on held time** for anything that will run back to back. Fewer cycles can lose: `kernel-design.md` §1.
- **Compare in one process, alternating.** Two sessions at 1,335 and 1,710 MHz made most of one reported gain
  (FlashInfer #10174). Between one RTX PRO 6000 held at 300 W and another at its default 600 W the comparison of two
  kernels reversed for M = 48–128 (FlashInfer #9464; two cards and toolchains, the cause was not isolated): give the
  limit with every number.
- **Two boards.** The same binary differed by 3–7 % in bursts and 9–10 % held between two RTX 5090s in one machine.
- **Buffer placement** in DRAM moved the same schedule by up to 10 % (FlashInfer
  `experimental/sm12x_mega_gate/README.md:86-88`): take medians over several allocations.
- **L2 is 96 MB on an RTX 5090,** larger than many layers. A decode benchmark that replays one weight matrix times L2,
  not DRAM. Rotate over copies that together exceed L2, or read another buffer in between.
- **Waves.** Time shapes on both sides of a wave boundary, and on the smallest board you support, or on fewer SMs of a
  large one (grid = tiles = n).
- **Baselines.** Take the best of several backends, and check which kernel ran:

  | Library | Trap |
  |---|---|
  | cuBLAS, BF16, N = 96, M = 2–4 | 31.4 µs vs 3.2–3.6 for M = 5–16 and 5.0 for M = 1: a slow WMMA kernel was chosen (PyTorch #207130, open, RTX PRO 6000) |
  | cuBLASLt, BF16, M = 1, GB10 | the first heuristic answer read weights at ~70 % of the bandwidth for 21 of 52 shapes, the second or third at ~100 % (TensorRT-LLM #20059, open) |
  | cuDNN ≥ 9.24, BF16 × FP4 | sm_80 plans ranked above native ones: 6,171 vs 1,327 µs (FlashInfer #10322) |
  | Triton `tl.dot_scaled` | BF16 emulation unless all conditions of `quantization.md` §8 hold |

- **Which path did the library take?** Three ways: profile it and see which tensor counter moves (§5: `src_fp4` or
  `src_bf16`); read the opcode of its kernel (§2) from the cubin or with cuda-gdb; for Triton set `TRITON_KERNEL_DUMP=1`
  and search the PTX for `block_scale`.

## 5. Nsight Compute on the RTX 5090

Usage in general: the `kernel-profiling` skill. Different here (ncu 2026.1, RTX 5090):

| Metric | Meaning |
|---|---|
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off` | BF16 FLOP, `.sum`; share of peak `.sum.pct_of_peak_sustained_elapsed` |
| `sm__ops_path_tensor_src_fp8_dst_fp32_sparsity_off` | FP8, block-scaled FP8 included |
| `sm__ops_path_tensor_src_fp4_dst_fp32_sparsity_off` | MXFP4 and NVFP4 |
| `sm__inst_executed_pipe_tensor_subpipe_hmma.avg.pct_of_peak_sustained_elapsed` | all of these MMAs; 100 % is one per 4 cycles and SM |
| `sm__ops_path_tensor_op_imma_src_int8_sparsity_off` | INT8 (listed by `ncu --query-metrics`; not profiled for this skill) |
| `dram__bytes_op_read.sum`, `dram__bytes_op_write.sum` | DRAM bytes; `dram__bytes_read.sum` does not exist here |

- **FLOP counts are exact** (2 M N K), so they also tell whether a kernel computes padding or empty tiles.
- **Percentages of peak are not comparable between kinds.** ncu takes the halved GeForce rate of plain FP8 as the peak:
  block-scaled FP8 shows 172–186 %. Use the subpipe metric: 8-cycle kinds end at 50 %, 4-cycle kinds at 100 %.
- **Do not take times from ncu.** It locks the clock, by default (`--clock-control boost`) at ~2,450 MHz, with `base` at
  ~2,000. Kernels of 4-cycle MMAs fall below either: to 2,080–2,190 and 1,840–1,880 MHz (`recorded/ncu_clock.out`).
  Shares per cycle agree with the unprofiled kernel within 1–3 points, except NVFP4 with 128 × 128 tiles (10).
- **Template instances count as one kernel** by default: with `--filter-mode per-launch-config` some were never
  profiled. Add `--kernel-name-base demangled --kernel-name 'regex:gemm<13, 256'`.
- `sm__cycles_active.min` vs `.max` shows idle SMs of a last wave.

## 6. Debugging

| Symptom | Look first at |
|---|---|
| Hangs at the first launch, GPU at 100 % | `setmaxnreg.inc` beyond the pool (contract 5); arrival counts, `cp.async.mbarrier.arrive` without `.noinc`, K = 0 (contract 1) |
| Hangs after many iterations or only on a small board | `bar.arrive` twice in a phase (7); a waiting thread that no count includes (1); CTAs that wait for CTAs without a cooperative launch (3) |
| Hangs after a reload or restart | stale pointers or counters in captured graphs (8) |
| A few wrong tiles, others at every run, mostly under load | stage release without a fence (6): run the audit; tensor map edited in flight (8) |
| The old value of a scalar or a tensor | read before the launch dependency was waited for (2) |
| The same wrong pattern every run | scale layout or selector; swizzle of reader and copy differ (`SKILL.md` §4); FP4 not shifted into bits 5:2 |
| Output unchanged or NaN-filled | launch failed ("invalid argument": > 101,376 B, or > 49,152 B without the opt-in attribute), or a library's status was dropped (`cases.md` §11) |
| Illegal memory access, now and then | a map whose address the kernel replaces, built before CUDA 13.5 (8); a tensor map longer than its allocation (`memcheck --check-tensor-ops yes`) |
| ptxas crashes in a debug build | `stmatrix` with `-g` before 13.5 (CUDA release notes): use `-lineinfo` |
| Illegal instruction | ptxas before 13.4 and `cp.async` with an L2 cache hint (CUDA release notes on sm_90, FlashInfer #10402 on 12.0: use plain `cp.async`); PDL on the host only (2); on GB10 `.shared::cluster` without a cluster (`transfer.md` §5) |
| "no kernel image" | target: `sm_120a` on 12.1, or a compute_120 image only |
| FP8 at half the expected rate | plain `e4m3` MMA on GeForce (§2) |
| 5–12 × slower than planned | merged warp roles and spills (contract 5, `SKILL.md` §5) |
| 3.3 GiB more memory in use | a `.shared::cluster` destination (4) |
| Slower after the first milliseconds | power: `SKILL.md` §1 |
| Wrong tiles always on one SM | a defective board: record `%smid` of each wrong tile and run on another (vLLM #75335) |
| Wrong values that move with unrelated edits, toolkit before 13.2 Update 2 | nested thread divergence left stale registers (CUDA release notes, 6111901): rebuild with a newer toolkit before hunting |
| synccheck: "Divergent thread(s) in block" | a `__syncthreads()` that roles reach at different call sites: `__barrier_sync(0)` (contract 7) |

**Where does it hang?** A GPU core dump shows every waiting warp and its source line. Tested with CUDA 13.2 on a kernel
that waits for a phase nobody completes (commands and flags: CUDA-GDB manual):

```bash
nvcc -lineinfo …                                                   # source lines in the dump
export CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1 CUDA_COREDUMP_PIPE=$PWD/pipe
export CUDA_COREDUMP_FILE=$PWD/core.gpu CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_local_memory
timeout -s KILL 600 ./program &
echo dump > pipe                                                   # when it hangs; ends the process
cuda-gdb -batch -ex "target cudacore core.gpu" -ex "info cuda warps" -ex "cuda warp 1" -ex bt -ex "info cuda barriers" ./program
```

- For exceptions set `CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1` instead: the dump names the thread and the line of a
  misaligned store, where the program itself only reports an error at the next synchronization.
- `info cuda barriers` names a wait at `__syncthreads()` ("blocked on a Block Barrier"); a poll of an mbarrier shows as
  a running loop with its source line. `CUDA_ENABLE_LIGHTWEIGHT_COREDUMP`, still found in older advice, was removed in
  CUDA 13.0 (CUDA-GDB manual).
- Warps parked at an mbarrier are the symptom. Look for the role that is *not* waiting, or that waits for an earlier
  stage.
- **Clean up.** After either dump the board stayed at 2,947 MHz and 130 W with "100 %" utilization and no process, until
  the next CUDA program had run. Run a short one before measuring or leaving.
- `CUDA_LAUNCH_BLOCKING=1` hides PDL and stream races: if it cures a bug, suspect contracts 2, 6 and 8.
- Bisect with controls: K of one stage (no reuse of stages), one tile, no PDL, one SM. A bug that needs more stages than
  the ring holds is a release bug.

## 7. Before a kernel ships

1. All shapes of §1 pass, bitwise repeatable, with canaries, against a float64 reference.
2. §2: audit clean, synccheck clean, `USETMAXREG` present, no spills, no driver call, the intended opcode for each
   board; built with CUDA 13.2 Update 2 or newer.
3. §3: racecheck clean on the debug build, and not clean once its fence is removed; 10,000 or more replays beside a
   second stream with 0 wrong, in a harness that has caught a kernel known to be wrong (`stress.cu` built with
   `-DUNFENCED`; your own kernel may pass even without its fence).
4. PDL: tested behind a late-storing producer, or launched without PDL.
5. Every launch and every `cudaFuncSetAttribute` is checked. SM count, L2 size, cluster limit and "GeForce or RTX PRO"
   are read at run time.
6. Timed held and in bursts, with clock and power limit, against the best of several baselines, on the smallest and the
   largest board you support.
7. The gap to the bound is explained (`SKILL.md` §7).
