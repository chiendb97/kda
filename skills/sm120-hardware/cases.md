# Cases: contract evidence and incidents (sm_120 family)

When to read: a contract or pitfall in `SKILL.md` needs its full evidence. Sections 1–10 follow the contract numbers of
`SKILL.md` §2. An incident names the project and the pull request or issue that reported it, with the board it was seen
on; none was repeated here. "Open" and "merged" are the state at the commits listed in `reference/sources.md` §2.
Everything else was measured for this skill on RTX 5090s (`reference/measured.md`). "Soak" means repeating a kernel or a
test for a long time.

## 1. Barrier lifecycle
- **Incident.** FlashInfer's sparse-attention prefill started four IO warps but gave work to only some of their threads.
  The idle ones belonged to no barrier's count, yet polled the phase of every tile. The phases advance without them, so
  a starved warp missed a full phase window and waited for a parity that never came back: ~2 % of launches of the worst
  shape hung on a DGX Spark, and cuda-gdb showed a drained grid except for one IO warp (FlashInfer #5048, merged).
- **Fix.** Threads without work leave before the loop: `if (io_tid >= BI) return;`.
- **K = 0.** CUTLASS GEMMs for sm_120 pass `can_implement()`, `initialize()` and `run()` with K = 0 and never complete:
  the consumer waits for a first stage that nobody loads. One empty group in a grouped GEMM is enough (CUTLASS #3733,
  open; a fix, #3737, is proposed, and NVIDIA wrote "we are handling it now").
- **Implicit increment.** `cp.async.mbarrier.arrive` without `.noinc` raises the pending count by one before it arrives
  (PTX ISA 9.5 §9.7.15.16.18). On a barrier initialized for that arrival the wait never returned (seen while writing
  `scripts/gather.cu`).
- **Double arrival.** A prefill kernel arrived twice per phase, once from `cp.async` and once from the pipeline's
  commit. `compute-sanitizer --tool synccheck` reports it as "Missing wait" (FlashInfer #10115, merged).
- **Exit with copies in flight.** Loader warps of FlashInfer's MoE kernels for sm_120 and sm_121 signalled through
  `cp.async.mbarrier.arrive.noinc` and exited without waiting for their `cp.async`. It never failed in a normal run; the
  fix, `cp.async.wait_all` after the loop, rests on the PTX rules (FlashInfer #10239, merged).
- **Loads ahead of the MMA.** CUTLASS's ping-pong example with 64 K values per stage loaded the next stage into the
  registers before the MMA had read them: the first stage was dropped, the last counted twice (CUTLASS #4046, open).

## 2. Launch dependency (PDL)
- **Incident.** Quantize, norm and softmax kernels read a scale or temperature before `griddepcontrol.wait`; when the
  previous kernel triggered its dependents before storing that scalar, they silently used the old value
  (FlashInfer #6322, merged; shown on an RTX 5080). CUTLASS reads epilogue scalars in constructors, that is at kernel
  entry: on an RTX 5090 a stale `alpha` in 12 of 12 graph-mode cases and in no eager one, on a WSL2 host where eager PDL
  launches did not overlap; on GB10 6 of 6 cases, eager and in a graph (FlashInfer #10807, merged workaround: launch
  without PDL; CUTLASS #3786, open, with eager failures on an RTX 5080). cuBLAS lists the same for its GEMM kernels on
  10.x and 12.x, CUDA 13.0 Update 2 to 13.3 Update 1: alpha and beta on the device may be read before the wait (CUDA
  release notes, CUB-10409).
- **Fix.** Move the load, not the index arithmetic, below the wait, and give the wait a `"memory"` clobber, or the
  compiler hoists loads over it.
- **Why tests missed it.** The predecessor has normally finished. The test that finds it uses a producer that triggers
  its dependents, spins, and only then stores.
- **No wait at all.** A GEMM launched with the PDL attribute whose kernel never waits: 98–99 of 100 calls wrong on
  sm_120 behind a kernel that triggers early (PyTorch #203269, open). The same omission gave NaN logits in TensorRT-LLM
  on an RTX PRO 6000 (TensorRT-LLM #20769, merged).
- **PDL on the host only.** CUTLASS compiles `wait_on_dependent_grids()` to nothing unless the build defines
  `CUTLASS_ENABLE_GDC_FOR_SM100` (or `CUTLASS_GDC_ENABLED` itself) and targets an `a` or `f` target of 12.0 or 12.1
  (CUTLASS `arch/grid_dependency_control.h:57-101`), while the host still overlaps the launches: NaN or unwritten tiles
  under load on RTX PRO 6000 boards, random illegal instructions on RTX 50 boards and DGX Spark;
  `CUDA_LAUNCH_BLOCKING=1` hides it (FlashInfer issue #2708; #2780 and #2913, merged). The same in vLLM on GB10: 0 of 40
  grouped-GEMM kernels held the wait in FlashInfer 0.6.4 to 0.6.6, 40 of 40 in 0.6.8 (vLLM issue #37431).
- **Buffers freed at return.** With PDL a kernel may still read a buffer after the call returned; a per-call buffer
  handed to a later kernel hung an evaluation run (TensorRT-LLM #24188).

## 3. Grid-wide progress
- **Incident.** A radix top-k kernel spanning several CTAs reset its arrival counter in the group's leading CTA, without
  waiting for its peers' last pass; a peer still spinning on the last phase then waited forever: 3 of 3 runs hung within
  3,400 back-to-back calls on an RTX PRO 6000, and never when the queue was drained every 10 calls (FlashInfer #3615,
  merged).
- **Fix.** Every CTA marks its exit with a release atomic; only the last one out resets. A cooperative launch was
  dropped from that fix because it changed launch semantics on every architecture, and a row that needs more CTAs than
  the board has SMs still hangs (FlashInfer issue #11281, open, 10 SMs): contract 3 has no cheaper substitute.
- **Unpublished writes.** A fused MoE kernel counted arriving CTAs with a relaxed atomic. The last CTA's fence cannot
  publish the others' writes: every CTA needs a GPU-scope release before it arrives. Found by audit and checked in the
  emitted PTX; no wrong result was seen (FlashInfer #7654, merged).
- That kernel passes `cooperative=True`, so that no other work can take an SM its waiting CTAs need (FlashInfer
  `blackwell_sm12x/moe_w4a16_kernel.py:4411-4417`). A dispenser that hands out producer tiles first avoids the need
  (`reference/kernel-design.md` §8).

## 4. Cluster shared memory
- **Measured.** Until 16 KB are visible: 1,508 cycles from global memory into the own CTA with `.shared::cta`, 207,779
  into the neighbor's shared memory, 997,201 by multicast. Data were always correct. The object file shows why: `ptxas`
  turns `.shared::cluster` destinations into a call of `__cuda_syscall_cp_async_bulk…`.
- **The call costs even when the target is the own CTA:** 1,617 instead of 1,508 cycles, no `setmaxnreg` in the kernel,
  and 3,386 MiB of device memory from the first launch to the end of the process (`scripts/cluster_memory.cu`).
- **Incident.** TileLang found 3,506 MiB (here 3,386) and the same routine on an RTX 5090. With `shared::cta` it was 0
  MiB at equal speed (TileLang #2052, merged).
- **Illegal instructions.** TensorRT-LLM reports one from `shared::cluster` in kernels launched without clusters (for
  "sm_120 / sm_121", no board named) and, in a reproducer on GB10, from Hopper-style 64-byte descriptors; it uses
  `shared::cta` and 128-byte maps from `cuTensorMapEncodeTiled` (TensorRT-LLM `warpspec_sm120/dma_sync_mma.h:53-66`). On
  the RTX 5090 the first runs, slowly, so it can hold for GB10 at most (inferred).
- **Libraries.** CUTLASS uses `shared::cta` for tensor copies on sm_120 (`cute/arch/copy_sm90_tma.hpp:59-66`), but its
  1-D helper `SM90_BULK_COPY_G2S` (`:1439-1454`) and its im2col loads still name `shared::cluster`; FlashInfer replaced
  the helper because it disabled `setmaxnreg` (FlashInfer `cute_prefill/nvfp4_copy.cuh:8-21`).
- **What NVIDIA says.** The PTX manual lists the targets for which the copy to `shared::cluster` is optimized, none of
  them 12.x, and warns of "substantially reduced performance on other targets" (PTX ISA §9.7.10.28.4.1); ptxas prints an
  advisory when a multicast copy is assembled for `sm_120a`; CUTLASS: "On Geforce series graphics card, there is no
  multicast feature therefore the cluster shape is fixed to 1x1x1" (CUTLASS
  `media/docs/cpp/blackwell_functionality.md:672`).
- **What is native between CTAs of a cluster**: plain loads and stores (221 cycles, 2.7–3.8 B per clock), `st.async`,
  remote mbarrier arrives, `barrier.cluster`. They suit flags and small reductions.
- **Largest cluster:** 16 CTAs on the RTX 5090 (measured here) and on RTX PRO 6000, 12 on RTX PRO 2000, fewer than 16 on
  GB10 (FlashInfer #8752). Query `cudaOccupancyMaxPotentialClusterSize`.

## 5. Register pool
- **Incident.** TileLang always emitted 24 / 240. With one producer and two consumer warpgroups that is 64,512
  registers; wider layouts asked for more, and the consumers' `setmaxnreg.inc` waited forever on sm_120 (TileLang #2406,
  merged).
- **Fix.** producers × dec + consumers × inc ≤ 64,512: 24 / 224 for 256 + 256 threads, 24 / 160 for 128 + 384.
- **Ignored.** Without a declared bound ptxas warns C7508 ("unable to determine register count at entry") and drops the
  instruction. `__launch_bounds__(threads, 1)` or, in CuTe DSL, `min_blocks_per_mp=1` supplies it. The SASS name is
  `USETMAXREG.…CTAPOOL`; a search for Hopper's `SETMAXNREG` finds nothing (FlashInfer `sm120_prefill/fused.py:149-161`;
  confirmed here).
- **Honored and slower.** One kernel body entered by all 16 warps, split 120 / 64 / 160: 1.23–1.72× slower with 241
  spill loads and 148 spill stores, because register numbers are assigned once for the whole body and must fit the
  smallest role (FlashInfer `sm120_prefill/fused.py:229-248`). Here the example GEMM with merged roles took 8.1 instead
  of 0.65 ms.
- **Honored and right.** Separate paths per role: 834 cycles per iteration instead of 1,806 (`scripts/regalloc.cu`).
- **The same split in CUTLASS:** 40 for the producer warps and 232 for the consumer warps, 24 and 240 under heavy
  register pressure, and `min_blocks_per_mp=1` in every GeForce example (CUTLASS
  `kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp:150-151`).

## 6. Async-proxy fences

The mbarrier arrive orders ordinary (generic-proxy) accesses. The refill by TMA goes through the async proxy, and "a
proxy fence is required to synchronize memory operations across different proxies" (PTX ISA §8.6): the order between a
read and a later write holds only if both use the generic proxy, or both the same one (§8.9.5). A finished bulk copy
carries an implicit fence in the other direction, which is why reading a filled stage needs none (§9.7.10.28.2). In the
compiled code the arrive does not wait for `ldmatrix` results that are still queued: `SYNCS.ARRIVE` does not name the
scoreboard of the `LDSM`s before it (SASS of ptxas 13.2 and 13.5).

- **Measured (`scripts/stage_release.cu`).** Every wrong word was the word of the *next* lap at the same place: the copy
  had overtaken the load. On a quiet GPU 4.1 × 10⁷ stale words in 5.9 × 10⁹ stage reads; with eleven other warps loading
  shared memory 2.3 × 10¹⁰ in 6.2 × 10⁸, about 5,000 times the rate. A fence in every reader, or in the producer after
  its empty wait, gives 0 in 3.6 and 5.8 × 10⁹ stage reads. In whole GEMMs the bare release fails for two of six example
  kernels (`reference/validation.md` §3). All of it repeats with ptxas 13.5.79, which contains NVIDIA's fix for the
  ordering of a TMA load and its flush: it is not that bug.
- **NVIDIA's tools agree.** racecheck of `compute-sanitizer` 2026.4 reports the bare release, and a fence in the
  producer only, as "Potential WAR hazard detected (missing fence.proxy.async.shared)", and nothing once every reader
  fences before it arrives (Compute Sanitizer documentation; reproduced here). PTX 9.4 added a fence that "only releases
  prior reads" (PTX ISA §9.7.15.4).
- **Incidents.** All with correct results on a quiet GPU or in unit tests:

  | Kernel | Board | Wrong without the fence | With it | Its cost |
  |---|---|---|---|---|
  | FlashInfer dense block-scaled GEMM `b12x`, run as MXFP8 (FlashInfer #7676, merged; numbers in FlashInfer issue #7675) | RTX 5090; RTX 5060 Ti | 1,537 of 17,920 and 534 of 10,240 graph replays beside a copy and a matmul on a second stream, 0 of 1,024 beside either alone; 479 and 571 of 10,240 | 0; 0 of 61,440 | +0.02 µs per call |
  | FlashInfer GDN delta-rule kernel, one arrive per warp (FlashInfer #7785, merged) | RTX PRO 6000 | 23–25 of 40 calls with BF16 state, 3–4 of 40 with FP32 state, no second stream | 0 | ≤ +1.7 % |
  | CUTLASS CuTe DSL block-scaled examples (CUTLASS #3971, open; fix #3970) | RTX 5070 Ti | 63 and 64 of 64 runs beside a copy on another stream | 0 of 4,096 | NVFP4 +0.3–0.5 %, MXFP8 +1.0–1.5 % |
  | CUTLASS C++ main loops, 8 collectives (CUTLASS #3945, open) | RTX 5070 | 5.0, 7.0 and 6.6 million words in the PR's own pipeline test, 3 of 3 runs | 0 | – |
  | CUTLASS blockwise FP8 main loop (CUTLASS #3973, open; rerun in #3974) | RTX PRO 6000 Server; Workstation | 8–50 of 200–300 thousand calls, 2 of 450,000 beside the fence runs; 18 of 900,000 | 0 of 300,000 in a build that fails 18× more often; 0 of 900,000 | ≤ 2 %; ~1 % |
  | DeepGEMM BF16 GEMM (DeepGEMM #453; fenced on `nv_dev` since #447) | RTX 5090 | 2 of 6,000; none in 30,000 on the maintainers' RTX PRO 6000 | 0 of 6,000 | +2.6 % on one shape, within noise for the maintainers |
  | TensorRT-LLM FLUX NVFP4 kernel (TensorRT-LLM #24526, merged) | RTX PRO 6000 Server | values right; 12 racecheck errors at the first stage reuse | 0 errors | – |

- **What did not help** (FlashInfer issue #7675, wrong replays of 17,920): three stages 1,685; release after the last
  MMA 1,285; a named barrier over the readers 1,394; `__syncwarp()` 1,560; a warp sync after the producer's wait 1,512.
  Both fence placements gave 0. Measurements here confirm it for the named barrier, `__syncwarp()` and a deeper ring.
- **Why tests missed it.** 450 tests passed before and after the fix of FlashInfer #9758, although all 566 stage
  releases of that GEMM's kernel had loads pending in the SASS (1,014 of 1,017 over six kernel families). It takes a
  second stream, or other warps, that keep the shared-memory port busy. racecheck was blind to it before CUDA 13.5 and
  still is wherever tensor copies fill the stage. Prefetching the weights into L2 makes the refill faster and the race
  likelier (FlashInfer `sm120_nvfp4_split`, `kernel_fc2_combine.py:1480-1485`).
- **The read-scoped fence of CUDA 13.4** (`…release.sync_restrict::shared::cluster::read.cluster`) is non-cumulative
  (PTX ISA §9.7.15.4): each reading thread must fence and arrive itself. Even so ptxas 13.4.59, 13.4.92 and 13.5.79 left
  stale words in the test, because they compile it to a `NOP` that waits for load scoreboards and give no scoreboard to
  a load that a later shared load covers (SASS read for 13.5.79; not confirmed by NVIDIA; FlashInfer #9758 saw the
  single `NOP` too). An acquire fence in the producer after its empty wait, with which FlashInfer pairs it since #11055
  (`…acquire.sync_restrict::shared::cluster.cluster`), is a `NOP` as well and changed nothing. In CUTLASS #3945 the
  author checked in the SASS that all loads drain.
- **With a fence** (code read at the commits of `reference/sources.md` §2): NVIDIA's CuTe DSL dense GEMM and convolution
  examples (`blackwell_geforce/kernel/dense_gemm/dense_gemm.py:791-793`, since 4.8), CUTLASS's TMA epilogue before it
  releases the pipeline of C (`epilogue/collective/sm90_epilogue_tma_warpspecialized.hpp:816-818`) and its
  launch-control scheduler (`sm100_tile_scheduler.hpp:420-430`); DeepGEMM `nv_dev` at 14 release sites; FlashInfer's
  `csrc/cute_sm12x_gemm` and its MoE kernels for sm_120 and sm_121 (FlashInfer #9758, #10239).
- **Still without** (the same reading; not shown to fail unless listed above): all eight CUTLASS C++ collectives, among
  them `sm120_blockscaled_mma_tma.hpp:860-893` and `sm120_mma_tma.hpp:538-569`, and its block-scaled DSL examples;
  FlashInfer `sm12x_cute/raw.py:653, 846, 984`, `sm120_blk64/flash_fwd_sm120.py:411, 452`,
  `dense_gemm_bf16_fp4_sm12x.py` and `nvfp4_svdquant_gemm_collective_sm120.h` (fixes #9759 and #9984 are open);
  TensorRT-LLM `sm120_blockwise_gemm/sm120_fp8_gemm_1d1d.cuh:361-364, 387-390`; the kernels of Colfax Research. NVIDIA
  has not answered the C++ pull requests (CUTLASS #3945, #3974). A CUTLASS collaborator approved the DSL fix #3970
  ("great root-cause diagnosis"), and #4134 would fence the remaining GeForce examples; neither is merged. Copy the
  fence, not the omission.
- **Not only sm_120.** The same omission in sm_90 kernels, where scales are read by plain loads (FlashInfer #9769). It
  hurts more here because `ldmatrix` reads *all* operands through the generic proxy.
- **One arrive per warp.** The instruction page says `bar.warp.sync` orders memory among its threads (PTX ISA
  §9.7.15.2), the memory-model chapter does not list it (§8.9.4). FlashInfer replaced a bare elected arrive by an arrive
  in every lane to be strictly conforming and declined the `__syncwarp()` form (FlashInfer #8081); it measured the
  per-lane arrive at up to +8 % per call on one sm_103 shape and keeps fence, `__syncwarp()` and one arrive in other
  kernels. TensorRT-LLM merged that form for an sm_120 kernel and reports its racecheck errors going from 12 to 0
  (TensorRT-LLM #24526); CUTLASS #4134 proposes it too. Measured on the RTX 5090: with a fence in every lane,
  `__syncwarp()` and one arrive there were 0 stale words; racecheck 2026.1 to 2026.4 reported that form as a hazard in
  `scripts/racecheck_release.cu`; an arrive from every lane was 0–2 % faster. The two racecheck results are not
  reconciled. An arrive from every lane avoids the question.

## 7. Named barriers and warp-collectives
- **Incident.** 256 math threads `bar.arrive`, 128 IO threads `bar.sync` on barrier 1. `arrive` does not wait, so the
  math side could arrive for tile t + 1 before IO had synchronized tile t. The surplus arrivals completed a phase
  without IO and a later phase starved: 5 of 5 soaks hung on GB10, usually within tens of iterations (FlashInfer #4732,
  merged).
- **Fix.** Alternate two IDs (1 and 5) by tile parity: 5 × 30,000 iterations clean, 30,000 more bitwise equal. It is an
  invalid pattern on every chip, although it was only seen to hang on GB10.
- **Different call sites.** `__syncthreads()`, `bar.sync` and `bar.arrive` are aligned forms: "all threads in CTA will
  execute the same barrier instruction", otherwise the behavior is undefined (PTX ISA §9.7.15.1), although the same page
  shows a producer and a consumer that use `bar.arrive` and `bar.sync` on one barrier. TensorRT-LLM moved barriers that
  warp-specialized branches reach at different instructions to the non-aligned form with an explicit count
  (TensorRT-LLM #24526, merged, in sm_100 kernels). Here synccheck reports a `__syncthreads()` at two call sites as
  "Divergent thread(s) in block", and accepts `__barrier_sync(0)` there and counted `bar.sync` / `bar.arrive` pairs
  between whole warps. With the aligned form at their exits the examples of this skill ran correctly and passed every
  other test (`reference/measured.md` §11).
- **Reserved IDs.** CUTLASS uses 1–7 and gives users 8 and up; 0 belongs to `__syncthreads()` (CUTLASS
  `cutlass/arch/barrier.h:161-180`).

## 8. State across calls
- **Descriptor race.** DeepGEMM's grouped GEMM rewrote its tensor maps at a group switch while copies issued with them
  were in flight: 13 of 14 runs of a unit test wrong on an RTX 5090 D, differently each time (DeepGEMM #430, open; fixed
  on `nv_dev` with the drain below). The sm_90 original had been fixed twelve days after the sm_120 file was copied from
  it.
- **Fix.** `cute::tma_desc_commit_group(); cute::tma_desc_wait_group();` before the maps are rewritten: bitwise
  identical, +0.9 % at worst (DeepGEMM #431). nv_dev has it in both kernels (`sm120_fp8_fp4_gemm_1d1d.cuh:290-292`).
- **Address replaced on the device.** Kernels that use `tensormap.replace` on the global address, as DeepGEMM's grouped
  GEMM for sm_120 (nv_dev, `sm120_fp8_fp4_gemm_1d1d.cuh:265-277`) and CUTLASS's helpers
  (`cute/arch/copy_sm90_desc.hpp:362, 379`) do, could make "intermittent illegal memory accesses on Blackwell and newer
  GPUs" until CUDA 13.5; the cure is to recompile (CUDA release notes, 5795304). Since PTX 9.5 the new address carries
  an allocation class; without one it becomes "small", the safe one (PTX ISA §9.7.10.29).
- **Pointers in captured graphs.** vLLM reallocated the lock words of a cross-CTA barrier at a weight reload. Captured
  graphs kept the old addresses, which by then held other layers' locks: both GPUs at 100 % forever, no error, health
  check green, 3 of 3 warm restarts on RTX 5090s. Cold starts kept the old tensors alive by accident (vLLM #74373,
  open).
- **Shared workspaces.** One scratch buffer per device, two streams: 894 of 960 grouped GEMMs wrong; a workspace per
  stream fixed it (FlashInfer #8221, merged; measured on GB300, the buffer also serves CUTLASS Stream-K on sm_120).
- **First use inside a capture.** A constant created during graph capture is filled only when the graph is replayed; an
  eager call before that read 0 (FlashInfer #10089, merged).

## 9. Cross-CTA flags
- No incident of its own was found on sm_120; case 3 shows a missing release. The rule comes from sm_90 and sm_100,
  where hoisted plain polls spun forever.
- Cost of a contended design: global atomic 425 cycles relaxed, 957 with `acq_rel` at GPU scope.

## 10. Cluster launch control
- Measured: grids of 1 to 100,000 CTAs, 20 launches each, every tile exactly once (`scripts/clc.cu`).
- CUTLASS loads the response, executes `fence.proxy.async.shared::cta` and only then releases the slot: contract 6
  applied to the scheduler (CUTLASS `sm100_tile_scheduler.hpp:420, 430, 462-465`). Its sm_120 ping-pong kernel once had
  a proxy fence where a memory fence was needed, after a local store of a response (CUTLASS `CHANGELOG.md:832`).

## 11. Pitfall evidence
- **Sized for sm_100.** A tactic bounded by 227 KB asked for 106,832 B on sm_120 and failed to compile
  (FlashInfer #10742). Static and dynamic shared memory add up: 101,312 B dynamic + 336 B static > 101,376 B failed at
  launch (FlashInfer #6311).
- **Alignment.** A block-scale pointer 8 bytes off was silently rounded down to a multiple of 16: 256 of 16,384 results
  wrong (FlashInfer #10785). A TMA store whose row stride was not a multiple of 16 bytes (N = 129, BF16) misplaced rows
  and wrote outside the output (FlashInfer #7182).
- **Swizzle mismatch.** The reader assumed the 128B pattern while the copies used 32B and 64B: 189 of 384 configurations
  wrong and different at every run, because reads hit stages not yet filled (DeepGEMM #433, open; fixed on `nv_dev`).
- **Dropped status.** Launchers ignored CUTLASS's error for N = 192 and 200: the call returned normally and the output
  was never written. Only a NaN-filled output shows it (FlashInfer #7421). FlashInfer's CUTLASS-backed groupwise FP8
  GEMM accepted N = 64, not a multiple of its 128-wide scale block, raised nothing and never wrote the output either:
  the "wrong values" were what the buffer held before (FlashInfer issue #9555; an error since #9571).
- **Exponent range.** Weights carried at 2⁻¹¹⁹ of their value became BF16 subnormals for scale bytes below 121; real
  MXFP4 checkpoints sit at 100–130. Experts lost their contribution while the cosine of the output stayed 0.99999
  (FlashInfer #6317).
- **Grid for one board.** A kernel with a fixed grid of 128 full-size CTAs, tuned on 188 SMs, needs four waves on an RTX
  5060 Ti (36 SMs) and ran 1.38–1.40× slower there than the kernel it had displaced (FlashInfer #10546).
- **Bits that move.** A tuner that sometimes picks Stream-K changed greedy LLM output between restarts on an RTX 5090
  (FlashInfer #7819).
- **Broken hardware exists.** Intermittent wrong tokens traced to one SM of one RTX 5090 of four (vLLM #75335). Before a
  long hunt, run the failing kernel on another board and record the SM of every wrong tile.
- **Libraries fail too.** cuBLAS picked a kernel ten times slower than its neighbor for BF16 with N = 96 and M = 2–4
  (31.4 vs 3.2–3.6 µs, PyTorch #207130), so a baseline must be the best of several backends.

## 12. Testing synchronization
| Bug | Unit tests | Quiet replay | Replay beside a second stream | Perturbation | Static check | Sanitizer |
|---|---|---|---|---|---|---|
| Stage release (6) | pass | rarely fails | **fails**, not in every kernel | – | **finds it** | **racecheck** ≥ 2026.4, on a build without tensor copies |
| Descriptor race (8) | **fails** (many groups) | fails | – | – | – | – |
| Swizzle mismatch (11) | **fails** once its shapes are tested | fails | – | – | – | racecheck clean |
| Early PDL read (2) | pass | pass | – | **late-storing producer** | – | – |
| Uncounted waiter (1) | ~2 % hang | – | – | – | – | – |
| Double arrival (1) | pass | – | – | – | – | **synccheck** |
| Copies in flight at exit (1), missing release (3) | pass | pass | – | – | **reading the PTX** | – |
| Tensor map longer than its allocation | pass | pass | – | – | – | **memcheck** `--check-tensor-ops yes` |
| `bar.arrive` twice (7) | – | **hangs**, 5 of 5 soaks | hangs with two processes | – | – | – |
| Aligned barrier at two call sites (7) | pass | pass | pass | – | – | **synccheck** |

- A shared-memory reuse bug in a GDN kernel for sm_120 appeared only with a delay of 50 µs injected into one warp: 10 of
  10 runs (FlashInfer #10239). Delay each role in turn, and show first that the test catches a version known to be
  broken.
