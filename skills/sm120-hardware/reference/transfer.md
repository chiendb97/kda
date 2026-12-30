# Moving a kernel to sm_120

When to read: a kernel exists for sm_80/89, sm_90 or sm_100 and should run on sm_120, or an sm_120 kernel should run on
sm_121. §1 compares the SMs, §2 says for each technique whether it carries over, §3 maps the contracts, §4 gives the
order of work, §5 covers sm_121, §6 targets, version checks and libraries. Numbers without a source were measured on an
RTX 5090 (`measured.md`); a statement with a project named is that project's report and was not repeated here
(`sources.md` §2).

## 1. The SM you come from

| Per SM | sm_89 (Ada) | sm_90 | sm_100 | sm_120 |
|---|---|---|---|---|
| Shared memory per SM / per CTA, KB | 100 / 99 | 228 / 227 | 228 / 227 | **100 / 99** |
| Warps, threads, CTAs | 48, 1,536, 24 | 64, 2,048, 32 | 64, 2,048, 32 | **48, 1,536, 24** |
| Shared memory + L1, KB | 128 | 256 | 256 | 128 |
| Registers, 32-bit | 64 K | 64 K | 64 K | 64 K |
| Tensor-core programming | `mma.sync` | `wgmma` + `mma.sync` | `tcgen05` + tensor memory | `mma.sync`, block-scaled kinds |
| Operands and accumulators | registers | shared memory (A or registers), registers | shared memory, tensor memory | registers |
| MACs per clock, BF16 / FP8 / FP4 | FP8 like sm_120, half with FP32 accumulators (CUTLASS `blackwell_functionality.md:661-666`) | 2,048 / 4,096 / – | 4,096 / 8,192 / 16,384 | 256 / 1,024 / 2,048 on GeForce, 512 / 1,024 / 2,048 on RTX PRO |
| Exponentials per clock | 16 (estimated) | 16 | 16 (sm_103: 32) | 16 |
| TMA, mbarriers, `setmaxnreg` | no | yes | yes | yes |
| Copies between CTAs, multicast | no | yes | yes | **launches, but about 130–660× slower than a copy from global memory** |
| Cluster launch control | no | no | yes | yes |

The first four rows are from the CUDA Programming Guide. Rates per clock: sm_120 measured (`SKILL.md` §3); sm_90 from
NVIDIA's 989 / 1,979 TFLOPS on 132 SMs at 1.83 GHz; sm_100 (256 × K MACs per clock per SM, with K = 16, 32 or 64) and
the exponentials of sm_90 and sm_100 from the `sm90-hardware` and `sm100-hardware` skills.

So the resources are Ada's, the copy engine is Hopper's and the MMA is a new `mma.sync`. An sm_90 kernel brings the
right *structure* (persistent CTA, TMA ring, warp roles); an sm_89 kernel brings the right *inner loop* (`ldmatrix`,
`mma.sync`, registers). An sm_100 kernel brings neither; reuse its schedule, scale layouts and tests.

**Balance.** One SM has the same 128 B per clock of shared memory as on sm_90 and sm_100, but a quarter to a sixteenth
of the MACs. Operands therefore are cheap to feed, exponentials and dequantization are cheap next to the MMAs, and what
costs is total FLOP, bytes from L2 and DRAM, and power (`SKILL.md` §1).

## 2. Technique by technique

| Technique | From | On sm_120 |
|---|---|---|
| Persistent CTA per SM, tile = f(blockIdx), whole waves | sm_90, sm_100 | **carries over**; size the grid at run time, boards have 20 to 188 SMs |
| TMA producer warp, mbarrier ring, tensor maps, swizzles | sm_90, sm_100 | carries over with `space_shared` destinations. The 128B swizzle now also prevents bank conflicts of `ldmatrix` |
| Releasing a stage after the MMA was waited for | sm_90, sm_100 | release after the last `ldmatrix`, **behind a proxy fence in every reader** (§3) |
| Operands read by the MMA from shared memory | sm_90, sm_100 | load both through registers. Budget the port (`kernel-design.md` §1); 32 × 32 tiles per warp are enough |
| Accumulators in tensor memory, two sets that alternate | sm_100 | registers only: 256 × 128 per CTA uses half of the file. To overlap the epilogue use ping-pong warps or a staging buffer |
| Two SMs per tile (`cta_group::2`), K = 96 kinds | sm_100, sm_103 | absent |
| `setmaxnreg` | sm_90 | carries over; the pool of a 384-thread CTA is 64,512, so 232 / 40, not budgets for 1,024 threads |
| Cluster multicast, distributed shared memory | sm_90, sm_100 | **drop it.** Each CTA loads its own copy; L2 serves the sharing |
| Cluster launch control, PDL, cross-CTA flags, graphs | sm_100 | carry over |
| Named barriers for in-CTA handoffs | all | carry over (71–79 cycles vs 195–226 for an mbarrier). A `__syncthreads()` that the roles reach at different call sites becomes `__barrier_sync(0)` (`SKILL.md` contract 7) |
| Choosing A from registers or shared memory (`wgmma` RS / SS), in-flight `wgmma` rules, serialization warnings | sm_90 | gone: `mma.sync` is an ordinary instruction, the scoreboard tracks its result |
| Tuning around register-file contention of `wgmma` | sm_90 | gone; see the overlap table in `measured.md` §8 instead |
| FMA polynomials instead of `ex2` | sm_90, sm_100 | mostly harmful: 0.81–0.97× in one attention kernel (FlashInfer #5629); `ex2` overlaps the MMAs, FFMA does not |
| Packed two-wide FP32 (`fma.f32x2`, `FFMA2`) for softmax and epilogue math | sm_100 | assembles, but ptxas emits two scalar instructions for each: 80–100 FP32 operations per clock vs 117 for plain FFMA. Write scalar code |
| Plain FP8 MMA | sm_89, sm_90 | on GeForce the unit-scale block-scaled form, 2× the rate (`quantization.md` §3) |
| Dequantizing 4-bit weights by shifts and masks | all | native scaled `cvt` with CUDA ≥ 13.2 (`quantization.md` §5) |
| INT4 by the `u4` / `s4` MMA | sm_80, sm_89 | emulated here; with CUDA ≥ 13.4 `ldmatrix … .s8.s4` and the `s8` MMA, at the INT8 rate (`quantization.md` §7) |
| Several CTAs of ≤ 48 KB per SM | sm_80, sm_89 | works; for MMA-bound kernels one CTA with 99 KB gives larger tiles and fewer bytes |
| `cp.async` rings, `cuda::pipeline` | sm_80, sm_89 | carry over **without proxy fences** (PTX ISA 9.5 §9.7.10.28.3.1: generic proxy); same bandwidth from DRAM as bulk copies, 2.9 vs 3.6 TB/s from L2 with equal stages |
| Loads with `ld.global` straight into fragments | all | often best for one to 32 rows (FlashInfer #9571, RTX PRO 6000) |
| `redux.sync` on FP32, TMA `scatter4`, `im2col::w::128`, FP64 MMAs | sm_100 | absent (FP64: minimal hardware) |

## 3. Contracts side by side

The contracts of an sm_100 kernel (sm_90: without tensor memory), and what became of them (numbers: `SKILL.md` §2).

| Elsewhere | On sm_120 |
|---|---|
| Barrier lifecycle | 1, unchanged |
| Launch dependency | 2, unchanged |
| Grid-wide progress | 3, unchanged; 20–188 SMs, so cooperative launches fail more easily |
| Cluster shared memory: publish, final rendezvous | 4: stay inside the CTA |
| Tensor memory: allocate, free | 5: the register pool plays this role |
| Async-proxy fences: *writers* fence before an MMA or a TMA store reads | 6: **the direction turns round** |
| Tensor-core completion: wait for the commit before reuse | gone; 7 (named barriers) takes its place |
| State across calls; cross-CTA flags | 8 and 9, unchanged |
| – | 10: cluster launch control |

**Why contract 6 turns round.** `wgmma` and `tcgen05` read shared memory through the *async* proxy (PTX ISA §9.7.17.4,
§9.7.18.6.5), the proxy that TMA writes through. A ring filled by TMA and read by such an MMA never leaves it, so sm_90
and sm_100 main loops release a stage without a fence (scales they read by ordinary loads do need one,
FlashInfer #9769). On sm_120 `ldmatrix` reads through the *generic* proxy, and the refill must be ordered after it by a
fence in every reading thread. A main loop copied from sm_90 with its MMA replaced compiles, passes its unit tests and
is wrong under load. That is how the omission got into CUTLASS, DeepGEMM (since fenced on its `nv_dev` branch) and
FlashInfer (`cases.md` §6).

## 4. Order of work

**From sm_90.**
1. Build with `-gencode arch=compute_120a,code=sm_120a`; every `wgmma` is an error and marks a place to rewrite.
2. Cut the CTA to 101,376 B: tile and stages from `kernel-design.md` §1, one CTA per SM, cluster 1.
3. Replace `.shared::cluster` destinations, `SM90_BULK_COPY_G2S`, multicast masks and remote arrives by `space_shared`
   copies and local arrives.
4. Split the 64 × N tile of a warpgroup over its warps (4 warps: 2 × 2 or 4 × 1 of 32 × N/2 or 16 × N), load A and B
   with `ldmatrix.x4`, multiply with `mma.sync`.
5. Put the release after the last `ldmatrix`: every lane fences and arrives. Remove waits for the MMA. A
   `__syncthreads()` that both roles reach, each at its own place, becomes `__barrier_sync(0)`.
6. Set the register split for 384 threads and look for spills and `USETMAXREG` in the SASS.
7. FP8: choose the kind by board (`SKILL.md` §3).
8. `validation.md` §2 and §3 before any tuning.

**From sm_100.** Write the main loop anew from `kernel-design.md` §3. Keep the tensor maps (without the `tcgen05`
layouts), the interleaved scale layout if other code produces it, the tile schedule, PDL and test suite. Halve or
quarter the tile: 128 × 128 or 256 × 128 instead of 256 × 256. Remove tensor-memory allocation, `cta_group::2`,
descriptors and commit barriers without replacement. Shapes that sm_100 served from two SMs need new decisions about
waves and K splits.

**From sm_80 / sm_89.** PTX for `compute_80` or `compute_89` runs unchanged after JIT compilation; cubins do not, they
are bound to their major version (CUDA Programming Guide). For full speed:
1. Rebuild for `sm_120a`.
2. FP8 on GeForce: unit scales. 4 bits: MXFP4 or NVFP4 kinds instead of BF16.
3. One CTA per SM with 99 KB instead of two or more with ≤ 48 KB; TMA from one producer warp instead of `cp.async` in
   every consumer warp. This adds contract 6.
4. `setmaxnreg` 232 / 40.

## 5. sm_121 (GB10, DGX Spark)

Nothing here was measured for this skill: every statement is a project's report or NVIDIA's documentation. No source
shows a different limit per SM: 99 KB, the same kinds, 48 warps. What differs is the chip around the SMs. 12.1 is GB10
(DGX Spark) and RTX Spark N1X (NVIDIA's compute-capability list).

- **Binaries.** An `sm_120a` cubin does not load ("no kernel image", `cudaErrorNoKernelImageForDevice`). Ship `sm_120a`
  and `sm_121a`, as llama.cpp does (`ggml/src/ggml-cuda/CMakeLists.txt:55-70`), or one family build `compute_120f`,
  which NVIDIA lists as compatible with 12.0 and 12.1 (CUDA Programming Guide). sm_121 needs CUDA ≥ 12.9 (PTX ISA;
  FlashInfer #3633); CMake accepts the `120f` suffix from 3.31.8 and 4.0.2 on (llama.cpp, the same file).
- **48 SMs.** Grids tuned for 170–188 SMs need several waves; FlashInfer keeps a separate policy for up to 64 SMs
  (FlashInfer `experimental/b12x/_lib/dense_gemm.py:162-171`).
- **Memory.** 273 GB/s rated, 217–265 GB/s read in practice (FlashInfer #9780, vLLM #78527): 6.6 times less than an RTX
  5090, for 48 instead of 170 SMs, so nearly everything is bound by DRAM. For one MoE decode shape 24 resident CTAs
  saturate it (FlashInfer `experimental/b12x/moe/fused_moe/_impl.py:12677-12685`); CUTLASS settings for the FP4 GEMM
  that gave 1.24× in the geometric mean on an RTX 5090 (1.05–1.43× at M = 1) gave 1.03× (FlashInfer #3026).
- **L2.** 24 MiB reported, shared with the CPU; the working set should stay below ~11 MB (FlashInfer #5097).
- **Tile order** matters more than anything else in a large GEMM: 5.6 ms in plain order, 2.3 ms swizzled at M = 4096
  (FlashInfer `dense_gemm.py:736-745`); up to 3.3× in vLLM's FP8 GEMM (vLLM `scaled_mm_blockwise_sm120_fp8.cu:9-22`).
- **Strictness.** TensorRT-LLM reports illegal instructions from copies to `.shared::cluster` in kernels launched
  without clusters (for "sm_120 / sm_121", no board named) and, in a reproducer on GB10, from Hopper-style 64-byte
  descriptors (TensorRT-LLM `warpspec_sm120/dma_sync_mma.h:53-66`). On an RTX 5090 the first runs, slowly, so it can
  hold for GB10 at most (inferred). Synchronization bugs of contracts 1 and 7 hung first on GB10
  (FlashInfer #5048, #4732): test there if you ship there.
- **Clusters:** fewer than 16 CTAs (FlashInfer #8752, from a failing nightly run, not from a query on the board).

## 6. Targets, checks, libraries

**Which target.** `sm_120a` for this chip alone (`-gencode arch=compute_120a,code=sm_120a`); `compute_120f` for 12.0 and
12.1 in one binary: the same instructions except the sparse MXFP4 and NVFP4 MMAs and the MXINT8 conversions, static
shared memory ≤ 48 KB, and loading it on the other family member can take longer (CUDA Programming Guide). Never plain
`sm_120` for tensor-core kernels: it assembles without block-scaled MMA, `setmaxnreg`, `tensormap.replace` and the
FP4/FP6 forms of `ldmatrix`, and libraries then compile fallbacks without telling you. `-arch=sm_120a` also builds a
plain `compute_120` image, which rejects those instructions: use `-gencode`, or guard the code with
`__CUDA_ARCH_FAMILY_SPECIFIC__`. PTX built by a new toolkit also needs a new driver: wheels from CUDA 13.2 failed on
driver 580 with "PTX was compiled with an unsupported toolchain" (vLLM #76850, undiagnosed there; by the PTX ISA, PTX
9.2 belongs to the r595 driver). Binaries for `sm_120a` do not: code assembled by ptxas 13.5 ran on the driver of CUDA
13.2, which is how `scripts/with_ptxas.sh` tries a newer assembler.

**Which toolkit.** The newest you can use; at least 13.2 Update 2, and 13.4 for the INT4 `ldmatrix` and the TMA fix.
What the CUDA release notes list for this chip or for instructions used here (NVIDIA's bug numbers in parentheses;
entries from another document name it):

| Toolkit | Entry |
|---|---|
| 12.8 to 13.2 Update 1 | in kernels with two or more nested levels of thread divergence, as in role code with an elected lane, "compiler-inserted thread reconvergence" could fail and "leave stale or corrupted values in registers"; no architecture named, NVIDIA calls it critical. Fixed in 13.2 Update 2 and 13.3 (6111901) |
| 12.8, 12.9 | kernels with Ampere-style MMA ("MMA shape 16x8x128"; FP8, FP16, BF16, INT8) miscompiled when M, N or K is not divisible by 16; named for SM80, SM90 and SM100, workaround `-Xptxas -O0` (12.9, 1.4.1). The entry is gone from 12.9 Update 1 on; none says it was fixed |
| 12.8 Update 1 | the E8M0 constructors of `cuda_fp8.h` round up, as MXFP formats want; 12.8.0 rounded toward zero (5066830) |
| 12.9 | adds `sm_121` |
| 13.0 | nvcc "could silently corrupt data in CuTe GEMM on GB202 GPUs"; fixed in 13.1 Update 1 |
| 13.2 | first with FP4 and FP8 → BF16 conversions (PTX 9.2). Update 1: `cublasLtMatmul` could ignore the tensor-wide scale of NVFP4; fixed in Update 2 |
| 13.3 | `.pragma "mma_throughput"` for kernels with `mma` loops (PTX 9.3; `measured.md` §14) |
| 13.4 | fixed: "missing ordering between UTMALDG and UTMACMDFLUSH operations that could cause silent data corruption", that is between a TMA load and its flush, no architecture named (5996051); a predicated `redux.sum` moved above its predicate, "producing incorrect results on Blackwell GPUs" (6260886); an `evict_first` policy dropped, so that `cp.async` with a cache hint became an illegal instruction (6132797, named for sm_90; seen on an RTX PRO 6000 in FlashInfer #10402); `tensormap.cp_fenceproxy` with `.sys` (5891184); hangs after changing the shared-memory size of a cooperative kernel in an instantiated graph (6090062); some twenty code-generation fixes without numbers. New (PTX 9.4): `ldmatrix … .s8.s4`, the read-scoped proxy fence |
| 13.5 | fixed: "intermittent illegal memory accesses on Blackwell and newer GPUs" in kernels that change the address in a tensor map with `tensormap.replace`: recompile them (5795304); ptxas crash on `stmatrix` with `-g` (6713855). New: allocation classes of tensor maps (CUDA Driver API); a racecheck that finds missing proxy fences (Compute Sanitizer documentation; `validation.md` §3) |

**Capability tests that went wrong** (SGLang `.agents/skills/code-cleanup/patterns.md:379-396`, TensorRT-LLM #24655,
vLLM #78515; the fourth row follows from the target rules, CUDA Programming Guide):

| Test | Fails because |
|---|---|
| `major >= 10`, `cc >= 100`, `is_blackwell` | admits 12.0 to `tcgen05` code |
| `not is_blackwell` meaning "Hopper" | admits 12.0 to `wgmma` code |
| `cc == 120` | misses 12.1 |
| `major == 12` | loads an `sm_120a` binary on 12.1 |
| capability alone | ROCm's gfx1201 also reports (12, 0) |

Test the exact pair against the list of targets you built, and take SM count, L2 size and "GeForce or RTX PRO" from the
device at run time.

**Libraries**, at the versions and commits of `sources.md` §2:

| Library | sm_120 support |
|---|---|
| CUTLASS C++ (CUTLASS `CHANGELOG.md`) | block-scaled GEMMs since 3.9.0, `sm_120f` target since 4.0.0 and examples for it since 4.4.2, sm_121 since 4.2.0; 4.4.0 fixed a fence in the ping-pong scheduler and scale alignment. K = 0 hangs (`cases.md` §1); the stage release of all eight C++ main loops is unfenced (`cases.md` §6) |
| CuTe DSL | `mma.sync` atoms for BF16, FP16, FP8, MXFP8, MXFP4 and NVFP4, examples under `blackwell_geforce/`. The experimental tensor-map API defaults to no L2 promotion, unlike C++ (`cutlass/experimental/cuda/tensor_map.py:1524-1529`); not established for the `make_tiled_tma_atom` of the examples |
| DeepGEMM | `main` has no 12.x code; branch `nv_dev`, run by NVIDIA staff, has GEMMs, attention scores and einsum for 12.0 (`sm_120f`, tested with CUDA 13.2), does not vouch for 12.1 (`README.md:31-48`) and fences its stage releases (`cases.md` §6) |
| Triton | FP8 native from 3.5, MXFP8 and NVFP4 from 3.6, `.shared::cta` copies from 3.7 (before: `SKILL.md` contract 4), 12.1 treated like 12.0 from 3.8 |
| FlashAttention | FA2 builds for `sm_120` (add 121 by hand); FA3 no; FA4 with dedicated kernels (`flash_attn/cute/flash_fwd_hd512_sm120.py:1-18`) |
| TensorRT-LLM, vLLM, SGLang, FlashInfer | own kernels for GEMM, MoE and attention (vLLM's MLA attention on 12.x is FlashInfer's); the closed trtllm-gen MoE kernels are sm_100 only (SGLang `arg_groups/overrides.py:2300-2308`) |
| llama.cpp | builds `120a` and `121a` images |

On sm_120 always ask which code path a library took: several fall back to BF16 emulation or sm_80 kernels without a word
(`validation.md` §4).
