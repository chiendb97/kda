# Sources, conflicts, gaps

When to read: to follow a claim to its origin (§1 documents, §2 repositories and reports), to see which sources
contradict each other and what was decided (§3), or to find out what nobody has established yet (§4). Projects move
quickly: before relying on a reported claim about a library, look at its current code.

How this skill marks its claims. A number without a source was measured for it, with a probe in `scripts/` or a stated
condition in `measured.md`. NVIDIA's documents and code are named where a statement rests on them ("PTX ISA §8.6", "CUDA
release notes", "CUTLASS `path:lines`"). A project named with a pull request or an issue ("FlashInfer #7676") is that
project's own report, with the board where it was stated; none of these numbers was repeated here. "Estimated" and
"inferred" mark arithmetic and inference. File paths and states such as "open", "merged" and "closed" are those of the
commits in §2.

## 1. Documents

| Cited as | Document | Used for |
|---|---|---|
| PTX ISA | PTX ISA 9.5 (CUDA 13.5), https://docs.nvidia.com/cuda/parallel-thread-execution/index.html | instruction forms and targets (§9.7), proxies (§8.6), memory model (§8.9), `mma` rules, fences (§9.7.15.4) |
| CUDA Programming Guide | CUDA Programming Guide 13.5, compute capabilities, https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html; targets and binary compatibility in its chapter 1.3.4, …/01-introduction/cuda-platform.html | resources per SM and CTA, targets and families |
| NVIDIA's compute-capability list | CUDA GPU Compute Capability, https://developer.nvidia.com/cuda/gpus | which boards are 12.0 and 12.1 |
| GeForce whitepaper | NVIDIA RTX Blackwell GPU Architecture V1.1 (GeForce), tables 3–6, https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf | chips, clocks, memory, peak rates |
| RTX PRO whitepaper | NVIDIA RTX Blackwell PRO GPU Architecture V1.1, table 4, https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf | the same for RTX PRO |
| – | RTX PRO 6000 Server Edition brief, https://www.pny.com/en-eu/file%20library/professional/rtx-pro-6000-server-product-brief.pdf | 1,597 GB/s of the Server Edition |
| Blackwell Tuning Guide | Blackwell Tuning Guide 13.5, https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html | wrong about 12.0 in two places (§3) |
| CUDA-GDB manual | CUDA-GDB 13.5, https://docs.nvidia.com/cuda/cuda-gdb/index.html | GPU core dumps |
| CUDA release notes | CUDA Toolkit release notes, 12.8 to 13.5 Update 1, https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html; older ones at https://docs.nvidia.com/cuda/archive/VERSION/cuda-toolkit-release-notes/index.html (release 13.4 is version 13.4.1) | compiler and cuBLAS bugs by version, NVIDIA's bug numbers in the text |
| CUDA Driver API | CUDA Driver API, tensor objects, https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html, and its data types, …/group__CUDA__TYPES.html | limits of tensor maps, allocation classes |
| Compute Sanitizer documentation | Compute Sanitizer 2026.4, https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html and https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html | racecheck of proxy fences, checks of tensor copies, by version |
| Colfax Research | Colfax Research, https://research.colfax-intl.com/optimizing-an-nvfp4-blockscaled-gemm-on-rtx-pro-6000-blackwell-gpu-sm120/ | NVFP4 GEMM on an RTX PRO 6000 Server: 1,666 TFLOPS, 83 % of the nominal 2,015 and 93 % of the peak at the 2.15 GHz it held |
| – | Colfax Research, https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/ | introduction to the block-scaled MMA |
| Chips and Cheese | Chips and Cheese, "Blackwell: Nvidia's Massive GPU" (old.chipsandcheese.com) | memory latencies and bandwidths of an RTX PRO 6000 |
| arXiv | arXiv 2507.10789v2, https://arxiv.org/abs/2507.10789v2 | latencies of an RTX 5080 |

**Measurements here vs elsewhere** (other boards, clocks and methods, so only the order is comparable):

| Quantity | RTX 5090, this skill | Elsewhere |
|---|---|---|
| L2 latency | 124 ns, 365 cycles | 130 ns (Chips and Cheese, RTX PRO 6000); 358 cycles (arXiv, RTX 5080) |
| L2 bandwidth, all SMs | 7.4 TB/s | 8.8 TB/s (Chips and Cheese, 188 SMs, Vulkan; 8.7 in its text); 6.0 (Max-Q at 300 W, https://github.com/EfficientMoE/MoE-Infinity/issues/297) |
| DRAM latency | 222 ns, 655 cycles | ~329 ns (Chips and Cheese); 877 cycles (arXiv) |
| DRAM bandwidth | 1.70 TB/s | 1.54 TB/s (Chips and Cheese, Vulkan); 1.64 (the same Max-Q report) |
| Shared memory per SM | 128 B/clk | 116 B/clk (Chips and Cheese) |
| Plain vs unit-scaled FP8 MMA | 502–504 and 973 TFLOPS | 510 and 1,014 TFLOPS on an RTX 5090 (FlashInfer #5963) |

## 2. Repositories and reports

### Repositories, at the commit that was read

Links to single lines: `https://github.com/OWNER/REPO/blob/COMMIT/PATH#L…`.

| Cited as | Repository | Commit |
|---|---|---|
| CUTLASS | NVIDIA/cutlass, `main` (declares 4.9.1, with CuTe DSL; `include/` and `python/` equal the tag `v4.9.1`, the examples differ) | `cec0533f12` |
| FlashInfer | flashinfer-ai/flashinfer | `383d32a53c` |
| TensorRT-LLM | NVIDIA/TensorRT-LLM | `aa5d2b4b4c` |
| SGLang | sgl-project/sglang | `cffc60687f` |
| vLLM | vllm-project/vllm | `7dcee5ca35` |
| vLLM's FP8 GEMM | the same, `csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm120_fp8.cu:9-22` | |
| DeepGEMM | deepseek-ai/DeepGEMM, branch `nv_dev` | `7292e7bd0e` |
| | the same, `main` (no code for 12.x) | `09e7d8e7ed` |
| Triton | triton-lang/triton | `7b35e54aea` |
| FlashAttention | Dao-AILab/flash-attention | `928cdea0aa` |
| bitsandbytes | bitsandbytes-foundation/bitsandbytes | `43bbf8bdef` |
| TileLang | tile-ai/tilelang | `8dfa635990` |
| llama.cpp | ggml-org/llama.cpp | `4ce0974e70` |
| – | mlc-ai/tirx-kernels; apache/tvm-tirx (looked at; no claim rests on them) | `c987365b38`; `f43b3030d3` |

Paths in the text are shortened: `experimental/…`, `_moe_utils/…`, `sm12x_cute/…`, `sm120_…/`, `cudnn_frost/…` and
`blackwell_sm12x/…` lie somewhere under `flashinfer/`, `csrc/` or `include/flashinfer/` of FlashInfer; `cute/…` under
`include/` or `python/CuTeDSL/cutlass/` of CUTLASS, `blackwell_geforce/…` under `examples/python/CuTeDSL/cute/`,
`sm120_…` and `sm1xx_common.inl` under `include/cutlass/gemm/collective/`. `git ls-files | grep PATH` finds them.

DeepGEMM commits on `nv_dev`: `e34354a`, `2c75b45`, `ed129ae`, `e965b96`, `1c50fbc`, `e589be3`, `8130c43`.

### FlashInfer changes

"FlashInfer #N" is https://github.com/flashinfer-ai/flashinfer/pull/N, here with its merge commit. All are merged,
except #5963, an issue (closed).

| Synchronization and correctness | Performance |
|---|---|
| #2780 `8e1642a4c`, #2913 `b12d3449d`: PDL compiled out on the device | #3026 `c0adda7d8`: FP4 GEMM tuning, Spark |
| #2898 `c4cb6e011`: padded scale layout | #5521 `dc5b19bb7`: fused FC1 with SwiGLU |
| #3615 `49f2abfbd`: multi-CTA top-k hang | #5539 `c1efda375`, #5545 `6dd62183e`: FP8 and NVFP4 attention |
| #3633 `46c4c9fb7`: toolkit and architecture detection | #5629 `a31c72523`: limits of NVFP4 attention |
| #4732 `d2090811b`, #5048 `b51a65a27`: hangs on DGX Spark | #6060 `188bdd769`: 12-warp attention |
| #5097 `6a8544479`: L2 of GB10 | #6196 `ab6f65f9a`: raster groups, staged output |
| #6311 `205c51eaa`: static shared memory counts | #6393 `32948a4a1`: paged FP8 prefill |
| #6317 `30cd27ea7`: exponent range of W4A16 | #6475 `7d3a7dafa`: unit scales, producer warpgroup |
| #6322 `870712281`: scalars read before the PDL wait | #9464 `e65caf5cb`: swapped small-M tiles |
| #7182 `7cbe547cb`: unaligned N in TMA stores | #9571 `f18a63c3d`: decode GEMM without shared memory |
| #7405 `4482b6b06`: repeatability | #9731 `51e580305`, #9962 `fbfea553c`: split K |
| #7421 `1a5fb18cf`: dropped launch errors | #9780 `e12c19376`: gathered rows, GB10 bandwidth |
| #7527 `ac7771a2e`: rounding of the reference | #10125 `292604fe6`: fused output quantization |
| #7654 `33ac39b0e`: grid barrier without release | #10174 `f54a20079`: two-wave Stream-K |
| #7676 `e34e5713f`, #9758 `36637f57e`, #9769 `aefbb234f`: stage release | #10322 `f6a55c180`: cuDNN plan choice |
| #7819 `267030a9a`: Stream-K and repeatability | #10546 `5458ee07e`: small boards |
| #8081 `8c21ca5e4`: elected arrive, loader exit | #10742 `e9882df2a`: BF16 kernels for few rows |
| #8221 `25cdfe1aa`: shared workspace | #11024 `8146e6ecd`: raster order by M and N |
| #8752 `887514eb3`: largest cluster per board | #5963 (issue): unit-scaled FP8 on an RTX 5090 |
| #9380 `bc115037e`: shared-memory check, amax clamp | |
| #10089 `2205f0a25`: constants made in a capture | |
| #10115 `b659e793f`: double arrival | |
| #10239 `e9d1911de`: seven latent races, stage fences, loader drains | |
| #10402 `f1d6774a7`: `cp.async` hint and ptxas | |
| #10785 `e5dea53c2`: pointer alignment | |
| #10807 `4ca51dc5e`: PDL with device scalars | |

Also cited, same repository: issues #2708 (PDL compiled out), #7675 (variants and numbers of #7676, open), #9555 (N =
64), #11181 (deferred TMA store, open), #11281 (top-k hang on few SMs, open); pull requests #6068 and #7289
(attention), #7785 (stage release of a GDN kernel, merged), #11055 (paired fences, merged), #9759 and #9984 (stage
fences, open), #11006 (immediate TMA store, merged).

### Issues and pull requests elsewhere

| Cited as | State | Subject |
|---|---|---|
| CUTLASS #2717 | closed | https://github.com/NVIDIA/cutlass/issues/2717: INT8 collective builder for sm_120 |
| CUTLASS #3732 | open | …/issues/3732: plain FP8 vs unit scales, RTX 5080 and RTX PRO |
| CUTLASS #3733 | open | …/issues/3733: hang for K = 0; fix …/pull/3737, open |
| CUTLASS #3786 | open PR | …/pull/3786: epilogue scalars read before the PDL wait |
| CUTLASS #3940 | open PR | …/pull/3940: staged blockwise FP8 accumulation, 1.75× on an RTX 5080 |
| CUTLASS #3945 | open PR | …/pull/3945: fences for eight C++ collectives |
| CUTLASS #3971, #3973 | open | …/issues/3971 (CuTe DSL examples; fix …/pull/3970, approved by a collaborator, unmerged), …/issues/3973 (blockwise FP8; fix and second reproduction …/pull/3974, open): missing fence |
| CUTLASS #4134 | open PR | …/pull/4134: fences and warp syncs for the GeForce CuTe DSL examples |
| CUTLASS #4046 | open PR | …/pull/4046: ping-pong example, one K block per tile |
| DeepGEMM #430, #431 | open, open PR; fixed on `nv_dev` by …/pull/447 | https://github.com/deepseek-ai/DeepGEMM/issues/430, …/pull/431: tensor maps edited in flight |
| DeepGEMM #433 | open; fixed by #447 | …/issues/433: swizzle mismatch in attention scores |
| DeepGEMM #453 | open PR; fence in `nv_dev` since #447 | …/pull/453: BF16 GEMM, missing fence |
| TensorRT-LLM #20059 | open PR | https://github.com/NVIDIA/TensorRT-LLM/pull/20059: slow cuBLASLt choice for M = 1 on GB10 |
| TensorRT-LLM #20769, #24188, #24526 | merged | …/pull/20769 (DeepSeek V4.1 on sm_120), 24188 (MoE decode), 24526 (barriers; stage release of an sm_120 FLUX kernel) |
| TensorRT-LLM #24655 | open PR | …/pull/24655: sm_100 checks that admit sm_120 |
| vLLM #74373 | open | https://github.com/vllm-project/vllm/issues/74373: livelock after a weight reload |
| vLLM #75335 | closed, not planned | …/issues/75335: wrong tokens from one defective SM |
| vLLM #75486 | closed | …/issues/75486: `torch.mm` reference depends on the row count |
| vLLM #76850 | closed | …/issues/76850: PTX too new for the driver |
| vLLM #77091, #78527 | open PRs | …/pull/77091 (wave-aware FP8 tiles), 78527 (GB10 kernels) |
| vLLM #78515 | open PR | …/pull/78515: ROCm device taken for sm_120 |
| SGLang #48321 | open PR | https://github.com/sgl-project/sglang/pull/48321: INT8 tiles |
| FlashAttention #3283 | open | https://github.com/Dao-AILab/flash-attention/issues/3283: FP16 accumulators on GeForce |
| TileLang #2052, #2406 | merged | https://github.com/tile-ai/tilelang/pull/2052 (`shared::cta`), 2406 (register pool) |
| Triton #13404 | open PR | https://github.com/triton-lang/triton/pull/13404: native MXFP8 × MXFP4 |
| PyTorch #203269 | open | https://github.com/pytorch/pytorch/issues/203269: wrong results with PDL on sm_120 |
| PyTorch #207005 | open | …/issues/207005: BF16 `F.linear` with a large bias |
| PyTorch #207130 | open PR | …/pull/207130: slow cuBLAS choice for BF16 |

Also cited by number: vLLM issues #37431 and #77140.
## 3. Conflicts between sources

| Question | One side | Other side | Taken here |
|---|---|---|---|
| Shared memory and CTAs per SM on 12.0 | Blackwell Tuning Guide 13.5: 128 KB, 32 CTAs | CUDA Programming Guide: 100 KB, 24 CTAs | 100 KB and 24: the device reports both |
| Static shared memory above 48 KB | CUDA Programming Guide, a footnote, and the Tuning Guide: must be dynamic | PTX ISA §5.1.7: 100 KB for `sm_120a` and `sm_121a` | `sm_120a` takes 101,376 B static; `sm_120f` and `sm_120` stop at 49,152 (measured) |
| Rate of plain FP8 with FP32 accumulators | CUTLASS `media/docs/cpp/blackwell_functionality.md:661-666`: same as block-scaled | GeForce whitepaper: half of the FP16-accumulating rate | GeForce half (measured), RTX PRO equal (RTX PRO whitepaper, CUTLASS #3732) |
| `setmaxnreg` on sm_120 | TensorRT-LLM `warpspec_sm120/README.md:93-98`: does not exist, ptxas rejects it | TensorRT-LLM `kernels/xqa/mla_sm120.cu:609, 625` uses it; PTX ISA | exists for `sm_120a` and `sm_120f`, not for plain `sm_120` (measured) |
| Tensor memory on sm_120 | CUTLASS `cute/arch/tmem.py:24-33`: 512 columns | CUTLASS `cute/nvgpu/tcgen05/mma.py:131-144`: none | none; every `tcgen05` form is rejected (measured) |
| FP8 block scaling | TensorRT-LLM `docs/source/features/quantization.md:303`: not on sm_120 | TensorRT-LLM has `sm120_blockwise_gemm/` | it works; the table is out of date. Its W4A16 columns are AWQ and GPTQ recipes, another thing than the NVFP4-weight GEMV of `qwen3_8_27b_nvfp4__sm_120__tp1/csrc/` |
| INT8 | CUTLASS #2717: "not planned/supported in SM120", no builder | SGLang ships CUTLASS 2.x tiles | the instruction runs at 4 cycles (measured); only library support is thin |
| Oldest toolkit for block-scaled MMAs | DeepGEMM `common/sm120_utils.cuh:5-28`: refuses CUDA < 13.0, "reports" that 12.x drops the scales | DeepGEMM README: 12.9 or higher; PTX ISA: 12.8 | ptxas 12.8 to 13.5 kept the scales in every test here; test your own version |
| Oldest toolkit for DGX Spark | CUTLASS `README.md:354`: 13.0 | CUTLASS `arch/config.h:228`: 12.9; PTX ISA; CUDA release notes 12.9 §1.2.1 | 12.9 |
| Is one arrive after `__syncwarp()` ordered after the other lanes' loads? | PTX ISA §9.7.15.2: `bar.warp.sync` orders memory among its threads; with a fence in every lane 0 stale words (measured); TensorRT-LLM #24526 merged the form for sm_120 and reports racecheck clean; CUTLASS #4134 proposes it | PTX ISA §8.9.4 does not list it; FlashInfer #8081 declined the form; racecheck 2026.1 to 2026.4 reports it as a hazard in `racecheck_release.cu` (measured) | every lane arrives: undisputed, and no slower on an RTX 5090 (`measured.md` §11). The two racecheck results are not reconciled |
| On which side does the stage fence belong? | FlashInfer #7676: producer, after its empty wait. 0 stale words (measured; FlashInfer #7675: 0 of 17,920) | FlashInfer #9758: every reader, before the arrive. 0 stale words (measured; #7675: 0 of 17,920); NVIDIA's racecheck 2026.4 accepts this form and reports the other as "missing fence.proxy.async.shared" (measured); NVIDIA's own code fences in the reader (`cases.md` §6) | readers |
| Does a clean racecheck report clear a TMA ring? | FlashAttention `AI/RACECHECK_TMA_HAZARD.md:1-60`: false hazards for plain bulk copies, none for tensor copies | tensor copies give 0 hazards even when the stage is released *before* the loads, in all versions (measured) | no; test a build with plain copies, with ≥ 2026.4 |
| Is the read-scoped fence of CUDA 13.4 enough? | FlashInfer #9758 and CUTLASS #3945 use it, FlashInfer #11055 pairs it with an acquire fence in the producer; racecheck 2026.4 accepts it (measured) | stale words with ptxas 13.4 and 13.5, alone and paired (measured) | only with a clean audit |
| `.shared::cluster` without a cluster | TensorRT-LLM `dma_sync_mma.h:53-66`: illegal instruction on "sm_120 / sm_121" | runs on an RTX 5090, slowly (measured) | never use it |
| Why does the clock fall under load? | Colfax Research: "likely" thermal throttling | the driver reports "SW power cap", never thermal slowdown, at 38–56 °C (measured, two RTX 5090s) | power on this board; not checked on RTX PRO |
| May warp roles meet at `__syncthreads()` from different call sites? | PTX ISA §9.7.15.1, its example: producer and consumer use `bar.arrive` and `bar.sync` on one barrier; it runs correctly (measured) | PTX ISA §9.7.15.1, its text: an aligned barrier wants "the same barrier instruction" from all threads of the CTA; synccheck 2026.1 and 2026.4 report "Divergent thread(s) in block" (measured); TensorRT-LLM #24526 moved to non-aligned forms | `__barrier_sync(0)` where roles meet; counted `bar.sync` / `bar.arrive` between whole warps pass synccheck (measured) |
| INT4 on the tensor cores | CUDA Programming Guide, table of tensor-core types: no INT4 for 12.x; the `u4` MMA is emulated (measured) | PTX ISA §9.7.16.5.15: `ldmatrix … .s8.s4` for `sm_120f` and up (PTX 9.4) | INT4 through the `s8` MMA at the INT8 rate (measured with ptxas 13.5.79) |
| Does racecheck's fence check cover 12.x? | Compute Sanitizer documentation: "on Hopper" | it reports and clears on an RTX 5090 (measured) | use it |
| L2 promotion in the cuDNN templates | FlashInfer `cudnn_frost/README.md:1019`: missing for BF16, MXFP8, NVFP4 | same file, `:1037`: on every template | set it: it costs nothing |
| L2 of the RTX 5090 | review sites: 88 MB | GeForce whitepaper: 96 MB | 100,663,296 B (measured) |

## 4. Gaps and open experiments

**Hardware not measured here.** RTX PRO boards, other GeForce cards, laptops and GB10. For them this skill has NVIDIA's
tables and projects' numbers. First step on a new board: `scripts/record.sh OUT device_probe mma_kinds read_paths
smem_feed gemm_power`, about three minutes, then compare with `scripts/recorded/`.

| Not established | Why it matters | How to find out |
|---|---|---|
| Will CUTLASS add the fence of contract 6 to its C++ main loops? No answer to CUTLASS #3945 and #3974; the DSL fix #3970 is approved and unmerged, #4134 is open; NVIDIA's own racecheck reports the absence since 2026.4 (Compute Sanitizer documentation) | all kernels built on those main loops | watch the pull requests |
| Is the read-scoped fence compiled wrongly by ptxas 13.4–13.5, or are loads without a scoreboard allowed? The same for its pairing with an acquire fence in the producer | the cheap fence would be safe | report `scripts/stage_release.cu`, forms `read` and `pair`, to NVIDIA; retest each ptxas |
| Do the kernels that still lack the fence (`cases.md` §6) fail in practice? | priority of the fixes | `scripts/stress.cu` with those kernels |
| Which property makes a kernel fail without the fence (four of six never did)? | risk estimates | vary tile, stage size and clock in `stress.cu` |
| Does the allocation class of a tensor map (4 KiB or 128 KiB out-of-bounds window, PTX 9.5) change anything on 12.0? The driver used here does not know the attribute | maps near the end of an allocation, maps edited on the device | driver of CUDA 13.5: query attribute 160, `CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_TENSOR_MIN_SIZE`; INT_MAX means no effect (CUDA Driver API) |
| MMA rates on GB10: is plain FP8 halved as on GeForce? FP32 and FP16 accumulators | choice of the MMA kind | `scripts/mma_kinds.cu` for `sm_121a` |
| Latency and bandwidth of L2 at reduced clocks | delivery bound of held GEMMs | `read_paths.cu` beside `sustained.cu` loads |
| Dequantization beside BF16 MMAs on RTX PRO | W4A16 limits there | `scripts/w4a16.cu` on such a board |
| Rates of FP6 conversions; values and shared-memory feeding of sparse (`mma.sp`) MMAs, which were only timed from registers | – | add rows to `op_rates.cu`; a kernel around `sparse.cu` |
| The INT4 path (`ldmatrix … .s8.s4`, `s8` MMA) on RTX PRO boards and GB10, and in a whole GEMM | measured only as a probe, on an RTX 5090, with ptxas 13.5.79 | `scripts/int4.cu` there; a GEMM with INT4 stages |
| What `.pragma "mma_throughput"` changes: +0 to +2 % and 8 bytes of spills in `examples/gemm.cu` | free speed or a regression, kernel by kernel | SASS with and without it, ptxas ≥ 13.3 |
| Why racecheck is clean for TensorRT-LLM's release (fence in every lane, warp sync, one arrive) and reports ours | which release forms pass NVIDIA's check | `racecheck_release.cu` form 0 beside the kernel of TensorRT-LLM #24526, one sanitizer build |
| Are counted `bar.sync` / `bar.arrive` handoffs at different call sites defined? The text and the example of PTX ISA §9.7.15.1 disagree | every named-barrier handoff between roles | ask NVIDIA; synccheck accepts them |
| TensorRT-LLM's remark that `.tile` must be spelled out on tensor copies for sm_120 and sm_121 (`dma_sync_mma.h:75-78`) | every probe here writes it | assemble and run a copy without it |
| Accuracy of FP8, NVFP4 and INT4 on real models | `format_error.py` ranks single products only | model evaluation |
| Cause of wrong tiles (a) in the N = 128 tile of FlashInfer's swap-AB MoE kernel (FlashInfer `sm120_swapab/VENDOR.md:50-67`) and (b) in the 128 × 128 tile of its FP8 groupwise GEMM: 5 in 1,020,000 launches on an RTX PRO 6000 under Windows. FlashInfer #11006 blames the deferred TMA store of the epilogue; under Linux the deferred store gave 0 in ~4 million launches and the immediate one 1 in 2.04 million (FlashInfer issue #11181, open) | the same patterns may sit in other kernels | audit and stress those kernels; the epilogue path is not covered by `release_audit.py` |
| Hangs without a known cause: vLLM #77140 (four in 33 h, all GPUs busy at ~97 W, reopened); the later reports in vLLM #37431 (hours to days, GB10; its first report was the missing PDL wait of `cases.md` §2) | – | GPU core dump (`validation.md` §6) |
| On one RTX 5090 Laptop GPU a TF32 split-K kernel of cuBLASLt raised "Warp Barrier Arrival Mismatch": now an illegal access, now a hang (one report, NVIDIA forum 372787, not confirmed by NVIDIA; workaround `NVIDIA_TF32_OVERRIDE=0`) | baselines and fallbacks | – |

**Limits of the method.** Of toolkits newer than 13.2 only the assemblers (ptxas 13.4 and 13.5) and `compute-sanitizer`
(2026.3 and 2026.4) were used, with the driver 595.58. The installed toolkit, 13.2.51, is older than NVIDIA's fix for
nested thread divergence (`transfer.md` §6). Timings come from one machine with two RTX 5090s that differ by up to 10 %
themselves. Closed libraries (trtllm-gen, cuBLASLt, cuDNN) were judged from the outside.
