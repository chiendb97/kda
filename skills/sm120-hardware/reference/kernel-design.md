# Kernel design for sm_120

When to read: before writing or restructuring a kernel. §1 picks the tile, §2–5 the CTA and the schedule, §6–8 cover
decode, attention and MoE, §9 the order in which to optimize. Numbers without a source were measured on an RTX 5090
(`measured.md`) or are arithmetic on them; a number with a project named is that project's report on the board given and
was not repeated here (`sources.md` §2).

## 1. Budget first

Take one CTA per SM and an output tile of M rows × N columns. Let b be the bytes of K per row (K × 2, 1 or ½), s the
scale bytes per operand byte (0; MXFP8 1/32; MXFP4 1/16; NVFP4 1/8) and c the cycles per MMA (8 or 4, `SKILL.md` §3).

| Bound | Per tile |
|---|---|
| Tensor cores | M N b c / 4096 cycles (each m16n8 MMA consumes 32 bytes of K per row, whatever the type) |
| Waves | whole tiles take ceil(T / S) rounds for T tiles on S SMs, not T / S: 512 tiles on 170 SMs lose 25 % of the SMs' time. Another tile shape, or tiles cut across CTAs (§5), removes the difference |
| Delivery | (M + N) b (1 + s) bytes against 7.4 TB/s from L2 or 1.7 TB/s from DRAM, shared by all SMs |
| Shared-memory port | (W (m + n) + M + N) b (1 + s) / 128 cycles for W consumer warps with tiles of m × n: every warp reads its own rows, TMA writes each once |
| Exponentials, `rsqrt` | count / 16 cycles; overlaps with MMAs. FFMA work at full rate does not (`measured.md` §8) |
| Clock | what the chip holds under this load, not the boost clock: RTX 5090 GEMMs 2.0–2.2 GHz for 4-cycle kinds, 2.7 for BF16; an RTX PRO 6000 Server 2.15 of 2.43 GHz (Colfax Research) |

The first two bounds decide the tile: at full MMA rate an SM consumes 4096 (1 + s) / (c H) bytes per clock, H = M N /
(M + N).

| Tile M × N | H | Bytes per clock per SM, c = 8 / 4, times (1 + s) | Stages of 64 B of K that fit: FP8 or BF16 / MXFP8 / NVFP4 | of 128 B | FP32 accumulators, share of the register file |
|---|---|---|---|---|---|
| 64 × 64 | 32 | 16 / 32 | 12 / 11 / 10 | 6 / 5 / 5 | 6 % |
| 128 × 64 | 43 | 12 / 24 | 8 / 7 / 7 | 4 / 3 / 3 | 13 % |
| 128 × 128 | 64 | 8 / 16 | 6 / 5 / 5 | 3 / 2 / 2 | 25 % |
| 192 × 128 | 77 | 6.7 / 13.3 | 4 / 4 / 4 | 2 / 2 / 2 | 38 % |
| 256 × 128 | 85 | 6 / 12 | 4 / 3 / 3 | 2 / 1 / 1 | 50 % |

(Stages within 101,376 B, block scales and 16 B of barriers per stage included, nothing left for an epilogue buffer.)

- **8-cycle kinds: 128 × 128.** The examples run at 97–98 % of the MMA rate.
- **4-cycle kinds: 256 × 128, or 192 × 128.** Against 128 × 128 the example gained 10–12 % held at the power cap and
  10–11 % in bursts (NVFP4 18 %): 4–7 points of MMA rate, the rest clock (held: a quarter to 60 % of the gain), because
  fewer bytes cost less power. Accumulators set the ceiling: they live in registers, and 256 × 256 would need all of
  them. Colfax Research: 192 × 128 with 12 consumer warps gained 40+ TFLOPS at 16k³ and 32k³ although only two stages
  fit, and 186 at 2k³, where it also removed a second wave (RTX PRO 6000 Server).
- **At the power cap fewer cycles are not less time.** FlashInfer's 12-warp NVFP4 attention needs 8 % fewer cycles on an
  RTX 5090 and loses 7 % of the clock: +4.5 to −3.3 % (FlashInfer #6060). Decide by time held at the cap, not by cycles
  or ncu.
- **From DRAM no tile is enough.** 1.7 TB/s is 4.8 B per clock per SM at 2.1 GHz, 40 % of what a 256 × 128 tile consumes
  with a 4-cycle kind. One operand has to be reused from L2: §5.
- **Example.** NVFP4, 4352 × 5120 × 16384, 170 SMs: 44.6 M MMAs × 4 / 170 = 1.05 M cycles, 422 µs at 2.48 GHz. Operands
  with 128 × 128 tiles 3.21 GB = 434 µs at 7.4 TB/s; with 256 × 128 2.41 GB = 325 µs. Measured in bursts: 547 and 463
  µs. Two bounds that are close add up in part (1.26 ×); one that is 23 % below the other costs less (1.10 ×).

## 2. The CTA

**Roles.** Pick from this table; every row keeps one CTA per SM.

| Form | Threads | Registers per thread | Use |
|---|---|---|---|
| 8 consumer warps + producer warpgroup | 384 | 232 / 40, 224 / 56, 216 / 72, 192 / 120 | default for large tiles; idle producer warps can load scales or run the epilogue |
| 8 warps, warp 0 also issues TMA | 256 | 255 | simplest. FP8 kept 0.92–0.93 of the MMA rate this way; NVFP4 0.84–0.88, and 0.92–0.96 with a producer warpgroup (FlashInfer #6475, both boards) |
| 4 consumer + 4 others | 256 | 255 | tiles up to 64 × 64 |
| 12 consumer + 4 producer | 512 | 160 / 32 | 192 × 128 tiles (warp tile 32 × 64); the split is arithmetic, not measured here |
| 8 consumer + 8 others | 512 | 184 / 72 | many helper roles (FlashInfer `sm120_nvfp4_split`) |

- The pool is what the CTA got at launch, and ptxas grants 512 / ceil(warps / 4) registers per thread. For 8 + 4 warps
  that makes 2 × consumer + producer ≤ 504; for 12 + 4, 3 × consumer + producer ≤ 512.
- A consumer warp with a tile of 64 × 64 holds 128 accumulator registers, 32 for one 32-byte step of A and B, and 2–8 of
  scales. 168 registers spill, 232 do not.
- **Compute loop state after the roles split.** Tile, step and limits computed once before the split and used on both
  paths were spilled although each path had its own exit (4–40 bytes, 0.7 % slower).
- Warp grid: tiles of 32 × 32 or larger per warp keep a 4-cycle MMA fed; 16 × 32 with 8 warps loses 12 %. Splitting
  along both M and N halves the B loads: DeepGEMM went from 8 × 1 to 4 × 2 warps (M × N) and FP4 from 1,138 to 1,278
  TFLOPS on its best shape, +3 to +5 % on two others (DeepGEMM `2c75b45`; the series was tuned on an RTX PRO 6000).
- Two CTAs per SM (≤ 49 KB and ≤ 128 registers × 256 threads each) suit work bound by DRAM latency, not by the MMA.

**Ring.** With S stages, S − 1 are in flight while one is consumed, so (S − 1) × cycles per stage must cover a copy:
565–950 cycles for 4–16 KB from L2, 1,400–1,650 from DRAM. Keep ≥ 1,000 cycles of MMA per stage (a 128 × 128 tile with
64 B of K has 1,024 at c = 4) and at least three stages. Halving the K of a stage to double the stage count gained 5–6 %
in DeepGEMM at M = 4096 and lost below M ≈ 2048 (DeepGEMM `e965b96`).

**Shared memory.** Everything counts against 101,376 B: stages, scales, barriers, epilogue buffer. FlashInfer's 128 ×
128 NVFP4 kernel uses it to the byte: 1,024 + 5 × 18,432 + 2 × 4,096 (FlashInfer `sm12x_cute/raw.py:1220-1238`). Rows
that `ldmatrix` reads must not share a bank (`SKILL.md` §4): where no swizzle fits, pad each row by 16 bytes, as SGLang
does for 128-byte rows (`sm120_nvfp4_moe_mtp_mma.cuh:99-100`) and FlashInfer for 448-byte ones
(`kv_cache_traits.cuh:222-233`).

## 3. Main loop

The skeleton below was compiled and run (BF16, bitwise equal to `examples/gemm.cu`, no spills). `load`, `multiply` and
`store` are the `ldmatrix`, MMA and store code of the example.

```cpp
#include <cuda/ptx>
namespace ptx = cuda::ptx;

// full[s]: one arrival plus the bytes of the stage; empty[s]: one arrival per consumer thread. KB: bytes of K per row and stage
template <int STAGES, int TM, int TN, int KB>
__global__ void __launch_bounds__(384, 1) ring(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
                                               float* D, int N, int mt, int tiles, int nstage) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int STAGE = (TM + TN) * KB;
  uint64_t *full = (uint64_t*)(sm + STAGES * STAGE), *empty = full + STAGES;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { ptx::mbarrier_init(&full[s], 1); ptx::mbarrier_init(&empty[s], 8 * 32); }
    ptx::fence_mbarrier_init(ptx::sem_release, ptx::scope_cluster);
  }
  __syncthreads();                                              // before any arrive, wait or copy (contract 1)
  int s = 0; uint32_t phase = 0;                                // ring position; runs on across tiles
  auto wait = [](uint64_t* b, uint32_t p) { while (!ptx::mbarrier_try_wait_parity(b, p)) {} };
  auto next = [&] { if (++s == STAGES) { s = 0; phase ^= 1; } };

  if (warp >= 8) {                                              // producer warpgroup, with its own path to the exit
    ptx::setmaxnreg_dec(ptx::n32_t<40>{});                      // all four warps, before their roles diverge (contract 5)
    int filled = 0;
    for (int tile = blockIdx.x; warp == 8 && tile < tiles; tile += gridDim.x)
      for (int k = 0; k < nstage; ++k, next()) {
        if (filled < STAGES) ++filled; else wait(&empty[s], phase ^ 1);
        if (ptx::elect_sync(~0u)) {
          const int32_t a[2] = {k * KB, tile % mt * TM}, b[2] = {k * KB, tile / mt * TN};
          ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, &full[s], STAGE);
          ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global, sm + s * STAGE, &mapA, a, &full[s]);
          ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global, sm + s * STAGE + TM * KB, &mapB, b, &full[s]);
        }
        __syncwarp();
      }
    __barrier_sync(0);                                          // the roles meet at two call sites (contract 7)
    return;
  }
  ptx::setmaxnreg_inc(ptx::n32_t<232>{});
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    Accumulators acc{};
    for (int k = 0; k < nstage; ++k, next()) {
      wait(&full[s], phase);
      const Fragments f = load(sm + s * STAGE, warp, lane);     // ldmatrix of the whole stage
      ptx::fence_proxy_async(ptx::space_shared);                // every reading thread, after its last load (contract 6)
      ptx::mbarrier_arrive(ptx::sem_release, ptx::scope_cta, ptx::space_shared, &empty[s]);
      multiply(acc, f);                                         // mma.sync, operands already in registers
    }
    store(acc, D, N, tile % mt * TM, tile / mt * TN, warp, lane);
  }
  __barrier_sync(0);
}
```

- Release a stage right after its last load, not after its last MMA: the copy into it then overlaps the MMAs.
- The ring position runs on across tiles, so the producer loads the next tile during the epilogue.
- Load each stage's block scales with its operands (`SKILL.md` §4), once per stage or per scale block. Reading them once
  per four K blocks, taking their bytes with compile-time indices and hoisting the swizzle state cut DeepGEMM's loop
  from 587 to 469 instructions (DeepGEMM `ed129ae`).
- Both roles leave through a barrier of the whole CTA, each at its own call site: `__barrier_sync(0)`, not
  `__syncthreads()` (`SKILL.md` contract 7).
- Use compile-time indices for scale selectors and unroll the MMA loop: the selectors are immediates.
- `ldmatrix.x4` for B as well: two 8-column tiles per instruction (DeepGEMM `e34354a`).

## 4. Epilogue

- **Straight from the accumulators to global memory** (the example): no shared memory, simplest, right for large K. The
  consumer warps stand still meanwhile: at K = 4,096 instead of 16,384 the NVFP4 example falls from 1,578 to 1,371
  TFLOPS.
- **Through a staging buffer:** `stmatrix`, proxy fence by every writer, barrier, then a spare warp issues the TMA store
  or quantizes. The consumer warps go on with the next tile. FlashInfer gained 0.9 % (RTX PRO 6000) and 1.4 % (RTX 5090)
  in the geometric mean with 2 × 4 KB, about the size of its noise band (FlashInfer #6196).
- **Keep the buffer small.** A 64-row sub-tile instead of the full 128 rows freed a stage in DeepGEMM; with
  `ldmatrix.x4` for B FP4 went from 1,024 to 1,091 and from 1,101 to 1,211 TFLOPS (DeepGEMM `e34354a`).
- **Fused bias, activation and output quantization** in the epilogue: −21 to −62 % time at M = 1,984–31,744. At M ≤ 128
  the fused kernel, which has only an unswapped 128 × 128 tile, was 5–22 % faster than separate steps on that tile and
  3–51 % slower than the best small-M kernel followed by separate steps (FlashInfer #10125, RTX PRO 6000).
- Atomic or first-come reductions in the epilogue are not bitwise repeatable, not even in graph replay
  (FlashInfer #7405).

## 5. Schedule

- **Grid.** One persistent CTA per SM: grid = min(SMs, tiles), tile += gridDim. Query the SM count: 12.0 boards have 20
  (RTX 5050, 2,560 CUDA cores) to 188 SMs, among them, as reported, RTX 5060 Ti 36, RTX PRO 4500 82 and RTX PRO
  5000 110. The number of waves, ceil(tiles / SMs), sets the time of small problems. Compare tile shapes by waves × time
  per tile, not by tile size: FlashInfer uses waves × (M + 48), a fixed cost of 48 rows per tile (FlashInfer
  `blackwell_sm12x/_moe_utils/heuristic.py:18-28`).
- **Remove a wave** with another tile or another grid. 768 FC2 tiles: a grid of 188 CTAs (5 waves) 95.9 µs, the
  FC1-sized grid of 128 CTAs (6 waves) 107.1 µs (FlashInfer `blackwell_sm12x/moe_w4a16_kernel.py:6159-6164`). A proposed
  rule for vLLM's FP8 tiles: 256 rows only if 11 × waves₂₅₆ < 6 × waves₁₂₈; a plain threshold of M > 512 was up to 80 %
  slower at some sizes (vLLM #77091, open; tuned on 188 SMs, and 9–14 % slower on GB10 for one shape, where memory
  decides).
- **Cut tiles to fill the last wave** (`examples/w4a16_gemm.cu`). Lay the work out as a line of units, each one tile by
  64 values of K, and give every CTA an equal range of units. With at least one tile's worth per CTA a tile is cut at
  most once: its tail is the first work of one CTA, its head the last of the CTA before. Whoever finishes first leaves
  its FP32 sums in global memory and raises a flag with a release exchange; whoever finds the flag adds them and writes
  the output. Nobody waits, so an ordinary launch will do, and since each cut tile is one addition of two fixed parts
  the result repeats bitwise. 2048 × 4096 × 4096 on 170 SMs: 0.279 ms instead of 0.367 with whole tiles, 97 % of the MMA
  rate of all SMs. Cost: two slots of 64 KB per CTA. Launches that may overlap need a workspace each.
- **Raster order.** Tiles that run at the same time should share the larger operand. Keep a group of rows of A of about
  half the L2 and stream B once per group: DRAM bytes = A + B × ceil(rows / group). With 64 M-tiles per group (44 MB of
  A) a 154 MB weight was read 5 times instead of 19: −2.3 to −7.0 % time on an RTX 5090 (FlashInfer #6196). Walk along N
  when M ≥ N: −16 % for MXFP8 16384 × 2560 × 6144 and up to −23 % for NVFP4 on an RTX PRO 5000 (110 SMs), 3–4 % in the
  geometric mean (FlashInfer #11024). Not when both operands exceed L2: on GB10, NVFP4 4096 × 4096 × 12288 took 2.59 ms
  along M, 5.46 along N and 1.55 in groups of 32 M-tiles (the same thread). CUTLASS: `max_swizzle_size` 8 when the
  weight exceeds L2, up to 3.3× on GB10; where L2 holds the weight its default order is faster (vLLM
  `scaled_mm_blockwise_sm120_fp8.cu:9-22`).
- **Split K when tiles leave SMs idle.** FlashInfer's BF16 × FP4 fallback splits when 2 × tiles ≤ SMs for M > 1 and K ≥
  2,048, otherwise when 3 × tiles ≤ SMs: M = 8, 4096 × 4096 16 → 10 µs on 188 SMs (FlashInfer #9962). DeepGEMM when
  tiles < SMs / 2, up to ~75 % of the SMs, with 64 × 64 tiles: 31 → 8.5 µs, cuBLAS 8.3 (DeepGEMM `e589be3`). More than 8
  slices never won (FlashInfer #9731). CUTLASS Stream-K for a second, partial wave: 1.28–1.31× on 36 SMs
  (FlashInfer #10174). Partial results change the summation order, hence the bits, and must be reduced in a fixed order
  to repeat.
- **Uneven tiles.** Cluster launch control or one CTA per tile (`SKILL.md` §3). For equal tiles static round robin is
  best.
- **Launch.** Merge short kernels into one persistent launch: each launch costs 0.7–0.8 µs, 0.5 with PDL.

## 6. Small M (decode)

The weights have to be read once: time ≥ bytes / 1.7 TB/s, plus ~2 µs. A 4096 × 4096 FP8 weight takes 9.9 µs.

- **Put the weight in the A slot** (swap A and B): an output tile then covers 128 rows of weight and only the tokens
  there are. FlashInfer's FP8 GEMM: 128 × 32 up to M = 32, 128 × 64 up to 192 while it needs no more waves, then 128 ×
  128; the old 128 × 128 for all M was 1.59–1.88× slower at 1–32 tokens (FlashInfer #9464, RTX PRO 6000 held at 300 W).
- **Skip shared memory.** With K permuted alike in A and B inside a scale group, one `ld.global.v8.b32` per lane brings
  eight rows of 128 contiguous bytes, the B fragments of four FP8 MMAs (A: two loads). On an RTX PRO 6000, over 28
  allow-listed decode shapes with M = 1–32: 3.0× faster than FlashInfer's cuTile backend and 6.8× than its CUTLASS
  kernel of that time, the single 128 × 128 tile; at M = 32 the two widest weights lost to vLLM's kernel. Against the
  swap-AB tiles above it took 0.3–1.04× of their time on 36 SMs, and 1.4× at 32 × 2048 × 4096 (FlashInfer #9571, #10546,
  `specialized_gemm_fp8_blockwise_sm120/a003_tuned.cuh:1-14`).
- **Read whole 128-byte lines.** Half lines cost about a third of the DRAM bandwidth (FlashInfer
  `decode_kernel.cuh:11-14`, RTX PRO 6000). Keep ≥ 16 KB in flight per SM; use more CTAs per SM if one cannot.
- **Cache hints:** weights `L1::no_allocate` or evict-first, activations evict-last in L1; prefetch weight rows 128
  bytes ahead into L2 (FlashInfer `a003_kernel.cuh:35-66`, `a003_tuned.cuh:42-57`, `sm120_mxfp4_mega_moe.cuh:90-93`).
- **One to four tokens:** FFMA kernels beat the best tensor-core pipeline of a 512-expert FP8 MoE by 3.4× at one token
  and 1.3–2.1× at four, and lost at eight tokens that share their experts: 38 vs 29 µs (FlashInfer
  `docs/frost_low_latency_moe.md:963-987`; with repeated operands. With L2 evicted: 1.8× at one token, 1.2–1.3× at four,
  0.91× at eight).
- Merge neighboring matrices that serve the same tokens into one launch.

## 7. Attention

Per score (query row × key) with head dimension d and FP8: 1/16 MMA for d = 128 (QKᵀ and PV together), 1/32 for d = 64,
and one exponential.

| Cycles per score per SM | FP8, c = 4 | FP8 plain, c = 8 | BF16, c = 8 | NVFP4, c = 4 | Exponential |
|---|---|---|---|---|---|
| d = 128 | 0.25 | 0.5 | 1.0 | 0.125 | 0.0625 |
| d = 64 | 0.125 | 0.25 | 0.5 | 0.0625 | 0.0625 |

- **Exponentials do not bind** except for NVFP4 at small d: per clock per SM the tensor cores do four times fewer FP8
  MACs than on sm_90 and eight times fewer than on sm_100, MUFU is as fast, and it overlaps MMAs freely. Tricks that
  save exponentials gain little here, and FFMA polynomials compete with the MMAs: 0.81–0.97× in FlashInfer's NVFP4
  kernel (FlashInfer #5629).
- **The softmax chain binds.** Per tile each warp alternates a burst of MMAs with a longer dependent FP32 phase, which
  only the other warps' MMAs can fill. FP8 reaches ~84 % of the tensor pipe (FlashInfer #5539); NVFP4 ~58 %: 246
  registers allow only 8 warps, each with 1,400 cycles of MMA vs 2,700 of softmax and quantization of P
  (FlashInfer #5629).
- **Forms.** 8 warps in ping-pong is the common one. 8 QK/softmax warps + 4 PV warps were 3–6 % faster (whole operator)
  on the RTX PRO 6000 for mean segments of 1,536 to 16,383 tokens; above that the 8-warp kernel won again, and on the
  RTX 5090 the gain was not reliable (§1, FlashInfer #6060, #6068).
- **Precision.** Relative L2 error of the output on Gaussian inputs: BF16 0.002, FP8 0.051–0.053, NVFP4 QKᵀ with FP8 PV
  0.14, all NVFP4 0.19 (FlashInfer #5539, #5545). Scale P by 2⁸ before rounding it to E4M3, or long, diffuse rows lose
  mass (FlashInfer #6393). Details in `quantization.md` §6.
- **Speed, 56 heads × 128, one segment of 33,472 tokens.** BF16 84.6 / 139.0 ms (RTX PRO 6000 / 5090), FP8 46.5 / 72.7
  with the plain MMA and 48.2 / 52.7 with unit scales, NVFP4 38.4 / 41.7 (FlashInfer #5539, #5545, #7289).
- **Few queries, many keys:** split the key range over idle SMs and merge; pack the heads that share a key head into one
  tile: 1.02 ms → 42 µs for 8 queries × 32,776 keys (FlashInfer #6393).

## 8. Mixture of experts

- **One persistent grid for both layers.** Hand out FC1 tiles from an atomic counter, FC2 tiles only when FC1's are
  gone: every FC1 tile a consumer waits for is then owned by a running CTA, so no cooperative launch is needed
  (FlashInfer `moe_nvfp4_w4a16.py:793-800`). TensorRT-LLM's MoE layer went from 101 / 296 / 697 / 1,320 to 27 / 170 /
  516 / 1,098 µs at 1 / 8 / 32 / 128 rows with that, a one-launch router and new expert kernels (TensorRT-LLM #24188,
  RTX PRO 6000).
- **Do not run empty tiles.** DeepGEMM computed the padding of experts without tokens: 304 → 169 µs after skipping them
  in producer and consumer alike (DeepGEMM `8130c43`). M tiles of 64 instead of 128 in decode: 57 → 37 µs (DeepGEMM
  `1c50fbc`).
- **Gather token rows with `tile::gather4`**, not one copy per row (`SKILL.md` §3).
- **Token tile:** 32 up to 28 rows per expert, 64 from 30 to 63, 128 beyond (FlashInfer `legacy_heuristic.py:505-513`,
  110 SMs).
- **Gated units:** interleave the gate and up weights in blocks of 8 rows, so that one thread's accumulators hold both
  factors of the same outputs and SwiGLU runs in registers (FlashInfer #5521).
- **W4A16 or W4A4:** up to ~40 rows per expert on an RTX 5090 reading the weights takes longer than BF16 MMAs, beyond
  that FP4 activations pay for their quantization pass (`quantization.md` §1, §5). TensorRT-LLM routes the dense
  projections of one model by rows per step: W4A16 up to 32 or 64 rows, NVFP4 activations above (TensorRT-LLM
  `qwen3_8_27b_nvfp4__sm_120__tp1/README.md:13-15`).
- Grid barriers and flags between CTAs: contracts 3, 8 and 9.

## 9. Order of work

1. Write the bounds of §1 for the real shapes, and measure the reference at the clock inside its kernel.
2. Get the ring correct with one stage size, no epilogue tricks, and the audit of `validation.md` §2 clean.
3. No spills, `setmaxnreg` present in the SASS (`USETMAXREG`), no call to `__cuda_syscall_cp_async_bulk`, synccheck
   clean.
4. 4-cycle MMA form on GeForce (`SKILL.md` §3): the largest single gain for FP8, 1.4–1.6× in bursts here, about 1.3× at
   the power cap in FlashInfer's attention (FlashInfer #5963, #6475).
5. Tile and raster order for this SM count and L2 size, then stage count.
6. Scales inside the TMA stage; fewer loads per MMA; early release.
7. Epilogue: smaller buffer, spare warps.
8. Full waves: another tile, tiles cut across CTAs or split K (§5); launches merged.

Not worth it on sm_120, measured here: multicast and distributed shared memory (copies over a hundred times slower);
packed `fma.f32x2` instead of scalar FFMA (slower). Reported as not worth it: more than 8 K slices (FlashInfer #9731);
FFMA exponentials, power-of-two scales for P, smaller key tiles with more CTAs in NVFP4 attention (FlashInfer #5629); a
raster group of 32 instead of 16 for NVFP4 (FlashInfer #6196); INT8 tiles with 5 stages and one CTA per SM instead of 3
stages and two (SGLang #48321: 393 vs 371 µs).
