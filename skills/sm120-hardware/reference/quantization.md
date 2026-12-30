# Quantized kernels on sm_120

When to read: before choosing an operand format, packing operands or scales, or writing a conversion. §1 chooses, §2–4
cover operands, scales and output, §5 4-bit weights with BF16 activations, §6 numerics, §7 integers, FP6 and sparsity,
§8 what the libraries accept. Numbers without a source were measured on an RTX 5090 (`measured.md`); a number with a
project named is that project's report and was not repeated here (`sources.md` §2); **estimated** marks arithmetic on
rated or measured rates.

## 1. Which kind

All kinds need K-major A and B (`.row.col`), one warp, FP32 accumulators unless noted. Rates per clock per SM.

| Operands | Instruction | MAC/clk, GeForce / RTX PRO |
|---|---|---|
| FP8 × FP8, scales applied outside the MMA | GeForce: `kind::mxf8f6f4` with unit scales; RTX PRO: plain `f32.e4m3.e4m3.f32` | 1,024 / 1,024 |
| MXFP8 × MXFP8, MXFP8 × MXFP6 or MXFP4 | `m16n8k32 … kind::mxf8f6f4.block_scale.scale_vec::1X … ue8m0` | 1,024 / 1,024 |
| MXFP6 or MXFP4 on both sides, through the same kind | same | **512** / not known |
| MXFP4 × MXFP4 | `m16n8k64 … kind::mxf4.block_scale.scale_vec::2X … ue8m0` | 2,048 / 2,048 |
| NVFP4 × NVFP4 | `m16n8k64 … kind::mxf4nvf4.block_scale.scale_vec::4X … ue4m3` | 2,048 / 2,048 |
| INT8 × INT8 | `m16n8k32.row.col.s32.s8.s8.s32` | 1,024 / 1,024 |
| INT4 × INT4 or INT4 × INT8 | `ldmatrix … .s8.s4` (CUDA ≥ 13.4), then the `s8` MMA (§7) | 1,024 / not known |
| 4-bit weights, BF16 activations (W4A16) | dequantize (§5), then the `bf16` MMA | 256 / 512 |

**GeForce halves plain FP32-accumulating MMAs** (`SKILL.md` §0): hence the two instructions in the first row and the two
rates in the last. NVIDIA's RTX Blackwell whitepapers give half the RTX PRO rate for TF32, BF16, FP16 and plain FP8 with
FP32 accumulators and the full rate for FP4, FP16 accumulators and INT8; they have no row for block-scaled FP8. It runs
at the full rate on the RTX 5090 (measured) and on an RTX 5080, an RTX PRO 6000 Max-Q and an RTX PRO 4500
(CUTLASS #3732). In that issue NVIDIA calls the halving "a hardware characteristic specific to SM120" and gives no
reason.

**Rows at which the MMAs become the bound.** Reading the weights once from DRAM (1.7 TB/s) takes as long as the MMAs of
M rows at the rates of the two examples. Below that M a cheaper MMA gains nothing; fewer weight bytes do.

| Format | BF16 | FP8 weights, BF16 MMA | W4A16 | FP8 plain | FP8 4-cycle, MXFP8 | NVFP4 |
|---|---|---|---|---|---|---|
| M on an RTX 5090 | 146 | 73 | 39 | 144 | 230 | 261 |

For an RTX PRO 6000 the peak rates give ~80 for W4A16 (estimated). It fits what projects found: TensorRT-LLM runs W4A16
up to 32 or 64 rows on that board and NVFP4 × NVFP4 above (TensorRT-LLM
`qwen3_8_27b_nvfp4__sm_120__tp1/README.md:13-15`).

**Rounding error of one product** (`scripts/format_error.py`: relative L2 error of A Bᵀ, K = 4096, Gaussian data; and
with 8 of 4096 activation channels 30 times larger). It ranks formats; it says nothing about a model's accuracy.

| Format | A and B, Gaussian | A and B, outliers | B only |
|---|---|---|---|
| BF16 | 0.0024 | 0.0023 | 0.0017 |
| FP8 E4M3: one scale per tensor / FP32 per 128 / MXFP8 | 0.0375 / 0.0364 / 0.0376 | 0.0373 / 0.0300 / 0.0377 | 0.026 |
| INT8, one scale per tensor | 0.0167 | **0.1685** | 0.012 |
| MXFP6 E2M3 / E3M2 | 0.040 / 0.075 | 0.050 / 0.074 | 0.028 / 0.053 |
| NVFP4 / MXFP4 / INT4 with an FP32 scale per 32 | 0.135 / 0.163 / 0.138 | 0.128 / 0.186 / 0.158 | 0.095 / 0.116 / 0.097 |

- FP8 gains little from finer scales, because its exponent already covers the range; they matter for 4 bits and INT8.
- Quantizing only the weights costs 1/√2 of the error of quantizing both.

## 2. Operands

| Format | Values | Packing in registers | From memory |
|---|---|---|---|
| E4M3 | to ±448, NaN 0x7F | 1 per byte | bulk or tensor copy, `ldmatrix.b16` on byte pairs |
| E5M2 | to ±57,344, has infinity | 1 per byte | same |
| E2M1 | 0, 0.5, 1, 1.5, 2, 3, 4, 6 and negatives | `mxf4`, `mxf4nvf4`: 2 per byte, value 2 i in the low nibble. 8-bit kinds: 1 per byte in bits 5:2 | packed bytes like E4M3; for the 8-bit kinds `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B`, `ldmatrix.m8n16.x4.shared.b8x16.b4x16_p64`, then shift left by 2 |
| E2M3 (to 7.5), E3M2 (to 28) | | 1 per byte in bits 5:0 | `…16U6_ALIGN16B`, `ldmatrix.…b8x16.b6x16_p32` |

- **Low padding bits of FP4 in an 8-bit kind must be zero.** The kind has no idea of the type: a value with nonzero bits
  1:0 is read as FP6 (1.0 becomes 1.375).
- The two `ALIGN16B` map types need a box of exactly 128 values, `globalDim[0]` a multiple of 128, and base address and
  strides multiples of 32 bytes (comments of `cuTensorMapEncodeTiled` in `cuda.h`). The 4-bit type only loads, and
  leaves 8 bytes free after every 8 packed bytes (CUDA Driver API): a row of 128 values takes 128 bytes of shared
  memory, as many as FP8. The 4-bit operand saves DRAM and L2 traffic, not stage space.
- Copying packed FP4 for `mxf4nvf4` needs no special type: declare the map as bytes with K / 2 columns.

## 3. Scales

The MMA computes D = Σ (A · sA) (B · sB) + C with one scale per row or column and block of K.

| Kind | Scale type, block | Scale bytes per row and MMA | Selector byte | Scale bytes per operand byte |
|---|---|---|---|---|
| `mxf8f6f4` 1X | UE8M0, 32 | 1 | 0–3 | 1/32 (FP8), 1/16 (FP4) |
| `mxf4` 2X, `mxf4nvf4` 2X (CUTLASS emits the second for MXFP4) | UE8M0, 32 | 2 | 0 or 2 | 1/16 |
| `mxf4nvf4` 4X | UE4M3 (NVFP4) or, from CUDA 13.1, UE8M0; 16 | 4 | 0 | 1/8 |

- **UE8M0** is 2^(code − 127), 0xFF NaN: 0x7F is 1.0. **UE4M3** is E4M3 without a sign, 1.0 = 0x38, 2⁻⁹ to 448, 0
  allowed.
- **Which lane holds which scale:** the selector rule in `SKILL.md` §4. An MMA takes A's scales from 16 lanes and B's
  from 8, so one word loaded by every lane serves two row tiles of A or four column tiles of B. Write each scale
  register bare or in braces of its own and each selector pair in braces; a brace around a register with its selectors,
  or around all four operands, is a syntax error.
- **Flat or interleaved.** Checkpoints store scales flat, [rows][K / block]. CUTLASS and most kernels use sm_100's
  interleaved order, where 128 rows × 4 scales form 512 bytes; the byte of (row, block k) is at (FlashInfer
  `_moe_utils/moe_epilogue.py:34-41`; CUTLASS `detail/sm100_blockscaled_layout.hpp:48-59, 86-114`)

  `k % 4 + (row % 128) / 32 * 4 + (row % 32) * 16 + (k / 4) * 512 + (row / 128) * 128 * ceil4(K / block)`

  On sm_120 scales come through ordinary loads, so no hardware demands this order; what counts is that a stage's scales
  are one contiguous copy (in this order: one run per 128 rows, so two for a 256-row tile). It has two traps:
  - The number of scale blocks per row is padded to a multiple of 4. FlashInfer inferred the block size from the
    tensor's size and got 31 instead of 32 for K = 2880 (FlashInfer #2898).
  - Tiles of fewer than 128 rows still load whole 512-byte blocks: the rows beyond the matrix must exist.
- **Flat scales do not fit a tensor map.** It wants the box width and the row stride in multiples of 16 bytes (CUDA
  Driver API; "invalid value" otherwise), while the scales of one row and stage are 2–8 bytes, and a whole row of K =
  256 only 8. Fetch them with plain loads from idle producer warps, one row per lane and stage: `examples/w4a16_gemm.cu`
  does, and reaches 97–98 % of the MMA rate.
- **Load them with the stage** (`SKILL.md` §4): fetched one by one by the consumer warps they cost NVFP4 1.39×.
- **Unit scales for plain FP8:** all four selector operands from one register with 0x7F7F7F7F. No memory, no extra
  registers, bitwise identical to the plain MMA (measured for random values; CUTLASS #3732 also for NaN operand bytes
  and for accumulators that start at infinity or NaN). NVIDIA's convolution example on `main` has an opt-in switch for
  it (CUTLASS `blackwell_geforce/kernel/conv/dense_implicit_gemm_fprop.py:1232-1258`, after 4.9.1), and NVIDIA plans to
  document the pattern (CUTLASS #3732).
- **FP32 block scales (DeepSeek FP8, one per 128 values)** do not fit any scale operand. Accumulate one block of K in a
  second set of accumulators, multiply once by sA · sB, add to the result. Scaling once per block instead of after every
  MMA made CUTLASS's Ada-style blockwise kernel (example 94, built for sm_89) 1.75× faster on an RTX 5080 and no faster
  on an L40 (CUTLASS #3940, open). Our reading: FFMAs do not overlap with MMAs here (`SKILL.md` §3).

## 4. Conversions and output

All need `sm_120a` or `sm_120f` and convert two values per instruction (the first operand or upper half goes to the
upper byte or nibble). Rates are warp instructions per clock per SM.

| Conversion | PTX | Rate, latency |
|---|---|---|
| FP32, FP16 or BF16 → FP8 | `cvt.rn.satfinite.e4m3x2.{f32,f16x2,bf16x2}` | 1, 10 |
| FP32 → FP4 / FP6; from BF16 (PTX 9.1) | `cvt.rn.satfinite.{e2m1x2,e2m3x2,e3m2x2}.{f32,bf16x2}` | 1, 10 |
| FP32 or BF16 → UE8M0 | `cvt.{rp,rz}.satfinite.ue8m0x2.{f32,bf16x2}` | 1, 10 |
| FP8, FP4, FP6 → BF16 (PTX 9.2, CUDA 13.2) | `cvt.rn.bf16x2.{e4m3x2,e2m1x2,e2m3x2,…}` | 2, 6 |
| … times a UE8M0 scale per value | `cvt.rn.scaled::n2::ue8m0.bf16x2.{e4m3x2,e2m1x2,e2m3x2}` | 2, 6.5 |
| MXINT8 (S2F6: int8 / 64) → BF16, plain or times a UE8M0 scale; FP32 or BF16 → MXINT8 (PTX 9.1; `sm_120a` only, §7) | `cvt.rn{.scaled::n2::ue8m0}.bf16x2.s2f6x2`; `cvt.rn.satfinite.s2f6x2.{f32,bf16x2}` | 2, 6.5; 1, 10 |

- `.rn` rounds ties to even; `.satfinite` clamps to 448, 6, 7.5 or 28 and turns NaN into the format's NaN, or into its
  largest value where there is none (E4M3 and E2M1 checked for every BF16 input, `scripts/convert.cu`).
- FP4 operands live in `.b8` registers. With `.b16` ptxas says "Arguments mismatch".
- Not on sm_120: stochastic rounding `.rs`, scaled down-conversion `.scaled::n1`, UE5M3, packed FP8 × FP4 multiply
  (ptxas 13.2 and 13.5; PTX ISA 9.5 §9.7.10.24).

The functions below were run against a host model on 8,192 random blocks over eight decades, 0 errors:

```cpp
// w: eight packed FP4 values of one row, the first in the low nibble. b[i]: values 2 i (low half) and 2 i + 1.
__device__ void mxfp4_to_bf16(uint32_t w, uint32_t ue8m0, uint32_t (&b)[4]) {      // one UE8M0 byte per 32 values
  asm("{ .reg .b8 q0, q1, q2, q3; .reg .b16 s; mov.b32 {q0, q1, q2, q3}, %4; cvt.u16.u32 s, %5;"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0, q0, s; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %1, q1, s;"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %2, q2, s; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %3, q3, s; }"
      : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(w), "r"(ue8m0 * 0x0101u));
}
__device__ void nvfp4_to_bf16(uint32_t w, uint32_t e4m3, uint32_t (&b)[4]) {       // one E4M3 byte per 16 values
  asm("{ .reg .b8 q0, q1, q2, q3; .reg .b16 s; .reg .b32 f, v0, v1, v2, v3; mov.b32 {q0, q1, q2, q3}, %4;"
      "  cvt.u16.u32 s, %5; cvt.rn.bf16x2.e4m3x2 f, s;"
      "  cvt.rn.bf16x2.e2m1x2 v0, q0; mul.rn.bf16x2 %0, v0, f; cvt.rn.bf16x2.e2m1x2 v1, q1; mul.rn.bf16x2 %1, v1, f;"
      "  cvt.rn.bf16x2.e2m1x2 v2, q2; mul.rn.bf16x2 %2, v2, f; cvt.rn.bf16x2.e2m1x2 v3, q3; mul.rn.bf16x2 %3, v3, f; }"
      : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(w), "r"(e4m3 * 0x0101u));
}
// The scale byte of one block and the factor for its values. amax: largest magnitude of the block, clamped to >= 1e-10.
__device__ uint32_t mxfp8_scale(float amax, float& factor) {            // UE8M0: next power of two above amax / 448
  uint32_t e;
  asm("{ .reg .b16 h; cvt.rp.satfinite.ue8m0x2.f32 h, %1, %1; cvt.u32.u16 %0, h; }" : "=r"(e) : "f"(amax / 448.f));
  e &= 0xFF;
  factor = __uint_as_float((254 - e) << 23);                            // 2^(127 - e)
  return e;
}
__device__ uint32_t nvfp4_scale(float amax, float g, float& factor) {   // g: tensor scale, 6 * 448 / (amax of the tensor)
  uint32_t e; float s;
  asm("{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, %1, %1; cvt.u32.u16 %0, h; }" : "=r"(e) : "f"(amax / 6.f * g));
  e &= 0xFF;
  asm("{ .reg .b16 h, l, u; .reg .b32 v; cvt.u16.u32 h, %1; cvt.rn.f16x2.e4m3x2 v, h; mov.b32 {l, u}, v; cvt.f32.f16 %0, l; }"
      : "=f"(s) : "r"(e));
  factor = s == 0.f ? 0.f : g / s;
  return e;
}
__device__ uint32_t to_e4m3x4(float x0, float x1, float x2, float x3) {
  uint32_t r;
  asm("{ .reg .b16 l, h; cvt.rn.satfinite.e4m3x2.f32 l, %2, %1; cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;"
      "  mov.b32 %0, {l, h}; }"
      : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
```

- **UE8M0 scales round up** (`.rp`), or the largest value saturates. The constructors of `__nv_fp8_e8m0` in `cuda_fp8.h`
  do so since CUDA 12.8 Update 1, before that they rounded toward zero (CUDA release notes, 5066830). Take amax in FP32:
  rounding it to BF16 first can lose the last step.
- **Clamp amax.** Only amax == 0 was guarded in TensorRT-LLM's FP8 quantizer; a tiny amax gave an infinite factor and
  NaN output (FlashInfer #9380).
- **Stores.** A TMA store writes rows of 16 bytes: N a multiple of 16 for 8-bit output, 32 for 4-bit, 128 for FP6
  (CUTLASS `detail/layout.hpp:389-399`). NVFP4 output needs the amax of 16 neighbors in N before the first value can be
  written, so quantize from a staging buffer, or give each lane whole blocks (`kernel-design.md` §4).

## 5. 4-bit weights, BF16 activations

**What dequantization costs** inside a loop of `m16n8k16` MMAs that rebuilds every B fragment from packed words (8
warps, `scripts/w4a16.cu`); slowdown when 1 / 2 / 4 row tiles of 16 use each fragment:

| Route | 8-cycle MMA (BF16 on GeForce) | 4-cycle MMA |
|---|---|---|
| MXFP4, scaled `cvt` | 1.01 / 1.02 / 1.01 | 1.02 / 1.03 / 1.01 |
| NVFP4, `cvt` + `mul.bf16x2` | 1.06 / 1.03 / 1.02 | 1.10 / 1.03 / 1.01 |
| INT4, mask + `fma.bf16x2` | 1.07 / 1.02 / 1.01 | 1.21 / 1.10 / 1.02 |
| FP4 by shifts and masks + `mul.bf16x2` | 1.07 / 1.03 / 1.02 | 1.33 / 1.16 / 1.07 |

- **With CUDA 13.2 or newer use the conversion**, not the shifts. The 4-cycle column was measured with FP16 accumulators
  on GeForce; for BF16 on RTX PRO boards it is an estimate.
- **It also avoids an exponent trap.** The shift route yields value × 2⁻¹²⁶ and needs the factor scale × 2¹²⁶, which
  BF16 cannot hold for scale bytes above 128. FlashInfer's kernels carried weights at 2⁻¹¹⁹ until the end; for scale
  bytes below 121 they became subnormal and experts lost their contribution (FlashInfer #6317).
- **NVFP4 products are exact in BF16** for every pair of value and scale (checked here for all 65,536; FlashInfer
  `experimental/b12x/_lib/intrinsics.py:3160-3195` says so too).
- In use: sm_100 kernels of TensorRT-LLM (MXFP4, TensorRT-LLM `trtllmGen_fmha_export/trtllm/dev/Fp4Utils.h:508-528`) and
  vLLM (FP8, vLLM `deepseek_v41/nvidia/ops/swapab_decode_attn.py:400-424`) convert with the scaled form. On sm_120
  TensorRT-LLM's W4A16 GEMV converts NVFP4 with the plain form to FP16, `cvt.rn.f16x2.e2m1x2` (TensorRT-LLM
  `qwen3_8_27b_nvfp4__sm_120__tp1/csrc/nvfp4W4a16Gemv.cu:114-117`).
- **Share a fragment over two row tiles or more**, or put the weight in A, whose fragment serves many tokens.
- **FP16 MMA instead of BF16:** FlashInfer dequantizes to FP16 and converts the activations, for three more mantissa
  bits; it keeps a BF16 path for |A| above ~30,000 (FlashInfer `dense_gemm_bf16_fp4_sm12x.py:149-160`). Rates are equal
  with FP32 accumulators.
- **Pair K so that nothing has to be shuffled** (`examples/w4a16_gemm.cu`). One packed word of B expands to four BF16
  pairs that are consecutive in K, but lane t of an MMA needs pairs t and t + 4. K may be permuted if A and B agree: in
  a block of 32 values let word r of lane t in MMA step h (r, h = 0, 1) hold the pair 4 t + 2 h + r, that is values 8
  t + 4 h + 2 r and the next. For B these are b[2 h] and b[2 h + 1] of the functions above; for A words 2 h + r of the
  row's 16-byte chunk t, one plain 128-bit load instead of an `ldmatrix`.
- **Build each operand word once.** Taken straight from the 128-bit loads, ptxas copied the fragments anew for every
  MMA: 148 `MOV` per 64 MMAs, 2 % slower. Adding a zero that the compiler cannot see through ended it.
- **For large M** that example runs at 247 TFLOPS, 97–98 % of the BF16 MMA rate (128 × 128 tiles, K = 4,096).
- **For small M** it is a decode kernel (`kernel-design.md` §6): DRAM sets the time, so read each weight line once, in
  whole 128-byte lines, with ≥ 16 KB in flight per SM.

## 6. Numerics

- **Keep FP32 accumulators.** An FP16 accumulator has a relative error of 4 to 5 × 10⁻⁴ per MMA vs 1.6 × 10⁻⁷. On
  GeForce it doubles the rate of FP16 MMAs, and a proposal for attention training gains 1.24–1.27× that way, with
  0.74–0.97× the error of BF16 on captured data and 6.7–48× in constructed cases (FlashAttention #3283, open, RTX 5070
  Ti, a backward kernel with FP16 operands; no gain on RTX PRO). For FP8 the unit-scale form gives the same rate with
  FP32 accumulators.
- **No packed BF16 sums.** A chain of `fma.bf16x2` drops small terms between large ones that cancel (256 + 1 − 256).
  BF16 × BF16 products are exact in FP32: accumulate there (FlashInfer
  `specialized_moe_nvfp4_w4a16_sm120/moe_kernel.cu:300-306`).
- **Range of intermediates.** Squared ReLU exceeds FP16's 65,504: stage it in BF16 (FlashInfer
  `wide_prefill.cu:604-608`).
- **Attention probabilities in E4M3.** Scale P by 2⁸ before rounding, or the weights of long, flat rows fall below 2⁻¹⁰,
  half of the smallest E4M3 value, round to zero and the row loses mass (FlashInfer #6393).
- **Attention end to end,** relative L2 error of the output on Gaussian inputs: BF16 0.002, FP8 0.051–0.053, NVFP4 for
  QKᵀ with FP8 for PV 0.14, all NVFP4 0.19 (FlashInfer #5539, #5545).
- **A reference has to round where the kernel does.** A BF16 step between two layers, a BF16 output before the routing
  weight is applied and the BF16 rounding of each weighted contribution are part of the definition; a reference without
  them could reject correct kernels (FlashInfer #7527).
- **Changing the split of K** changes the order of FP32 additions and so the last bits (`kernel-design.md` §5); INT8
  sums are exact in INT32.

## 7. INT8, INT4, FP6, sparsity

- **INT8** is fast (4 cycles, 27 latency) and exact to INT32, but needs a scale per tensor or per channel, which
  outliers break (§1). Hardware needs `sm_120` only, no `a`. NVIDIA answered a request for an sm_120 INT8 builder in
  CUTLASS with "not planned/supported in SM120" (CUTLASS #2717, closed). SGLang runs INT8 through CUTLASS 2.x `mma.sync`
  kernels with its sm_89 tile table; a proposal moves M > 256 to three stages, so that two CTAs fit per SM, and to 128 ×
  256 × 64 tiles for M ≥ 6,144 (SGLang `convrot_int8/convrot_int8_entry.cuh`, SGLang #48321, open). The old cuBLAS int8
  API returns "not supported" on sm_120 (bitsandbytes `agents/testing_guide.md:95`); use cuBLASLt.
- **MXINT8** (a signed byte divided by 64, times a UE8M0 block scale) has no MMA kind but converts natively:
  `cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2` dequantizes two values per instruction, exactly, at the rate of the FP8
  conversion (`scripts/convert.cu`; PTX ISA §9.7.10.24). `sm_120a` and `sm_121a` only: an `sm_120f` build lacks it.
- **INT4.** The `u4` / `s4` MMA compiles to two INT8 ones plus shifts and does a third to a half of INT8's MACs per
  clock: 349 with 8 warps, 512 with 32. With CUDA ≥ 13.4, `ldmatrix.sync.aligned.m8n16.x4.shared.s8.s4` expands packed
  signed 4-bit values to INT8 while it loads (a row is 8 source bytes, the first value in the low nibble), at the rate
  of a `.b16` `ldmatrix`. The `s8` MMA then computes INT4 × INT4 or INT4 × INT8 exactly at 4 cycles: 1,016 MAC per clock
  fed from shared memory, with half the shared-memory bytes for the 4-bit operand (PTX ISA §9.7.16.5.15; measured with
  ptxas 13.5.79, `scripts/int4.cu`, `measured.md` §5 and §6; not measured on RTX PRO). It needs `sm_120a` or `sm_120f`.
  With an older toolkit, or for 4-bit weights under BF16 activations, use W4A16 (§5).
- **FP6** has the footprint of FP8 in shared memory. MXFP8 × MXFP6 runs at the full rate; two FP6 operands run at half
  rate on GeForce.
- **2:4 sparsity.** `mma.sp::ordered_metadata` takes twice the K of the dense MMA at the same cycles and latency, for
  every kind (`measured.md` §6; timed, values not checked). A's registers hold the two nonzeros of each group of four, a
  metadata register their positions, ascending. Sparse BF16, FP8, `mxf8f6f4` and INT8 assemble for `sm_120f`; sparse
  `mxf4` and `mxf4nvf4` need `sm_120a` or `sm_121a` (PTX ISA §9.7.16.6.3; assembled here). No kernel that feeds it from
  shared memory was built for this skill.

## 8. What the libraries accept

At the versions and commits of `sources.md` §2.

- **CUTLASS C++** (paths under `include/cutlass/gemm/collective/builders/`): scale type and block size of A and B must
  match (`sm120_blockscaled_mma_builder.inl:89-95`); A row-major, B column-major, cluster 1 (`:99, :104`); by default
  two FP4 operands select `mxf4nvf4`, all other mixes `mxf8f6f4` with UE8M0 and blocks of 32 (`sm1xx_common.inl:541-689,
  732-821`). Plain mixes with FP4 or FP6 need K tiles that are multiples of 128 (`:359-361`). Documented tiles: 128 ×
  128 and 256 × 128 for 4-bit pairs, up to 128 × 128 for 8-bit ones
  (`media/docs/cpp/blackwell_functionality.md:688-724`); the block-scaled builders also take N tiles of 8 to 64 since
  4.5 and 4.6 (`CHANGELOG.md`). No builder for BF16, FP16 or INT8.
- **CuTe DSL:** `MmaMXF8Op`, `MmaMXF4Op` and `MmaMXF4NVF4Op` for equal types, `MmaMXF8F6F4Op` for FP8 × FP4 mixes; no
  FP6. `sf_byte_id` sets the selector byte, so that one packed register serves several K blocks (CUTLASS
  `cute/nvgpu/warp/mma.py:436-960`).
- **Triton** (native since 3.6 on 12.0 and 3.8 on 12.1; conditions of `main`): `tl.dot_scaled` lowers to the
  block-scaled MMA if the kernel has no cluster, both scales are present and of one type, and the operands are FP8 × FP8
  or FP4 × FP4. FP4 has to be packed along K (other packings crashed the compiler before 3.9), and on `main` a K tile
  needs ≥ 32 bytes. Otherwise it silently computes in BF16 (Triton `AccelerateMatmul.cpp:842-949`). End to end in vLLM
  on an RTX 5090, MXFP8 Llama-3-8B took 44.5 s natively and 76.4 s emulated; plain FP8 42.8 s (Triton, commit
  `001ec4b25`). FP8 × FP4 is still emulated; a native path gained 1.40× on an RTX PRO 6000 (Triton #13404, open).
- **cuBLASLt** used the block-scaled opcode for FP8 on an RTX 5080 (CUTLASS #3732).
- A table that says sm_120 lacks FP8 block scaling is out of date (`sources.md` §3).
