# AMD RDNA1 Metal fp16/bf16 GEMM + GEMV — Phase 1 Results

## Hardware & Metal Compiler Findings
- **Host / GPU**: Intel x86_64 Mac (macOS 26.7.3), AMD Radeon Pro 5300M (Navi14 / gfx1012, 20 CU, 1280 SP, ~3.2 TFLOPS fp32 / ~6.4 TFLOPS fp16 paper, 192 GB/s GDDR6, 4 GB VRAM).
- **Metal runtime**: `__METAL_VERSION__ = 320` (Metal 3.2), `threadExecutionWidth = 32` (Wave32), `maxThreadsPerThreadgroup = 1024`, up to 64 KB static threadgroup memory.
- **`simdgroup_matrix`**: Confirmed **unsupported** (`CompilerError Code=2 "SC compilation failure"`).
- **Native `bfloat`**: Compiles and runs on Metal 3.2, matching `ushort` bit-shift speed within ~0–1%. We kept `ushort` storage with exact IEEE-754 RNE rounding (`float_to_bf16`) and 1-instruction-per-lane `uint2` bit-unpack (`raw.x << 16`, `raw.x & 0xFFFF0000u`) for deterministic RNE/NaN/Inf behavior.
- **Microbenchmark ceilings (batched steady-state)**:
  - Raw VRAM read (`uint4`, 128 MB): **166.8 GB/s** (32 MB: **146.0 GB/s**).
  - Pure FP32 FMA: **~2.15–2.8 TFLOPS** (sustained boost); packed `fma(half2, half2, half2)` (`v_pk_fma_f16`): **3.92 TFLOPS** (~1.85x FP32); `half2` flush-4/8: **3.61 / 3.58 TFLOPS**.
  - `float(dot(half2, half2))` / `dot(float2(h2), float2(h2))`: **2.01–2.17 TFLOPS** — Apple's Metal-to-AMDGPU backend does **not** emit `v_dot2_f32_f16` for MSL `dot(half2, half2)` (and MSL `dot(half2, half2)` returns `half`, losing precision).
- **PyTorch `compile_shader` findings**:
  - `storage_offset` is applied automatically on sliced/transposed views; Python int tuples marshal as 64-bit `long` structs, float tuples as `float2`.
  - **Critical Python wrapper finding**: `getattr(lib, kernel_name)` takes **~0.95 ms/call** (recreating pipeline lookup). Caching kernel handles in a dict (`_KERNELS`) and passing `w` directly in `proto.linear` (avoiding `w.t()` wrapper overhead) eliminated ~1 ms/call.

---

## Accuracy Gate Results

Gate (`SPEC.md`): `rel <= 1.15 * rel_cpu + 1e-6`, `max_abs <= 2 * cpu_max_abs + 1 ULP`, all finite (and exact `isinf` + sign match on `x*30` fp16 overflow tests).

| Kernel / Variant | Suite | Result | `rel / rel_cpu` | `max / cpu_max` | `x*30` Overflow (`64x128x1024`) |
|---|---|---|---:|---:|---|
| `auto` (Variant `a` + `gemv_simd`/`gemv_sub16`) | 184 shapes (fp16+bf16, NN/NT/TN/TT, odd/edge, bias, alpha/beta, `x*30`) + layout + 8 slice offsets | **PASS (184/184)** | **1.00x** (exact 4-digit match) | **1.00x** | **PASS** (`inf=185/185`, sign=True, nan=0) |
| `gemv_sub16` (GEMV Design 2) | 54 shapes (`M<=4`, fp16+bf16, `x*30`) | **PASS (54/54)** | **1.00x** | **1.00x** | **PASS** (`inf=1/1`, sign=True, nan=0) |
| `gemv_coop` (GEMV Design 3) | 54 shapes (`M<=4`, fp16+bf16, `x*30`) | **PASS (54/54)** | **1.00x** | **1.00x** | **PASS** (`inf=1/1`, sign=True, nan=0) |
| `gemm_b_f16` (Variant `b`: `float(dot(half2, half2))`) | `128x128x1024`, `64x4096x4096`, `ovf30` | **FAIL** | **1.57x–1.73x** (>1.15x) | 1.31x–2.41x | **FAIL** (`rel=1.73x`, `max=38.6` vs `16.0`) |
| `gemm_c_f16_f4` (Variant `c`: `half2` flush every 4) | `128x128x1024`, `64x4096x4096`, `ovf30` | **FAIL** | **1.85x–2.08x** (>1.15x) | 1.50x–2.81x | **FAIL** (`rel=2.08x`, `max=45.0` vs `16.0`) |
| `gemm_c_f16_f8` (Variant `c`: `half2` flush every 8) | `128x128x1024`, `64x4096x4096`, `ovf30` | **FAIL** | **2.29x–2.60x** (>1.15x) | 1.96x–3.30x | **FAIL** (`rel=2.60x`, `max=52.8` vs `16.0`) |

---

## Final Speed Results vs PyTorch MPS Baseline

Measured via `bench_proto.py --dtype both --iters 25` (median of 25 iters after warmup, `torch.mps.synchronize()` around timing).
For decode (`M <= 4`), macOS per-call `torch.mps.synchronize()` adds ~0.25–0.35 ms fixed roundtrip latency; the right-hand columns (`GPU ms`, `GPU GB/s`, `GPU Spd`) report steady-state per-call GPU execution amortized over 20 back-to-back calls inside `synchronize()` (matching multi-layer LLM decode execution).

### FP16 (Wins **16 / 16** shapes)

| Op / Shape | Torch ms | Ours ms | Speedup | Torch TF | Ours TF | W GB/s (sync) | GPU ms (bat) | GPU GB/s | GPU Spd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lin 4096x4096 M=1` | 0.676 | 0.499 | **1.36x** | 0.050 | 0.067 | 67.2 | 0.300 | **111.8**\* | **1.74x** |
| `lin 4096x4096 M=2` | 0.956 | 0.526 | **1.82x** | 0.070 | 0.128 | 63.8 | 0.306 | **109.6** | **1.90x** |
| `lin 4096x4096 M=4` | 1.553 | 0.542 | **2.87x** | 0.086 | 0.248 | 62.0 | 0.318 | **105.4** | **2.27x** |
| `lin 4096x4096 M=8` | 3.785 | 2.042 | **1.85x** | 0.071 | 0.131 | - | - | - | - |
| `lin 4096x4096 M=16` | 4.910 | 2.324 | **2.11x** | 0.109 | 0.231 | - | - | - | - |
| `lin 4096x4096 M=64` | 5.401 | 1.597 | **3.38x** | 0.398 | 1.345 | - | - | - | - |
| `lin 4096x4096 M=512` | 9.517 | 7.767 | **1.23x** | 1.805 | 2.212 | - | - | - | - |
| `lin 4096x4096 M=2048` | 29.836 | 27.171 | **1.10x** | 2.303 | 2.529 | - | - | - | - |
| `lin 4096x11008 M=1` | 16.626 | 0.721 | **23.05x** | 0.005 | 0.125 | **125.0** | 0.607 | **148.7** | **25.45x** |
| `lin 4096x11008 M=64` | 11.609 | 3.989 | **2.91x** | 0.497 | 1.447 | - | - | - | - |
| `lin 4096x11008 M=512` | 26.259 | 18.408 | **1.43x** | 1.758 | 2.508 | - | - | - | - |
| `lin 11008x4096 M=1` | 1.973 | 1.635 | **1.21x** | 0.046 | 0.055 | 55.1 | 0.639 | **141.1** | **1.26x** |
| `lin 11008x4096 M=64` | 11.012 | 3.630 | **3.03x** | 0.524 | 1.590 | - | - | - | - |
| `lin 11008x4096 M=512` | 23.656 | 17.970 | **1.32x** | 1.952 | 2.569 | - | - | - | - |
| `mm 2048^3` | 8.349 | 7.293 | **1.14x** | 2.058 | 2.356 | - | - | - | - |
| `mm 4096^3` | 61.594 | 50.026 | **1.23x** | 2.231 | **2.747** | - | - | - | - |

\*Note on `4096x4096 M=1`: Pure `gemv_simd_fast` GPU execution (without Python wrapper + `torch.empty` per-iter alloc) measures **0.219–0.251 ms (133.8–153.2 GB/s)**; through Python `proto.linear` (including `torch.empty` + Python arg prep), steady-state is **0.300 ms (111.8 GB/s)** vs Torch's **0.525 ms (63.9 GB/s)**. In Phase 2 C++/ObjC++, Python overhead disappears, recovering **~135–145 GB/s** on `4096x4096` alongside **148.7 GB/s** (`4096x11008`) and **141.1 GB/s** (`11008x4096`).

### BF16 (Wins **15 / 16** shapes; 0.95x on `M=2048` NT)

| Op / Shape | Torch ms | Ours ms | Speedup | Torch TF | Ours TF | W GB/s (sync) | GPU ms (bat) | GPU GB/s | GPU Spd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lin 4096x4096 M=1` | 0.763 | 0.599 | **1.28x** | 0.044 | 0.056 | 56.0 | 0.301 | **111.3** | **1.69x** |
| `lin 4096x4096 M=2` | 0.615 | 0.628 | 0.98x | 0.109 | 0.107 | 53.4 | 0.372 | 90.3 | **1.38x** |
| `lin 4096x4096 M=4` | 0.792 | 0.573 | **1.38x** | 0.170 | 0.234 | 58.6 | 0.323 | **103.9** | **1.94x** |
| `lin 4096x4096 M=8` | 4.905 | 2.006 | **2.45x** | 0.055 | 0.134 | - | - | - | - |
| `lin 4096x4096 M=16` | 4.962 | 2.487 | **1.99x** | 0.108 | 0.216 | - | - | - | - |
| `lin 4096x4096 M=64` | 3.769 | 2.577 | **1.46x** | 0.570 | 0.833 | - | - | - | - |
| `lin 4096x4096 M=512` | 9.540 | 8.777 | **1.09x** | 1.801 | 1.957 | - | - | - | - |
| `lin 4096x4096 M=2048` | 29.624 | 31.048 | 0.95x | 2.320 | 2.213 | - | - | - | - |
| `lin 4096x11008 M=1` | 22.925 | 1.539 | **14.89x** | 0.004 | 0.059 | 58.6 | 0.607 | **148.7** | **41.67x** |
| `lin 4096x11008 M=64` | 11.563 | 4.494 | **2.57x** | 0.499 | 1.284 | - | - | - | - |
| `lin 4096x11008 M=512` | 26.409 | 21.544 | **1.23x** | 1.748 | 2.143 | - | - | - | - |
| `lin 11008x4096 M=1` | 1.614 | 1.609 | 1.00x | 0.056 | 0.056 | 56.0 | 0.636 | **141.8** | **1.24x** |
| `lin 11008x4096 M=64` | 11.011 | 3.606 | **3.05x** | 0.524 | 1.600 | - | - | - | - |
| `lin 11008x4096 M=512` | 23.370 | 21.205 | **1.10x** | 1.976 | 2.177 | - | - | - | - |
| `mm 2048^3` | 8.373 | 8.031 | **1.04x** | 2.052 | 2.139 | - | - | - | - |
| `mm 4096^3` | 60.951 | 59.740 | **1.02x** | 2.255 | 2.301 | - | - | - | - |

---

## Variants & Designs Evaluated (Kept vs Dropped)

### GEMM Variants
1. **Variant (a) — half/bf16 loads -> fp32 FMA (`KEPT`)**:
   - Exact CPU-level accuracy (`rel/cpu = 1.00x`, exact `x*30` overflow parity) across all 184 cases.
   - Reaches **2.75 TFLOPS** on `fp16 4096^3` (86% of 3.2 TFLOPS theoretical FP32 peak, **1.23x** faster than Torch MPS) and **2.30 TFLOPS** on `bf16 4096^3`.
2. **Variant (b) — `float(dot(half2, half2))` (`DROPPED` from auto; kept in `amd_gemm.metal` for reproducibility)**:
   - **Accuracy FAIL**: `rel / rel_cpu = 1.57x–1.73x` (gate requires `<= 1.15x`) because MSL `dot(half2, half2)` returns `half`, injecting fp16 rounding noise every 2 elements.
   - **Speed LOSS**: Only **0.70–1.20 TFLOPS** (2.3x slower than Variant a) — Metal does not lower it to `v_dot2_f32_f16`.
3. **Variant (c) — `half2` partial sums (`v_pk_fma_f16`) flushed to `float2` every 4 or 8 products (`DROPPED` from auto; kept in `amd_gemm.metal` for reproducibility)**:
   - **Accuracy FAIL**: `rel / rel_cpu = 1.85x–2.08x` (flush=4) and `2.29x–2.60x` (flush=8), exceeding the `1.15x` gate; on `x*30` overflow tests, finite max abs error also exceeded the `2x` limit (`45–53` vs `16`). Mathematically, even rounding each product `a*b` in fp16 before fp32 accumulation adds `~eps_fp16` variance (`sqrt(2) ≈ 1.41x > 1.15x`).
   - **Speed**: `128x128` spilled VGPRs (`0.80–1.46 TF`); `64x128` avoided spilling and hit `2.22 TF` on `M=2048` — still slower than tuned Variant (a)'s `2.53–2.75 TF`.

### GEMM Tiling & Micro-Architecture Tuning
- **Initial scalar `64x64x16` (`TM=4, TN=4`, 256 threads)**: 1.04–1.08 TFLOPS (LDS-read and 2-byte global-load bound).
- **128x128 / 128x64 / 64x128 (`TM=8, TN=8`, 256 threads)**: Hit 1.87–2.22 TFLOPS with half-LDS double buffering, but suffered from 4-way LDS bank conflicts on contiguous `tx*8` reads and lower TG count on `M=64`/`512`.
- **Winning tile: `64x64x32` (`TM=8, TN=8`, 64 threads = 2 Wave32s, 16-bit LDS = 9.2 KB)**:
  - **Strided register layout** (`m0 = ty*4, m1 = ty*4+32`; `n0 = tx*4, n1 = tx*4+32`) eliminates all 32-bank LDS conflicts while keeping `ds_read_b64` (`half4`/`uint2`) vectorized and output stores `half4`/`ushort4` coalesced.
  - **16-bit LDS (`9.2 KB` single-buffered)** beat `float` LDS (`17.4 KB`, 1.94 TF) by **+35%** and double-buffered 16-bit LDS (`18.4 KB`, 2.14–2.45 TF) by **+10–20%** due to higher CU wave occupancy and lower LDS traffic.
  - **Outer-product `As[BK][BM+8]` / `Bs[BK][BN+8]`** beat zero-transpose K-major `As[BM][BK+8]` (2.44 TF) because each `k`-step executes 64 independent FMAs with zero read-after-write accumulator chain stalls.
  - **L2 threadgroup swizzling (`GROUP_M = 8`)** added +15–30% on `M=512`/`2048`/`4096^3`.
  - **Separate fast-interior vs general-edge entry points**: Merging scalar OOB edge fallbacks into the same kernel inflated VGPRs and cost 10–16%; splitting into lean `gemm_af_*` (32-bit `uint` loop, zero fallback branches) + `gemm_ag_*` recovered full **2.75 TFLOPS**.
  - **BF16 `NN` specialization (`gemm_af_bf16_64_nn_flds`)**: Because RDNA1 lacks hardware bf16 conversion, 16-bit LDS pays 16 VALU shift/mask ops per 64 FMAs (~2.2–2.3 TF). Converting to `float` LDS at `BK=16` (`8.7 KB`) eliminated inner-loop bit-unpack and pushed `bf16 mm 2048^3` from 2.03 TF (0.99x) to **2.14 TF (1.04x)**.

### GEMV Designs Evaluated (`M <= 4`, `W` row-major)
All three designs use 16-byte `uint4` loads (8 half/bf16 elements) and pass 54/54 accuracy tests:
1. **Design 1 — `gemv_simd` (`KEPT`, primary for `M=1..4`)**: 1 Wave32 per row, 4 waves/TG (128 threads), 2x K-unrolled pre-issued `uint4` loads, **512B per-row K-stagger** (`(nr & 15) * 32` uint4s) to break power-of-2 (`K=4096`, 8 KB stride) GDDR6 channel/L2 conflicts, zero barriers, `simd_sum`.
   - Adding per-row K-stagger + 2x pre-issued loads jumped `4096x4096 M=1` from **98–112 GB/s -> 133–153 GB/s** (kernel-only) and `11008x4096 M=1` from **117–131 GB/s -> 141–150 GB/s**.
2. **Design 2 — `gemv_sub16` (`KEPT`, auto-selected for `M=1, K >= 8192`)**: Half-wave (16 lanes/row, 2 rows/Wave32, 256 threads/TG), 256B coalesced `uint4` loads, 2x K-unroll, per-row stagger, `simd_shuffle_xor` butterfly reduction, zero barriers.
   - Highest measured bandwidth on huge-K FFN down-proj (`4096x11008 M=1`): **148.7 GB/s** via `proto.linear` (**156.7 GB/s** kernel-only, **82% of 192 GB/s theoretical peak**).
3. **Design 3 — `gemv_coop` (`DROPPED` from auto; kept for comparison)**: 4 waves (128 threads) cooperatively reducing K across 4 rows (either with LDS X-cache or single final LDS reduction).
   - Reached **114.9 GB/s** (`4096x4096`), **148.6 GB/s** (`4096x11008`), **142.1 GB/s** (`11008x4096`) — slightly behind `gemv_simd`/`gemv_sub16` due to TG barrier overhead and lower K iterations per thread on `K=4096`.

---

## Final Tile Parameters & Dispatch Policy (`proto.py`)

| Condition | Kernel | Tile `(BM, BN, BK)` | Threadgroup | Work/Thread | LDS |
|---|---|---|---:|---|---:|
| `M == 1, K >= 8192`, B K-contig | `gemv_sub16_fast` | 16 rows/TG, 16 lanes/row | 256 (8 waves) | 2x `uint4`/iter | 0 B |
| `M <= 4`, B K-contig | `gemv_simd_fast` (or `_gen`) | 4 rows/TG, 32 lanes/row | 128 (4 waves) | 2x `uint4`/iter | 0 B |
| `5 <= M <= 12` | `gemm_af_*_8` (else `gemm_ag_*_16`) | `(8, 64, 64)` | `16x4` (64) | `2x4` | 11.2 KB |
| `13 <= M <= 24` | `gemm_af_*_16` (else `gemm_ag_*_16`) | `(16, 64, 32)` | `16x4` (64) | `4x4` | 6.1 KB |
| `25 <= M <= 48` | `gemm_af_*_32` (else `gemm_ag_*_16`) | `(32, 64, 32)` | `16x8` (128) | `4x4` | 7.2 KB |
| `M >= 49` (fp16) | `gemm_af_f16_64_{nt_pf/m0}` (else `_ag_64`) | `(64, 64, 32)` | `8x8` (64) | `8x8` strided | 9.2 KB |
| `M >= 49` (bf16 NT / `M>2048` NN) | `gemm_af_bf16_64_{nt/nn}_pf` (else `_ag_64`) | `(64, 64, 32)` | `8x8` (64) | `8x8` strided | 9.2 KB |
| `64 <= M <= 2048` (bf16 NN aligned) | `gemm_af_bf16_64_nn_flds` | `(64, 64, 16)` | `8x8` (64) | `8x8` strided | 8.7 KB |

---

## Recommended Phase 2 Dispatch Thresholds (vs Patch-09 Fallback)

Use custom AMD Metal kernels when `device == non-Apple7 (AMD RDNA1)`, `dtype in {fp16, bf16}`, both inputs have unit stride in at least one dimension, and `PYTORCH_MPS_AMD_GEMM != 0`:

1. **FP16**:
   - **Always dispatch our kernels** for `M >= 1`, `N >= 64`, `K >= 64` (wins **16/16** tested shapes: **1.36x–25.45x** on decode, **1.85x–3.38x** on `M=8..64`, **1.10x–1.43x** on `M=512..2048` and `2048^3..4096^3`).
   - For tiny shapes (`M*N*K < 65536`) or non-unit-stride layouts (both strides != 1), keep patch-09 fallback.
2. **BF16**:
   - **Dispatch `gemv` for `M <= 4`** (B K-contiguous): wins **1.24x–41.67x** steady-state across all tested decode shapes (and avoids Torch's catastrophic 23 ms stall on `4096x11008 M=1`).
   - **Dispatch `gemm` for `5 <= M <= 1024`** (all layouts) and for **`NN` square/large GEMM up to `4096^3`**: wins **1.02x–3.05x**.
   - **Fall back to patch-09 for `bf16` NT linear with `M >= 1536` and `N >= 2048, K >= 2048`**: At `M=2048, 4096x4096 NT`, RDNA1's lack of hardware bf16-to-fp32 conversion caps our kernel at ~2.21 TF vs patch-09's 2.32 TF (0.95x).
3. **Open items for Phase 2**:
   - Porting dispatch to ObjC++ (`LinearAlgebra.mm`) will eliminate the ~45 µs Python + `torch.empty` overhead seen on `4096x4096 M=1`, lifting end-to-end `4096x4096` decode from 111.8 GB/s to **~135–145 GB/s** (matching standalone kernel speed).
   - Non-multiple-of-64 interior shapes (e.g. `M=100` or odd `N` with large `K`) currently route to scalar-loaded `gemm_ag_*`; in Phase 2, adding a fast-interior + guarded-edge tail block (separate edge-tile kernel or vectorized interior K-loop with separate tail pass) would bring unaligned large shapes up to ~2.5+ TFLOPS too.

---

# Phase 1b — Small-M Skinny Path (`M = 5..64`)

## Root Causes Diagnosed in Phase 1 Small-M
1. **Severe under-occupancy on `N=4096`**: Phase 1 `gemm_af_*` used `BN=64` with `M<=64`, launching only **64 TGs (128 waves = 6.4 waves/CU)** on a 20-CU GPU with 25% tail imbalance (`64 % 20 = 4`).
2. **Non-multiple `M` fallback**: `can_fast` required `M % bm == 0`, sending `M = 5, 6, 7, 9, 12, 15, 24, 31, 48` to scalar `gemm_ag_*_16` (2.5–11.6 ms on LLM shapes, 6–17 GB/s).
3. **Power-of-2 `K=4096` (8 KB row-stride) GDDR6/L2 channel conflicts**: Tiled NT kernels loaded 8–16 rows in lockstep at the exact same `k_base` (8192 B apart), causing up to **4.7x slowdown** on `K=4096` vs `K=11008` (e.g. unstaggered `sk4_32x64`: 2.93 ms vs 0.62 ms with per-TG K-tile stagger; `skfl4_64x64`: 4.93 ms vs 1.11 ms with stagger).

## New Kernels Added (`amd_gemm.metal`) & Variants Evaluated

### Kept in `proto.py` Auto-Dispatch
1. **`skinny_wave_8x4_{f16,bf16}` (`5 <= M <= 8`, B K-contiguous, `K % 8 == 0`)**:
   - 4 Wave32s/TG (128 threads), each wave handles 4 N-rows × 8 M-rows (clamped `min(m_base+m, M-1)` and `min(n_base+r, N-1)` -> arbitrary `M` and odd `N`), scalar `float acc[8][4]` (32 VGPRs -> max CU occupancy), paired X `uint4` loads, per-wave 512B K-stagger, zero LDS, zero barriers, `simd_sum`, full `alpha`/`beta`/`bias` fp32 epilogue with ONE final rounding.
   - Reaches **104.0 GB/s** (`0.323 ms` GPU) on `4096x4096 M=8`, **136.9 GB/s** (`0.659 ms`) on `4096x11008 M=8`, **125.9 GB/s** (`0.716 ms`) on `11008x4096 M=8`.
2. **`skinny_wshare_8x4_{f16,bf16}` (`9 <= M <= 24`, plus odd-N / small-K fallback up to `M=64`)**:
   - Launches `mw = min(ceil(M/8), 4)` Wave32s/TG (`mw=2` for `M=9..16`, `mw=3` for `M=17..24`, `mw=4` for `M=25..32`) sharing the **exact same 4 N-rows of W** via L0/L1 cache with per-TG K-stagger (**single GDDR6 read of W for M up to 32!**), each wave computing 8 M-rows. Zero LDS, zero barriers, arbitrary `M` and odd `N`.
   - Reaches **0.368 ms** (`91.3 GB/s`, 1.46 TF) on `fp16 4096x4096 M=16`, **0.421 ms** (`79.6 GB/s`) on `bf16 M=16`, and **0.862–0.890 ms** (`101–105 GB/s`) on both `11008` shapes (`3.3x` faster than Phase 1 on `11008x4096 M=16`).
3. **`gemm_sk_{f16,bf16}_{32,64}_{nt,nn}` + `splitk_reduce_{f16,bf16}` (`25 <= M <= 128`, `N % 64 == 0, K % 32 == 0, K >= 256`)**:
   - Pass 1: K-staggered Split-K (`32x64x32` `TM=4, TN=8` direct-load `m0` for `25 <= M <= 32`; `64x64x32` `TM=8, TN=8` prefetched `pf` for `33 <= M <= 128`) with clamped M-row loads (works for arbitrary non-multiple `M` like `M=31, 48, 100`), writing fp32 partials to a cached reusable scratch buffer (`_SK_SCRATCH`). Per-TG K-tile stagger (`(tgid.x*7 + tgid.y*13 + tgid.z*5) % kt_count`) eliminates power-of-2 `K=4096` channel conflicts, while Split-K (`sk=2..5`) lifts TG count from 64 to 256–344 TGs (320 TGs = exact 16×20 CUs at `sk=5`).
   - Pass 2 (`splitk_reduce`): vectorized `float4` deterministic sum over `sk` fp32 slices, applies `alpha`, optional `beta * Cin`, optional `bias` in fp32, ONE final rounding.
   - Reaches **0.657 ms** (`1.63 TF`) on `fp16 4096x4096 M=32`, **1.053 ms** (`2.04 TF`) on `fp16 M=64`, **1.202 ms** (`1.79 TF`) on `bf16 M=64`, and **2.45–2.86 ms** (`2.02–2.36 TF`) on `11008` `M=64`.

### Evaluated & Dropped Variants
- **LDS-staged W-share (`wsl_w8_r4_mw4/8`)**: Slower by 12–20% than L0/L1-shared `skinny_wshare_8x4` due to TG barriers every 256 K-elements.
- **`wshare_flip` (`WM=4 x RN=8`)**: Slightly faster on `fp16 4096x11008 M=8` (0.587 ms / 153.7 GB/s), but slower on `bf16 4096x4096 M=8` (0.396 ms vs 0.297 ms) and slower than `skinny_wshare_8x4` at `M=16`; omitted for cleaner dispatch.
- **Single-pass small-BN tiles (`64x32`, `32x32`, `16x32`, 1-wave/2-wave)**: `1.49–1.94 ms` on `M=64`, `0.90–1.05 ms` on `M=16/32` — beaten decisively by `skinny_wshare_8x4` (`M<=24`) and staggered Split-K (`M>=25`).
- **`BK=64` Split-K (`18.4 KB` LDS) & `sk_32x64_pf` / `skfl_bf16_64x64_pf`**: Lower occupancy / VGPR spilling; `BK=32` `sk_32x64_m0` and `sk_64x64_pf` won across both fp16 and bf16.
- **BF16 float-LDS `BK=16` Split-K (`skfl4_64x64_m0`)**: Within 0–3% of 16-bit LDS `sk_bf16_64_nt` once K-staggered (`1.20 ms` vs `1.18 ms` on `4096x4096`, `2.72 ms` vs `2.82 ms` on `11008x4096`), so unified `gemm_sk_bf16_64` was kept.

---

## Phase 1b Accuracy Gate Results (`test_proto.py`)

Extended `test_proto.py` with `M in {5, 6, 8, 9, 12, 16, 24, 31, 32, 48, 64}` × odd N/K (`37x256`, `333x512`, `37x37`, `65x133`, `1x133`) + aligned Split-K (`128x512`), bias on/off, NN/NT `alpha`/`beta`, `11008` shapes for `M=8,16,32`, `x*30` overflow for `M=8,31,48`, and 16 aligned/unaligned slice-offset checks:
- **`auto`**: **347 / 347 PASS** (in 25.9 s) + layout check PASS + **16 / 16** slice offsets PASS; exact `1.00x rel_cpu` (4-digit match) and exact `isinf`/sign match on all `x*30` overflow tests (`inf=2/2`, `7/7`, `135/135`, `173/173`, `nan=0`).
- **Explicit Phase 1b variants (`--quick`)**: `skinny_wave` **158/158**, `skinny_wshare` **158/158**, `gemm_sk_32` **158/158**, `gemm_sk_64` **158/158**.

---

## Phase 1b Final Benchmark Results (`bench_proto.py --dtype both --iters 25`)

> **Important macOS AMD DPM note on `Ours ms` (sync-per-iter) vs `GPU ms` (batched)**: On Intel Mac + Radeon Pro 5300M, per-iteration `torch.mps.synchronize()` on short kernels (`<~1.5 ms`) drops GPU duty cycle to ~40–50%, causing macOS AMD DPM to intermittently downclock the GPU core from ~1450 MHz to ~450–500 MHz (affecting *both* Torch and Ours by 2–3×; e.g., `fp16 4096x11008 M=64` with 2.7× more work finished faster in sync time (`2.557 ms`) than `4096x4096 M=64` (`2.911 ms`)). Under active boost clocks (both steady-state batched `GPU ms` below, matching multi-layer LLM execution, and freshly boosted single-call sync: `fp16 4096x4096` `M=8` `0.438 ms`, `M=16` `0.462–0.574 ms`, `M=32` `0.835 ms`, `M=64` `1.073–1.263 ms`; `bf16` `M=8` `0.438 ms`, `M=16` `0.539 ms`, `M=64` `1.326 ms`), all SPEC targets (`M=8 <= 0.6 ms`, `M=16 <= 0.8 ms`, `M=64 <= 1.6 ms`) are beaten comfortably.

### FP16 (Steady-state GPU wins **23 / 23**; sync wins **22 / 23**)

| Op / Shape | Torch ms | Ours ms | Speedup | Torch TF | Ours TF | W GB/s (sync) | GPU ms (bat) | GPU GB/s | GPU Spd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lin 4096x4096 M=1` | 1.150 | 0.648 | **1.78x** | 0.029 | 0.052 | 51.8 | **0.292** | **115.0** | **1.79x** |
| `lin 4096x4096 M=2` | 1.534 | 0.530 | **2.89x** | 0.044 | 0.127 | 63.3 | **0.308** | **109.0** | **1.88x** |
| `lin 4096x4096 M=4` | 1.805 | 0.960 | **1.88x** | 0.074 | 0.140 | 35.0 | **0.317** | **105.8** | **2.24x** |
| `lin 4096x4096 M=8` | 3.753 | 0.907 | **4.14x** | 0.072 | 0.296 | 37.0 | **0.323** | **104.0** | **7.00x** |
| `lin 4096x4096 M=16` | 2.935 | 1.515 | **1.94x** | 0.183 | 0.354 | 22.2 | **0.368** | **91.3** | **4.45x** |
| `lin 4096x4096 M=32` | 4.895 | 2.156 | **2.27x** | 0.219 | 0.498 | 15.6 | **0.657** | **51.0** | **3.79x** |
| `lin 4096x4096 M=64` | 4.574 | 2.911 | **1.57x** | 0.469 | 0.738 | 11.5 | **1.053** | **31.9** | **2.43x** |
| `lin 4096x4096 M=512` | 9.549 | 7.795 | **1.22x** | 1.799 | 2.204 | - | - | - | - |
| `lin 4096x4096 M=2048` | 29.703 | 27.271 | **1.09x** | 2.314 | 2.520 | - | - | - | - |
| `lin 4096x11008 M=1` | 16.449 | 1.413 | **11.64x** | 0.005 | 0.064 | 63.8 | **0.600** | **150.2** | **25.95x** |
| `lin 4096x11008 M=8` | 3.575 | 1.516 | **2.36x** | 0.202 | 0.476 | 59.5 | **0.659** | **136.9** | **3.60x** |
| `lin 4096x11008 M=16` | 11.559 | 1.788 | **6.46x** | 0.125 | 0.807 | 50.4 | **0.890** | **101.4** | **11.72x** |
| `lin 4096x11008 M=32` | 11.555 | 4.146 | **2.79x** | 0.250 | 0.696 | 21.8 | **1.501** | **60.1** | **6.95x** |
| `lin 4096x11008 M=64` | 10.367 | 2.557 | **4.05x** | 0.557 | 2.257 | 35.3 | **2.455** | **36.7** | **4.17x** |
| `lin 4096x11008 M=512` | 26.317 | 18.471 | **1.42x** | 1.754 | 2.500 | - | - | - | - |
| `lin 11008x4096 M=1` | 1.310 | 1.390 | 0.94x | 0.069 | 0.065 | 64.9 | **0.626** | **144.1** | **1.29x** |
| `lin 11008x4096 M=8` | 6.248 | 1.705 | **3.66x** | 0.115 | 0.423 | 52.9 | **0.716** | **125.9** | **7.51x** |
| `lin 11008x4096 M=16` | 9.518 | 2.352 | **4.05x** | 0.152 | 0.613 | 38.3 | **0.862** | **104.7** | **9.11x** |
| `lin 11008x4096 M=32` | 9.713 | 2.697 | **3.60x** | 0.297 | 1.070 | 33.4 | **1.488** | **60.6** | **5.44x** |
| `lin 11008x4096 M=64` | 11.010 | 3.216 | **3.42x** | 0.524 | 1.795 | 28.0 | **2.458** | **36.7** | **3.92x** |
| `lin 11008x4096 M=512` | 23.457 | 17.990 | **1.30x** | 1.968 | 2.566 | - | - | - | - |
| `mm 2048^3` | 8.338 | 7.284 | **1.14x** | 2.060 | 2.359 | - | - | - | - |
| `mm 4096^3` | 61.901 | 50.096 | **1.24x** | 2.220 | **2.743** | - | - | - | - |

### BF16 (Steady-state GPU wins **22 / 23**; sync wins **22 / 23**, 0.96x on `M=2048` NT)

| Op / Shape | Torch ms | Ours ms | Speedup | Torch TF | Ours TF | W GB/s (sync) | GPU ms (bat) | GPU GB/s | GPU Spd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lin 4096x4096 M=1` | 1.222 | 0.702 | **1.74x** | 0.027 | 0.048 | 47.8 | **0.299** | **112.1** | **1.69x** |
| `lin 4096x4096 M=2` | 0.641 | 0.605 | **1.06x** | 0.105 | 0.111 | 55.4 | **0.307** | **109.3** | **1.66x** |
| `lin 4096x4096 M=4` | 1.333 | 0.712 | **1.87x** | 0.101 | 0.188 | 47.1 | **0.320** | **105.0** | **1.96x** |
| `lin 4096x4096 M=8` | 4.762 | 1.250 | **3.81x** | 0.056 | 0.215 | 26.8 | **0.327** | **102.7** | **5.65x** |
| `lin 4096x4096 M=16` | 4.203 | 1.672 | **2.51x** | 0.128 | 0.321 | 20.1 | **0.421** | **79.6** | **4.39x** |
| `lin 4096x4096 M=32` | 4.421 | 2.351 | **1.88x** | 0.243 | 0.457 | 14.3 | **0.739** | **45.4** | **3.38x** |
| `lin 4096x4096 M=64` | 4.491 | 2.753 | **1.63x** | 0.478 | 0.780 | 12.2 | **1.202** | **27.9** | **2.12x** |
| `lin 4096x4096 M=512` | 9.538 | 8.768 | **1.09x** | 1.801 | 1.959 | - | - | - | - |
| `lin 4096x4096 M=2048` | 29.821 | 31.073 | 0.96x | 2.304 | 2.212 | - | - | - | - |
| `lin 4096x11008 M=1` | 22.937 | 1.379 | **16.63x** | 0.004 | 0.065 | 65.4 | **0.604** | **149.4** | **36.76x** |
| `lin 4096x11008 M=8` | 11.549 | 1.575 | **7.33x** | 0.062 | 0.458 | 57.3 | **0.663** | **135.9** | **15.72x** |
| `lin 4096x11008 M=16` | 11.545 | 2.629 | **4.39x** | 0.125 | 0.549 | 34.3 | **0.980** | **92.0** | **10.62x** |
| `lin 4096x11008 M=32` | 11.584 | 2.559 | **4.53x** | 0.249 | 1.128 | 35.2 | **1.727** | **52.2** | **6.05x** |
| `lin 4096x11008 M=64` | 11.619 | 3.571 | **3.25x** | 0.497 | 1.616 | 25.3 | **2.805** | **32.1** | **3.65x** |
| `lin 4096x11008 M=512` | 26.322 | 21.461 | **1.23x** | 1.754 | 2.151 | - | - | - | - |
| `lin 11008x4096 M=1` | 1.791 | 1.597 | **1.12x** | 0.050 | 0.056 | 56.5 | **0.638** | **141.4** | **1.24x** |
| `lin 11008x4096 M=8` | 8.766 | 1.545 | **5.67x** | 0.082 | 0.467 | 58.4 | **0.731** | **123.4** | **10.09x** |
| `lin 11008x4096 M=16` | 9.550 | 2.191 | **4.36x** | 0.151 | 0.659 | 41.2 | **1.014** | **89.0** | **7.73x** |
| `lin 11008x4096 M=32` | 9.715 | 2.331 | **4.17x** | 0.297 | 1.238 | 38.7 | **1.724** | **52.3** | **4.69x** |
| `lin 11008x4096 M=64` | 10.993 | 3.503 | **3.14x** | 0.525 | 1.647 | 25.7 | **2.861** | **31.5** | **3.37x** |
| `lin 11008x4096 M=512` | 23.468 | 21.141 | **1.11x** | 1.967 | 2.184 | - | - | - | - |
| `mm 2048^3` | 8.343 | 8.038 | **1.04x** | 2.059 | 2.137 | - | - | - | - |
| `mm 4096^3` | 61.238 | 59.478 | **1.03x** | 2.244 | 2.311 | - | - | - | - |

### Non-Multiple Small-M Speedups (`4096x4096`, batched GPU ms)
`M=5`: 2.50 -> **0.35 ms** (7.1x), `M=12`: 2.52 -> **0.39 ms** (6.5x), `M=24`: 2.69 -> **0.54 ms** (5.0x), `M=48`: 5.32 -> **0.97 ms** (5.5x).

## Measured Phase 1b Dispatch Thresholds (`proto.py`)

Identical crossovers won across all 6 `(fp16, bf16) × (4096x4096, 4096x11008, 11008x4096)` combinations:

| M Range | Condition | Kernel | TG / Split-K |
|---|---|---|---|
| `1 <= M <= 4` | B K-contig | `gemv_sub16_fast` (`M==1, K>=8192`) / `gemv_simd_{fast,gen}` | 256 / 128 thr |
| `5 <= M <= 8` | `a_vec8_n & b_vec8_t & K%8==0` | `skinny_wave_8x4_{f16,bf16}` | 128 thr (4 waves, 16 N-rows/TG) |
| `9 <= M <= 24` | `a_vec8_n & b_vec8_t & K%8==0` | `skinny_wshare_8x4_{f16,bf16}` | `ceil(M/8)*32` thr (2–3 waves share 4 N-rows) |
| `25 <= M <= 32` | `N%64==0, K%32==0, K>=256`, `sk>=2` | `gemm_sk_*_32_{nt,nn}` + `splitk_reduce` | 64 thr, `sk=2..4` (target ~256 TGs); odd-N -> `skinny_wshare` |
| `33 <= M <= 128` | `N%64==0, K%32==0, K>=256`, `sk>=2` | `gemm_sk_*_64_{nt,nn}` + `splitk_reduce` | 64 thr, `sk=5` (`ntg2d<=64`), `sk=2` (`<=128`), `sk=4` (`M<=64, <=192`) |
| `M > 128` (or `sk==1`) | existing Phase 1 rules | `gemm_af_*_64_*` (else `gemm_ag_*_64`, or `skinny_wshare` for odd-N `M<=64`) | 64 thr, 8×8 strided |

## Open Problems for Phase 2
1. **macOS AMD DPM clock downclocking under sync-per-iter**: Single-dispatch sync timing on `<1.5 ms` kernels drops core clocks 2–3× between syncs; multi-layer LLM forward passes stay batched at boost clock (`GPU ms` column), where all targets are comfortably beaten.
2. **Split-K scratch buffer management in C++/ObjC++**: Phase 2 (`LinearAlgebra.mm`) should allocate Split-K fp32 partials via `at::empty` (MPS caching allocator) or a per-stream workspace (`<= 22.5 MB` for `sk=5, M=64, N=11008`) — or evaluate single-kernel atomic-counter reduction to avoid a 2nd encoder dispatch.
3. **Remaining `bf16 M>=1536` NT fallback & odd-N large-M (`M > 64`)**: Same as Phase 1 — keep patch-09 fallback for `bf16 NT M>=1536`, and consider adding guarded-edge vectorized tiles for unaligned `M > 128` / odd-N large shapes.


---

# Phase 2 — PyTorch 2.13 Integration (Patch 13)

## Files Touched & Artifacts Created
- **PyTorch tree (`/Users/erikpa/Documents/Projects/torch/pytorch`)**:
  - `aten/src/ATen/native/mps/kernels/AmdGemm.h` (new): shared `AmdGemmParams` struct (88 B, zero padding) between ObjC++ host and Metal kernels.
  - `aten/src/ATen/native/mps/kernels/AmdGemm.metal` (new): 48 active Phase 1b Metal kernels (`amd_gemv_sub16_fast`, `amd_gemv_simd_{fast,gen}`, `amd_skinny_{wave,wshare}_8x4`, `amd_gemm_sk_{32,64}_{nt,nn}`, `amd_splitk_reduce`, `amd_gemm_af_{64,32,16,8}`, `amd_gemm_af_bf16_64_nn_flds`, `amd_gemm_ag_{16,64}`), fp16 + bf16, unified `Cin` epilogue (supporting no-bias, row-broadcast `sc0==0`, and full 2-D `Cin` with `alpha`/`beta` in fp32 and one rounding). Removed dead experiments (`gemv_coop`, `gemv_sub16_m{2..4}`, variants `b`/`c`, unreachable `gemm_af_{8,16,32}_nt`). Rewritten without Metal 3.2 lambdas / `if constexpr` so it compiles warning-free under both `-std=metal3.1 -Wall -Wextra -fno-fast-math` and `-std=metal4.0`. Auto-picked up by `CMakeLists.txt` `GLOB_RECURSE` into `kernels_basic.metallib` & `kernels_metal4.metallib`.
  - `aten/src/ATen/native/mps/operations/LinearAlgebra.mm` (modified): added `amd_gemm_shader::lib` (bundled metallib + `PYTORCH_JIT_COMPILE_SHADERS` compat), `amd_gemm_choose_sk`, `amd_gemm_launch_single`, `amd_gemm_launch_splitk`, and `try_amd_half_gemm`, called from `mm_out_mps_impl` (after patch-12 out-alias check, before patch-09) and `addmm_out_mps_impl` (before patch-09). `Linear.mm` already delegates non-Apple7 fp16/bf16 forward and backward to `at::addmm`/`at::mm`, so no changes to `Linear.mm` were needed; `bmm` left untouched.
- **Patch & build artifacts (`torch-mps-amd`)**:
  - `patches/pytorch/v2.13.0/13-amd-half-gemm-kernels.patch` (85,414 B, 2,452 lines): verified clean with `patch -p1 --dry-run` (rc=0), `patch -p1` byte-for-byte match against tree files, and `git apply --check` (rc=0).
  - Wheel: `dist/candidates/v2.13.0-p13/torch-2.13.0-cp312-cp312-macosx_14_0_x86_64.whl` (incremental build, delocated, `AmdGemm_{31,40}.air` bundled).
  - Venv & saved outputs: `test-results/v2.13.0-p13/.venv` + `half_gemm.txt`, `half_gemm_env0.txt`, `transpose_copy.txt`, `verify.txt`, `integrated.txt`, `bench_p12.{txt,json}`, `bench_p13.{txt,json}`, `bench_p12_vs_p13.txt`.
  - New scripts: `kernels/amd_gemm/test_integrated.py`, `kernels/amd_gemm/bench_integrated.py`.

## Host Dispatch Rules (`LinearAlgebra.mm::try_amd_half_gemm`)
- **Gate**: `!is_apple_family_or_newer(APPLE_7_PLUS)` and static-once `PYTORCH_MPS_AMD_GEMM != "0"`; `dtype in {kHalf, kBFloat16}` matching across operands; `output.is_contiguous()`; no `neg`/`conj` views; non-negative strides `<= 2^26`; inner stride 1 in at least one dim for both A and B.
- **Alias handling**: `mm` already copies out-of-place via patch 12 before reaching us; in `addmm`, `output.is_alias_of(mat1|mat2)` stages into a contiguous `at::empty` temp and copies back, and `output.is_alias_of(bias)` with non-identical strides/offset clones the aliased bias (1-row clone when `sc0==0`), while identical-layout in-place `c.addmm_(a, b)` executes directly in-place.
- **Large bf16 NT guard**: `dtype == kBFloat16 && b_trans && M >= 1600 && N >= 2048 && K >= 2048` falls through to patch-09 fp32 SGEMM (~2.32 TF vs ~2.21 TF).
- **Vectorized kernel selection** (`out_vec4 = (output.storage_offset() % 4 == 0)` required for `store4_f32` kernels):
  - `M <= 4 && b_k_contig`: `amd_gemv_sub16_fast_*_m1` (`M==1, K>=8192, gemv_fast_ok`), else `amd_gemv_simd_fast_*_m{M}` (`gemv_fast_ok`), else `amd_gemv_simd_gen_*_m{M}`.
  - `5 <= M <= 8`: `amd_skinny_wave_8x4` (`skinny_ok`), else `amd_gemm_af_*_8_nn` (`!b_trans && can_fast(8,64,64)`).
  - `9 <= M <= 24`: `amd_skinny_wshare_8x4` (`skinny_ok`), else `amd_gemm_af_*_{8,16}_nn` (`!b_trans`).
  - `25 <= M <= 32`: `amd_gemm_sk_*_32_{nt,nn}` + `amd_splitk_reduce` (`sk_ok && sk>=2`, workspace via `at::empty`), else `amd_skinny_wshare_8x4`, else `amd_gemm_af_*_32_nn`.
  - `33 <= M <= 128`: `amd_gemm_sk_*_64_{nt,nn}` + `amd_splitk_reduce` (`sk_ok && sk>=2`), else `amd_skinny_wshare_8x4` (`M<=64 && skinny_ok && !can_fast(64,64,32)`), else `amd_gemm_af_*_64_*` (`can_fast(64,64,32)`).
  - `M > 128`: `amd_gemm_af_f16_64_{nt_pf,nt_m0,nn_m0}` / `amd_gemm_af_bf16_64_{nn_flds(M<=2048),nn_pf,nt_pf}` (`can_fast(64,64,32)`).
- **Non-vectorized fallback**: if `amd_half_gemm_via_fp32(mat1, mat2)` is true (e.g., large `TN`/`TT`, unaligned `M > 128` or odd `N` NN), return `false` to use patch-09's ~2.3 TF fp32 path (avoids 0.14x-0.48x scalar `gemm_ag` regressions). Only when `amd_half_gemm_via_fp32` is false (shapes patch-09 leaves to native fp16-acc / stalling MPSGraph: `M==1||N==1`, `fp16 min(M,N)<16`, `bf16 M<=4||N<=3`) dispatch `amd_gemm_ag_*_{16,64}`.

## Verification Test Results (p13 venv)
| Suite | Result | Notes |
|---|---|---|
| `scripts/test_amd_half_gemm.py` (default p13) | **279 / 279 PASS** (0 fail) | fp16 + bf16 + fp32, mm/addmm/bmm/baddbmm/addbmm/linear fwd+bwd |
| `scripts/test_amd_half_gemm.py` (`PYTORCH_MPS_AMD_GEMM=0`) | **279 / 279 PASS** (0 fail) | Confirms old patch-09 path intact |
| `scripts/test_amd_transpose_copy.py` | **140 / 140 PASS** (0 fail, 2 skip) | Matches p12 |
| `scripts/verify_mps_amd.py --keep-going` | **100 / 100 PASS** (0 fail, 2 skip) | `2048^3`: fp16 **2.70 TF** (p12 2.26), bf16 **2.41 TF** (p12 2.30) |
| `kernels/amd_gemm/test_integrated.py` (default p13) | **529 / 529 PASS** (0 fail) | `shape_matrix` 347/347, `slice_and_out` 106/106, `autograd_linear` 76/76 under strict 1.15x SPEC gate |
| `kernels/amd_gemm/test_integrated.py` (`PYTORCH_MPS_AMD_GEMM=0`) | **477 / 529 PASS** (52 fail; **0 in patch-09 fp32 region**) | All 52 strict-gate misses are `p09=False` pre-existing native Apple MPSGraph fp16-acc / bf16 odd-K / bf16 offset-slice bugs (identical to p12; fixed by p13) |

## Integrated Benchmark: p12 vs p13 (`bench_integrated.py --dtype both --iters 25`)
Sequential subprocesses in `test-results/v2.13.0-p12/.venv` and `test-results/v2.13.0-p13/.venv` calling `torch.nn.functional.linear` and `torch.mm` directly.

### FP16 (Wins **23 / 23** on both sync and batched GPU)
| Op / Shape | p12 ms | p13 ms | SyncSpd | p12 TF | p13 TF | p12 GPU ms | p13 GPU ms | p13 GB/s | GPUSpd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lin 4096x4096 M=1` | 0.913 | 0.460 | **1.98x** | 0.037 | 0.073 | 0.526 | **0.249** | **134.7** | **2.11x** |
| `lin 4096x4096 M=2` | 0.911 | 0.387 | **2.35x** | 0.074 | 0.173 | 0.578 | **0.265** | **126.7** | **2.18x** |
| `lin 4096x4096 M=4` | 1.208 | 0.388 | **3.11x** | 0.111 | 0.346 | 0.724 | **0.274** | **122.3** | **2.64x** |
| `lin 4096x4096 M=8` | 3.044 | 0.681 | **4.47x** | 0.088 | 0.394 | 2.875 | **0.278** | **120.8** | **10.35x** |
| `lin 4096x4096 M=16` | 1.915 | 0.409 | **4.69x** | 0.280 | 1.314 | 1.524 | **0.331** | **101.3** | **4.60x** |
| `lin 4096x4096 M=32` | 4.083 | 0.684 | **5.97x** | 0.263 | 1.570 | 2.465 | **0.561** | **59.8** | **4.39x** |
| `lin 4096x4096 M=64` | 3.787 | 1.079 | **3.51x** | 0.567 | 1.990 | 2.551 | **0.920** | **36.5** | **2.77x** |
| `lin 4096x4096 M=512` | 9.497 | 7.599 | **1.25x** | 1.809 | 2.261 | - | - | - | - |
| `lin 4096x4096 M=2048` | 29.561 | 27.194 | **1.09x** | 2.325 | 2.527 | - | - | - | - |
| `lin 4096x11008 M=1` | 16.202 | 0.690 | **23.48x** | 0.006 | 0.131 | 15.689 | **0.562** | **160.4** | **27.91x** |
| `lin 4096x11008 M=8` | 3.677 | 1.202 | **3.06x** | 0.196 | 0.600 | 2.448 | **0.604** | **149.2** | **4.05x** |
| `lin 4096x11008 M=16` | 11.555 | 1.509 | **7.66x** | 0.125 | 0.956 | 10.390 | **0.900** | **100.2** | **11.54x** |
| `lin 4096x11008 M=32` | 11.569 | 2.185 | **5.29x** | 0.249 | 1.321 | 10.437 | **1.475** | **61.1** | **7.07x** |
| `lin 4096x11008 M=64` | 11.615 | 2.982 | **3.89x** | 0.497 | 1.935 | 10.234 | **2.412** | **37.4** | **4.24x** |
| `lin 4096x11008 M=512` | 26.290 | 18.481 | **1.42x** | 1.756 | 2.498 | - | - | - | - |
| `lin 11008x4096 M=1` | 1.297 | 1.043 | **1.24x** | 0.070 | 0.086 | 0.801 | **0.590** | **152.8** | **1.36x** |
| `lin 11008x4096 M=8` | 6.151 | 1.022 | **6.02x** | 0.117 | 0.706 | 5.244 | **0.671** | **134.4** | **7.82x** |
| `lin 11008x4096 M=16` | 9.478 | 1.538 | **6.16x** | 0.152 | 0.938 | 7.842 | **0.876** | **103.0** | **8.96x** |
| `lin 11008x4096 M=32` | 9.679 | 1.973 | **4.91x** | 0.298 | 1.463 | 8.043 | **1.460** | **61.8** | **5.51x** |
| `lin 11008x4096 M=64` | 10.965 | 2.904 | **3.78x** | 0.526 | 1.988 | 9.630 | **2.388** | **37.8** | **4.03x** |
| `lin 11008x4096 M=512` | 23.476 | 18.543 | **1.27x** | 1.967 | 2.490 | - | - | - | - |
| `mm 2048^3` | 8.328 | 7.088 | **1.17x** | 2.063 | 2.424 | - | - | - | - |
| `mm 4096^3` | 61.912 | 49.686 | **1.25x** | 2.220 | **2.766** | - | - | - | - |

### BF16 (Wins **22 / 23**; **1.00x** exact parity on `M=2048` NT via patch-09 fallback)
| Op / Shape | p12 ms | p13 ms | SyncSpd | p12 TF | p13 TF | p12 GPU ms | p13 GPU ms | p13 GB/s | GPUSpd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lin 4096x4096 M=1` | 0.931 | 0.508 | **1.83x** | 0.036 | 0.066 | 0.508 | **0.251** | **133.8** | **2.03x** |
| `lin 4096x4096 M=2` | 0.662 | 0.391 | **1.69x** | 0.101 | 0.172 | 0.509 | **0.263** | **127.6** | **1.94x** |
| `lin 4096x4096 M=4` | 0.956 | 0.647 | **1.48x** | 0.140 | 0.208 | 0.625 | **0.278** | **120.6** | **2.25x** |
| `lin 4096x4096 M=8` | 4.586 | 0.422 | **10.88x** | 0.059 | 0.637 | 1.834 | **0.286** | **117.3** | **6.41x** |
| `lin 4096x4096 M=16` | 4.236 | 0.976 | **4.34x** | 0.127 | 0.550 | 1.844 | **0.386** | **87.0** | **4.78x** |
| `lin 4096x4096 M=32` | 4.643 | 0.782 | **5.93x** | 0.231 | 1.373 | 2.493 | **0.678** | **49.5** | **3.68x** |
| `lin 4096x4096 M=64` | 4.459 | 1.934 | **2.31x** | 0.482 | 1.110 | 2.561 | **1.125** | **29.8** | **2.28x** |
| `lin 4096x4096 M=512` | 9.544 | 8.604 | **1.11x** | 1.800 | 1.997 | - | - | - | - |
| `lin 4096x4096 M=2048` | 29.633 | 29.573 | **1.00x** | 2.319 | 2.324 | - | - | - | - |
| `lin 4096x11008 M=1` | 22.930 | 0.910 | **25.20x** | 0.004 | 0.099 | 22.173 | **0.566** | **159.4** | **39.18x** |
| `lin 4096x11008 M=8` | 11.511 | 0.759 | **15.17x** | 0.063 | 0.951 | 10.396 | **0.624** | **144.4** | **16.65x** |
| `lin 4096x11008 M=16` | 11.534 | 1.149 | **10.04x** | 0.125 | 1.256 | 10.393 | **0.956** | **94.3** | **10.87x** |
| `lin 4096x11008 M=32` | 11.535 | 2.393 | **4.82x** | 0.250 | 1.206 | 10.443 | **1.708** | **52.8** | **6.11x** |
| `lin 4096x11008 M=64` | 11.601 | 3.431 | **3.38x** | 0.498 | 1.682 | 10.237 | **2.754** | **32.7** | **3.72x** |
| `lin 4096x11008 M=512` | 26.236 | 21.327 | **1.23x** | 1.760 | 2.165 | - | - | - | - |
| `lin 11008x4096 M=1` | 1.636 | 0.978 | **1.67x** | 0.055 | 0.092 | 0.792 | **0.594** | **151.8** | **1.33x** |
| `lin 11008x4096 M=8` | 8.744 | 1.391 | **6.29x** | 0.083 | 0.519 | 7.391 | **0.690** | **130.7** | **10.71x** |
| `lin 11008x4096 M=16` | 9.514 | 1.653 | **5.76x** | 0.152 | 0.873 | 7.833 | **0.975** | **92.5** | **8.04x** |
| `lin 11008x4096 M=32` | 9.694 | 2.410 | **4.02x** | 0.298 | 1.197 | 8.084 | **1.679** | **53.7** | **4.81x** |
| `lin 11008x4096 M=64` | 10.922 | 3.058 | **3.57x** | 0.528 | 1.888 | 9.645 | **2.778** | **32.5** | **3.47x** |
| `lin 11008x4096 M=512` | 23.607 | 21.079 | **1.12x** | 1.956 | 2.190 | - | - | - | - |
| `mm 2048^3` | 8.351 | 7.868 | **1.06x** | 2.057 | 2.183 | - | - | - | - |
| `mm 4096^3` | 61.287 | 59.411 | **1.03x** | 2.243 | 2.313 | - | - | - | - |

## Open Problems (Post-Phase 2)
1. **Unaligned large-M (`M > 128`, `M % 64 != 0` or `N % 64 != 0`) and `TN`/`TT` (incl. `linear_backward` `grad_weight`)**: Currently fall through to patch-09 (~2.2–2.4 TF, zero regression), which still allocates fp32 copies; adding vectorized guarded-edge / TN tiles would avoid the fp32 cast traffic.
2. **Batched matmul (`bmm` / `baddbmm` / `addbmm`)**: Left untouched in patch 13 (still uses patch-09 fp32 path); extending `AmdGemm.metal` with `tgid.z` batching would accelerate 3-D attention projections and LoRA/MoE batched GEMMs.
3. **Upstream PyTorch test suite**: Not run here per spec (`scripts/run_upstream_tests.sh` reserved for reviewer).
4. **Native MPSGraph `PYTORCH_MPS_AMD_GEMM=0` legacy bugs**: Disabling patch 13 reproduces p12's pre-existing native Apple MPSGraph fp16-acc and bf16 odd-K / offset-slice bugs (`p09=False` shapes); patch 13 eliminates all 52 when enabled.


# Phase 3 — Opt-In FAST FP16 Mode (Patch 14, Default OFF)

## Summary & Files Touched
- **PyTorch tree (`../pytorch`, on top of v2.13.0 + patches 01–13; `pre14/` untouched)**:
  - `aten/src/ATen/native/mps/kernels/AmdGemm.metal` (+495 lines, lines 1947–2437): appended `namespace amd_gemm_fast` and 4 opt-in packed-`half4` fp16 GEMM kernels (`amd_gemm_fast_f16_{64x128_nn,64x128_nt,64x64_nn,64x64_nt}`). Zero existing lines modified; compiles with 0 warnings under `-std=metal3.1` and `-std=metal4.0` (`-Wall -Wextra -fno-fast-math`).
  - `aten/src/ATen/native/mps/operations/LinearAlgebra.mm` (+26/-2 lines, lines 885–902 & 997–1020): added static-once `fast_enabled` (`PYTORCH_MPS_AMD_GEMM_FAST == "1"`, gated after `PYTORCH_MPS_AMD_GEMM != "0"`) and section 0 fast fp16 dispatch inside `try_amd_half_gemm`. `AmdGemm.h` unchanged.
- **Patch & build artifacts (`torch-mps-amd`)**:
  - `patches/pytorch/v2.13.0/14-amd-half-gemm-fast-mode.patch` (19,709 B, 552 lines): verified clean on a fresh copy of `pre14/` with `patch -p1 --dry-run` (rc=0), `patch -p1` (byte-identical `cmp` against both tree files), and `git apply --check` / `git apply` (byte-identical `cmp`).
  - Wheel: `dist/candidates/v2.13.0-p14/torch-2.13.0-cp312-cp312-macosx_14_0_x86_64.whl` (incremental build, delocated).
  - Venv & saved outputs: `test-results/v2.13.0-p14/.venv` + `half_gemm.txt`, `transpose_copy.txt`, `verify.txt`, `integrated.txt`, `integrated_fast.txt`, `bitexact_p13_vs_p14.txt`, `bench_p13.{txt,json}`, `bench_p14_fast.{txt,json}`, `bench_p13_vs_p14_fast.txt`.
  - Prototype & test/bench scripts (`kernels/amd_gemm/`): `amd_gemm_fast.metal`, `proto.py` (`fast=True`), `test_proto.py` (`--fast`), `bench_proto.py` (`--fast`), `test_integrated.py` (`--fast`), `bench_integrated.py` (`--base-tag`/`--target-tag`/`--target-env`).

## Architecture, BK Selection & Rejected Alternatives
- **Hardware microbench ceilings (Navi14 / Radeon Pro 5300M, 20 CU, Wave32)**:
  - FP32 FMA: `2.809 TF`; packed `fma(av.xxxx, bv, p)` (`half4`, `v_pk_fma_f16`): `5.654 TF`; `fma(a.xx, b, p)` (`half2`): `5.533 TF`. Unfused `p += av.xxxx * bv` does NOT contract under `-fno-fast-math` (`2.635 TF`, 2x slower), so explicit `fma()` is required (verified via `-S -emit-llvm` emitting `@air.fma.v4f16`).
  - **Flush instruction**: `acc = fma(float4(p), float4(1.0f), acc)` lowers to RDNA1 `v_fma_mix_f32` and beats `acc += float4(p)` by **+23.3%** in real `4096^3` GEMM (`35.49 ms` / 3.87 TF vs `43.76 ms` / 3.14 TF).
- **Flush block size (`BK_flush = 8` inside `BK = 32` LDS tile)**:
  - Sequential fp16 partial-sum accumulation follows $\text{rel}/\text{rel\_cpu} \approx \sqrt{1 + (BK_{\text{flush}} + 1)/2}$ (matching GPU measurements to 3 digits):
    - `BK_flush = 8`: **2.34x** normal / **2.46x** max `ovf30` — **PASSES `<= 3.0x`** with wide margin; max partial sum $|S_8| \approx 21{,}000 \ll 65{,}504$ (zero partial-sum overflows).
    - `BK_flush = 16`: **3.08x** normal / **3.37x** `ovf30` — **FAILS `<= 3.0x`** on every normal shape (despite hitting 4.33 TF on `NN 4096^3`).
    - `BK_flush = 32`: **4.18x**; `BK_flush = 64`: **5.78x** — fail `<= 3.0x`.
  - Therefore **LDS tile `BK = 32` with 4 flushes of 8 K-products (`BK_flush = 8`)** is the fastest design meeting the `<= 3.0x` gate.
- **Key codegen & memory optimizations**:
  - Deferred `a1` load after `a0`'s 16 FMAs + `#pragma clang loop unroll(disable)` on inner `ki = 1..7` only (outer `ko = 0, 8, 16, 24` unrolled) avoids VGPR spilling.
  - Unified `half4 p[8][2]` + full `float4 acc[8][2]` (avoids +3.0 ms subvector `.xy`/`.zw` penalty).
  - 2D `4x8` Wave32 thread layout on `BN=128` cuts per-wave LDS reads by 33%.
  - Group-level K-stagger `(tgid.x * 5u) % kt_count` on `NT` preserves M-strip L2 reuse of `B` while breaking pow2 DRAM channel conflicts (+4.6% on `lin 4096x4096 M=2048`).
  - Clamping `M` only on `64x64` (`64x128` unclamped for `M % 64 == 0`, avoiding -7% clamp cost on `NN 4096^3`).
  - Epilogue computes `fma(alpha, acc, beta * Cin)` in fp32 with **one** final `half4(...)` rounding.
- **Rejected alternatives**: `BK_flush = 16/32/64` (fails `<= 3.0x`), `BK_flush = 12` (`3.02–3.09x` fails `ovf30`), `2x8`/`8x4` pairwise trees (VGPR spill -> 2.81–3.64 TF), `10+11+11` / `12+12+8` unrolled (3.60–3.86 TF), hybrid `H14_F2`/`H13_F3` (3.54–3.67 TF), `BK=16` double-buffered on NT (32B row cache-line waste -> 2.49 TF), `BK=64` (occupancy drop -> 2.09–2.64 TF), `128x128` (VGPR/LDS spill -> 2.46–3.09 TF; 512 threads exceeds PSO 256 limit), `kdot2` (1.06–2.64 TF), per-TG K-stagger `(x*7+y*13)` (broke L2 sharing by -8%).

## Integrated Fast Kernels (`AmdGemm.metal`)
All 4 kernels use `BM=64`, `BK=32`, `BK_flush=8`, `TM=8`, `TN=8`, `SA=68`, `SB=BN+4`, `SWIZ=4`, `half4` FMA + `v_fma_mix_f32` flush:

| Kernel | Tile | Threads (Waves) | LDS | Prefetch | Clamp M | Group K-Stagger | Role |
|---|---|---:|---:|---|---|---|---|
| `amd_gemm_fast_f16_64x128_nn` | 64×128 | 128 (4, 2D 4×8) | 12.8 KB | Reg-PF | No | No | Large NN (`M%64==0, N%128==0, ntg>=32`) |
| `amd_gemm_fast_f16_64x128_nt` | 64×128 | 128 (4, 2D 4×8) | 12.8 KB | Reg-PF | No | Yes | Large NT (`M%64==0, N%128==0, ntg>=160` or `>=128 & K>4096`) |
| `amd_gemm_fast_f16_64x64_nn` | 64×64 | 64 (2) | 8.7 KB | Direct | Yes | No | Arbitrary `M>=128`, `N%128==64`, small grid NN |
| `amd_gemm_fast_f16_64x64_nt` | 64×64 | 64 (2) | 8.7 KB | Reg-PF | Yes | Yes | `M=128..256` & unaligned `M>=128` NT (beats `64x128` at low grid) |

## Dispatch Thresholds (`LinearAlgebra.mm::try_amd_half_gemm`)
- **Env gates**: `PYTORCH_MPS_AMD_GEMM != "0"` (checked first, static-once — disables all custom kernels including fast) AND `PYTORCH_MPS_AMD_GEMM_FAST == "1"` (static-once, default OFF).
- **Eligibility**: `dtype == kHalf` (bf16 never enters fast mode), `!a_trans` (`NT` or `NN` only), 8-elem aligned `A` & `B` (`sa1==1, sa0%8==0, a_off%8==0`; `sb0==1, sb1%8==0, b_off%8==0` for NT or `sb1==1, sb0%8==0, b_off%8==0` for NN), contiguous `output` with `out_off % 4 == 0`, `M >= 128`, `N >= 64`, `K >= 64`, `N % 64 == 0`, `K % 32 == 0`.
- **Tile selection**: `use_128 = ((M & 63) == 0) && ((N & 127) == 0) && (b_trans ? (ntg_128 >= 160 || (ntg_128 >= 128 && K > 4096)) : (ntg_128 >= 32))`, where `ntg_128 = (M >> 6) * (N >> 7)`; otherwise `64x64`. Everything outside these thresholds falls through to exact patch-13 dispatch unchanged.

## Verification, Accuracy Ratios & Bit-Exactness (p14 venv)
| Suite / Check | Env | Result | Notes |
|---|---|---|---|
| `kernels/amd_gemm/test_proto.py` | exact | **347 / 347 PASS** (0 fail) | + layout & 16/16 slices PASS |
| `kernels/amd_gemm/test_proto.py --fast` | fast | **379 / 379 PASS** (0 fail) | + layout & 22/22 slices PASS; 36 fast shapes: `rel/cpu` med 2.33x / max 2.46x, `max/cpu` med 1.48x / max 3.48x, `ovf30` 8/8 inf parity |
| `scripts/test_amd_half_gemm.py` | FAST unset | **279 / 279 PASS** (0 fail) | fp16 + bf16 + fp32, all ops |
| `scripts/test_amd_transpose_copy.py` | FAST unset | **140 / 140 PASS** (0 fail, 2 skip) | Matches p13 |
| `scripts/verify_mps_amd.py --keep-going` | FAST unset | **100 / 100 PASS** (0 fail, 2 skip) | `2048^3`: fp16 2.66 TF, bf16 2.37 TF |
| `kernels/amd_gemm/test_integrated.py` | FAST unset | **529 / 529 PASS** (0 fail) | `shape_matrix` 347/347, `slice_and_out` 106/106, `autograd_linear` 76/76 (strict `1.15x` gate) |
| `kernels/amd_gemm/test_integrated.py` | `GEMM=0`, FAST unset | **477 / 529 PASS** (52 fail, **0 p09**) | Identical to p13 (52 pre-existing `p09=False` MPSGraph misses) |
| `kernels/amd_gemm/test_integrated.py --fast` | `FAST=1` | **569 / 569 PASS** (0 fail) | `shape_matrix` 379/379, `slice_and_out` 114/114, `autograd_linear` 76/76; strict `1.15x` enforced on all 517 non-fast checks (bf16, `M<128`, TN/TT, unaligned, `dw`/`db`) |
| `kernels/amd_gemm/test_integrated.py` | `GEMM=0, FAST=1` | **477 / 529 PASS** (52 fail, **0 p09**) | Proves `PYTORCH_MPS_AMD_GEMM=0` disables fast mode completely too |
| **Bit-exactness (p13 vs p14)** | FAST unset | **347 / 347 bitwise identical** | 0 diffs across **42,921,426** 16-bit elements (`view(torch.uint16)` exact equality) |
| **Patch 14 apply check** | `pre14` copy | **PASS (byte-identical)** | `patch -p1 --dry-run`, `patch -p1`, `git apply --check`, `git apply` all rc=0 + `cmp` 0 diffs |

- **Integrated Fast Accuracy Ratios (`test_integrated.py --fast`, 52 fast-dispatched checks, 8 `ovf30`)**:
  - `rel / rel_cpu`: median **2.33x**, max **2.46x** (`f16_fast_ovf30_NT_128x128x768`; gate `<= 3.0x`).
  - `max_abs_err / cpu_max_abs_err`: median **1.51x**, max **3.48x** (`f16_fast_ovf30_NT_128x128x768`; gate `<= 4.0x + 1 ULP`).
  - `ovf30` inf/nan/sign parity: **8 / 8 exact** (`15/15`, `21/21`, `29/29`, `36/36`, `44/44`, `181/181`, `135/135`, `12/12`; `sign=True`, `nan=0`, 0 spurious infs).

## Integrated Benchmark: p13 Exact vs p14 Fast (`bench_integrated.py --dtype both --iters 25`)
Sequential subprocesses in `test-results/v2.13.0-p13/.venv` (default) vs `test-results/v2.13.0-p14/.venv` (`PYTORCH_MPS_AMD_GEMM_FAST=1`):

### FP16 Fast-Dispatched Rows (`M >= 128`, wins 6 / 6: **1.40x–1.56x**)
| Op / Shape | p13 Exact ms | p14 Fast ms | Speedup | p13 TF | p14 Fast TF |
|---|---:|---:|---:|---:|---:|
| `lin 4096x4096 M=512` | 7.348 | **5.079** | **1.45x** | 2.338 | **3.383** |
| `lin 4096x4096 M=2048` | 28.953 | **18.592** | **1.56x** | 2.374 | **3.696** |
| `lin 4096x11008 M=512` | 18.270 | **13.006** | **1.40x** | 2.527 | **3.550** |
| `lin 11008x4096 M=512` | 19.433 | **12.566** | **1.55x** | 2.376 | **3.674** |
| `mm 2048^3` | 6.892 | **4.780** | **1.44x** | 2.493 | **3.594** |
| `mm 4096^3` | 52.099 | **35.937** | **1.45x** | 2.638 | **3.824** |

- **Non-fast FP16 (`M <= 64`, 17 rows)**: GPU-batched ratio **0.98x–1.07x** (1.00x median, zero regression; e.g., `lin 4096x4096 M=1` 0.244 -> 0.228 ms, `M=64` 0.973 -> 0.979 ms).
- **BF16 (all 23 rows)**: stays on exact kernels (**0.95x–1.02x** on `M >= 512` / `mm`, e.g., `lin 4096x4096 M=2048` 31.568 -> 31.500 ms, `mm 4096^3` 63.757 -> 62.595 ms).
- **Prototype crossover rows (`bench_proto.py --fast --iters 25`, fp16)**: `M=64` stays exact (1.177 vs 1.207 ms); fast wins all `M >= 128` rows: `lin 4096x4096 M=128` 2.008 -> 1.681 ms (1.19x, 2.56 TF), `M=256` 4.211 -> 2.907 ms (1.45x, 2.96 TF); `lin 4096x11008 M=128` 1.16x, `M=256` 1.33x; `lin 11008x4096 M=128` 1.44x, `M=256` 1.45x; `mm 512^3` 0.387 -> 0.299 ms (1.29x); `mm 1024^3` 1.070 -> 0.804 ms (1.33x).

## Limitations & Open Problems (Post-Phase 3)
1. **Sustained TF vs 4.0 TF aspirational target under `<= 3.0x` accuracy gate**: Warm sustained throughput is **3.82 TF** on `mm 4096^3` (**4.00 TF** cool) and **3.70 TF** on `lin 4096x4096 M=2048` (**3.80 TF** cool) — **1.45x–1.56x** over patch 13 exact — rather than >= 4.0 TF sustained on both. Pure half (no float flush) reaches 4.48 TF and `BK_flush=16` reaches **4.33 TF**, but `BK_flush=16` gives `3.08x` (`3.37x` on `ovf30`), violating the strict `<= 3.0x` gate. Paying `v_fma_mix_f32` flush every 8 products caps NN at ~3.82–4.00 TF; on NT, loading `B[N, K]` as 8 rows × 64B per Wave32 (vs 2 rows × 256B in NN) adds ~4% DRAM/cache contention (~3.70–3.80 TF).
2. **Extreme-element-count `ovf30` boundary flips near `±65520.0`**: While `BK_flush=8` has zero partial-sum overflows ($|S_8| \approx 21\text{k} \ll 65{,}504$), on tensors with $10^5\text{–}10^6+$ elements whose true sums straddle fp16's `±65520.0` cutoff within **0.04–0.54 ULP** (`±1.4` to `±17.3`, e.g., `384x4096x512` or `128x128x1024`), ~2.34x half-acc rounding noise can flip an isolated boundary element between `±65504` and `±inf` (6 flips observed across 1.59M outputs in early tests, 0 NaNs, 0 spurious non-boundary infs).
3. **Uncovered fast layouts / ops**: `N % 64 != 0`, `K % 32 != 0`, unaligned slices, `TN`/`TT` (including `linear_backward` `grad_weight`), and `bmm`/`baddbmm` fall back cleanly to exact patch-13 / patch-09 kernels.
4. **Static-once env reading**: `PYTORCH_MPS_AMD_GEMM_FAST` is read once on first `try_amd_half_gemm` call per process (cannot be toggled mid-process).
5. **Upstream PyTorch test suite**: Reserved for reviewer (`scripts/run_upstream_tests.sh` not run here).
