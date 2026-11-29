# AMD half/bf16 GEMM + GEMV kernels — spec (phase 1: standalone prototype)

## Goal
Own Metal kernels for fp16/bf16 matmul on Intel Mac + AMD RDNA1 (Radeon Pro 5300M, Navi14/gfx1012,
20 CU, 1280 SP, ~3.2 TFLOPS fp32 / ~6.4 fp16 paper, 192 GB/s, 4 GB VRAM). Metal reports
threadExecutionWidth = 32. No simdgroup_matrix on this GPU (verify, do not rely on it).

Current shipped path (patch 09 in the torch wheel) = cast fp16/bf16 -> fp32, MPS fp32 matmul,
cast back. It is CORRECT and stays as the fallback. Numbers to beat (ms, Linear 4096x4096,
fp16, current wheel): M=1 0.52, M=2 0.48, M=4 0.79, M=8 2.31, M=64 2.52, M=512 8.71,
M=2048 33.0. fp32 matmul 2048^3 = 2.40 TFLOPS. Decode M=1 reads weights at ~64 GB/s.

## Kernels
1. `gemm` — C[M,N] = alpha * op(A)[M,K] @ op(B)[K,N] + beta * Cin (+ bias[N] broadcast).
   - dtypes: half and bfloat16 (load bf16 as ushort, `float(as_type<float>(uint(x) << 16))`;
     native `bfloat` only if it compiles AND is not slower). Output same dtype as inputs.
   - Layouts via strides, no host copies: A row-major or transposed; B row-major OR
     transposed. The hot case is nn.Linear: x[M,K] @ W[N,K]^T (B transposed, K contiguous).
   - Accumulate in fp32 (float). Bias/beta*Cin added in fp32, ONE final rounding.
   - Edge tiles: any M, N, K (odd sizes, K not a multiple of the tile, N=1..), no OOB reads.
   - Variants to try, keep whichever is fastest while meeting the accuracy gate:
     a) half/bf16 loads -> float FMA (baseline, accuracy = CPU)
     b) `float(dot(half2, half2))` / packed tricks that may map to v_dot2_f32_f16 (gfx1012 has it)
     c) half2 partial sums flushed into float every <=8 products (fp16 only; must pass gate)
   - Tiling: threadgroup-memory tiles, register blocking (e.g. 64x64 / 128x64 tile, 4x4..8x8
     per thread), double buffering if it helps. Tune for M in {16..4096}.
2. `gemv` — M = 1..4 (decode): y[M,N] = x[M,K] @ W[N,K]^T + bias[N]. W row-major half/bf16.
   fp32 accumulate, bias in fp32, one rounding. Vectorized 16-byte loads of W, threadgroup/simd
   reduction over K. Target >=120 GB/s weight read for N=K=4096 and for 4096x11008 / 11008x4096.

## Accuracy gate (must hold for every tested shape)
rel = ||out - ref_fp64|| / ||ref_fp64||  (Frobenius). ref_cpu = same op on CPU in the same dtype.
Pass if rel <= 1.15 * rel_cpu + 1e-6 AND max abs err <= 2 * CPU max abs err + 1 ULP-ish slack,
all finite. Inputs randn/sqrt(K) scaled; include a test with large-magnitude inputs (x*30) for
fp16 overflow behaviour (must match CPU: inf where CPU gives inf, finite otherwise).

## Phase 1 deliverables (this directory)
- `amd_gemm.metal` — all kernels.
- `proto.py` — Python wrappers via `torch.mps.compile_shader`: `mm(a, b, bias=None, alpha=1,
  beta=0, c=None)` accepting strided (transposed) a/b; `linear(x, w, bias=None)`. Picks gemv for
  M<=4 else gemm. Raises on unsupported layouts (non-unit stride in both dims).
- `test_proto.py` — correctness vs fp64 per gate above. Shapes: M in {1,2,3,4,5,7,8,15,16,17,
  33,64,100,512,2048}, N,K in {1,3,5,37,64,333,4096} subset (keep runtime < 3 min), plus
  Linear 4096x4096, 4096x11008, 11008x4096; transposed A, transposed B, both; bias on/off;
  alpha/beta; fp16 + bf16. Prints a table, exit code != 0 on any failure.
- `bench_proto.py` — vs current torch path (torch.nn.functional.linear / torch.mm on mps) for:
  Linear 4096x4096 M in {1,2,4,8,16,64,512,2048}; 4096x11008 and 11008x4096 M in {1,64,512};
  mm 2048^3 and 4096^3. Report ms, TFLOPS, weight GB/s for M<=4, speedup vs torch. Median of
  >=20 iters after warmup, torch.mps.synchronize() around timing.
- `RESULTS.md` — final table (accuracy + speed), which variants were tried and why kept/dropped,
  tile params chosen, and recommended dispatch thresholds (when ours beats the fallback).

## Rules for the implementer
- Python: `/Users/erikpa/Documents/Projects/torch/torch-mps-amd/test-results/v2.13.0-p12/.venv/bin/python`
  (torch 2.13 + our patches). Do NOT pip install, do NOT modify that venv or site-packages,
  do NOT touch `../pytorch`, `dist/`, `patches/`, `baselines/`. Work only in this directory.
- ONE GPU process at a time (laptop power budget): never run tests/benchmarks in parallel.
  Each single run must finish in < 5 minutes.
- Never weaken the accuracy gate to make a variant pass. Report honestly what failed.

## Phase 2 (later, not part of phase 1)
Port to aten/src/ATen/native/mps (kernels/*.metal + LinearAlgebra.mm dispatch) as patch 13:
used for fp16/bf16 mm/addmm/linear on non-Apple7 when layout is supported and the shape is in
the measured winning range; env `PYTORCH_MPS_AMD_GEMM=0` forces the old patch-09 path.

## Phase 1b — small-M (claude review of phase 1)
Verified by reviewer: test_proto 184/184, independent check = CPU accuracy, bench matches RESULTS.md.
Weak spot: M = 5..64 is weight-bandwidth bound but runs at 16-35 GB/s (lin 4096x4096: M=8 1.95 ms,
M=16 2.39 ms, M=64 2.56 ms; weights are 32 MB -> ideal ~0.25-0.35 ms at ~120 GB/s).
Task: add a "skinny" path for M in 5..64 (e.g. gemv generalized to multiple rows per weight read:
each simdgroup loads a W row chunk once and FMAs it against up to 8/16 x-rows held in
registers/threadgroup memory; or a small-M GEMM tile with BN large, BM=M). Same accuracy rules
(fp32 accumulate, bias in fp32, one rounding). Targets: lin 4096x4096 M=8 <= 0.6 ms, M=16 <= 0.8 ms,
M=64 <= 1.6 ms; also 4096x11008 / 11008x4096. Pick crossover thresholds vs existing gemm by
measurement and update proto.py dispatch. Extend test_proto.py with M in {5,6,8,9,12,16,24,31,32,48,64}
x odd N/K, bias on/off, fp16+bf16. Re-run test_proto.py and bench_proto.py (add M=8,16,32 rows for
the 11008 shapes) and update RESULTS.md with a "Phase 1b" section. Same implementer rules.

## Phase 2 — integrate into the torch 2.13 tree as patch 13 (reviewer verified phase 1b: 347/347, independent 38/38, bench confirmed)
Tree: `/Users/erikpa/Documents/Projects/torch/pytorch` = v2.13.0 + uncommitted patches 01-12 (`../../patches/pytorch/v2.13.0/`).
Pre-13 snapshot of `aten/src/ATen/native/mps/` + `cmake/Codegen.cmake` + full diff is in `./pre13/` — do not modify it.
1. Port the phase-1b kernels (only the ones the final dispatch uses: gemv, skinny, split-k + reduce, gemm fast/edge
   NT+NN+TN as needed, fp16 + bf16) to a new `aten/src/ATen/native/mps/kernels/AmdGemm.metal` (follow how other
   kernels/*.metal are compiled & loaded, e.g. patch 11 Copy.metal/Copy.mm and LinearAlgebra.metal; use
   MetalShaderLibrary / getPipelineStateForFunc / mtl_setArgs / dispatch_sync_with_rethrow / getCurrentMPSStream
   exactly like neighbouring code). Remove variants b/c and dead experiments.
2. Host dispatch in `operations/LinearAlgebra.mm` (+ `Linear.mm` if linear does not already reach addmm/mm):
   for fp16/bf16 mm / addmm (incl. bias-broadcast `self` and full-matrix `self`, alpha, beta) on the same
   non-Apple7 condition patch 09 uses; when the layout is supported (inner stride 1 in one dim for A and B,
   output contiguous) and the shape is in the measured winning range (from proto.py dispatch / RESULTS.md),
   call our kernels; otherwise fall through to the existing patch-09 path (KEEP it intact). Must stay AFTER the
   patch-12 out-alias check. Split-K workspace via at::empty on MPS (caching allocator). Static-once env read:
   `PYTORCH_MPS_AMD_GEMM=0` disables our kernels entirely (old path). Keep bmm untouched for now.
3. Build: `cd /Users/erikpa/Documents/Projects/torch/torch-mps-amd && MAX_JOBS=5 PYTHON_BIN=/Users/erikpa/Documents/Projects/torch/.venv/bin/python ./scripts/build_torch.sh --pytorch-dir ../pytorch --out-dir ./dist/candidates/v2.13.0-p13 --version 2.13.0 --deployment-target 14.0`
   (incremental; do NOT pass any clean flag; run it in the foreground with a long timeout, it can take 30-120 min).
   Fix compile errors and rebuild until it builds.
4. Venv: `/Users/erikpa/Documents/Projects/torch/.venv/bin/python -m venv test-results/v2.13.0-p13/.venv` (paths relative to
   torch-mps-amd), install the new wheel + same extra packages as `test-results/v2.13.0-p12/.venv` has (pip freeze there;
   pip install from PyPI into THIS new venv is allowed; never touch the p12 venv).
5. Verify with the p13 venv, one at a time: `scripts/test_amd_half_gemm.py`, `scripts/test_amd_transpose_copy.py`,
   `scripts/verify_mps_amd.py --keep-going`, and a new `kernels/amd_gemm/test_integrated.py` that runs the
   test_proto.py shape matrix through torch.nn.functional.linear / torch.mm / torch.addmm / out= / autograd
   backward (grad of linear in fp16/bf16) with the same accuracy gate, plus the same matrix with
   `PYTORCH_MPS_AMD_GEMM=0` in a subprocess (must also pass, i.e. old path still works). Then
   `kernels/amd_gemm/bench_integrated.py`: same rows as bench_proto.py, comparing p12 venv vs p13 venv (separate
   subprocesses, sequential) — save both outputs.
6. Write the patch: `../../patches/pytorch/v2.13.0/13-amd-half-gemm-kernels.patch` = diff from `pre13/` state to the
   current tree for every touched/new file, with `a/<repo path>` `b/<repo path>` headers like the other patches.
   Check: on a scratch copy of the pre13 files, `patch -p1 --dry-run` applies cleanly, and applying it reproduces
   the tree files byte-for-byte.
7. Append a "Phase 2" section to RESULTS.md (files touched, dispatch rules, test results, bench p12 vs p13).
Rules: same implementer rules, except you MAY edit the pytorch tree files needed for this, the new patch file,
dist/candidates/v2.13.0-p13 and test-results/v2.13.0-p13. Never git commit/stash/checkout/reset in ../pytorch.
Do NOT run scripts/run_upstream_tests.sh (the reviewer runs it). One heavy process at a time.

## Phase 3 — opt-in FAST fp16 mode (half accumulation), patch 14. Default OFF.
Reviewer verified phase 2: local tests green, upstream 65 failures vs baseline 68, 0 new. Patch 13 is final; do not change
its behaviour. Measured peaks on this GPU (pure FMA microbench): fp32 ~2.8 TF, packed half2/half4 ~5.4-5.8 TF. Exact
gemm already hits 2.77 TF fp16, i.e. the fp32 ceiling. Goal: fp16-only kernels using packed half math (half2/half4 FMA,
products AND partial sums in half) with the partial sum flushed into a float accumulator once per K-block
(BK = 16..64, choose by measurement), to reach >= 4 TF on large fp16 GEMMs.
Why variant (c) failed before: flushed every 4-8 products (overhead) and was not tuned. Design for throughput this time:
half4/half2 register blocking (half the registers per tile -> bigger tiles), 16-bit LDS, vectorized loads, same
K-stagger tricks as phase 1b. Scope: fp16 only (bf16 has no packed math on RDNA1 -> never fast mode), M >= 128 (or the
measured crossover; small M is bandwidth-bound and stays on exact kernels), NT + NN layouts; bias / beta*C added in
fp32 in the epilogue, one rounding.
Fast-mode accuracy gate (relaxed, but still required, every shape): rel <= 3.0 * rel_cpu, max_abs_err <= 4 * cpu
max_abs_err + slack, inf/nan pattern identical to CPU on the x*30 overflow test (no spurious inf from half partial
sums for outputs that are finite on CPU — pick BK so this holds), all finite otherwise. Report the actual ratios.
Steps:
1. Prototype in this dir: fast kernels in amd_gemm.metal (or amd_gemm_fast.metal), `proto.mm(..., fast=True)`,
   tests in test_proto.py (`--fast`), bench rows comparing exact vs fast. Tune until fast beats exact clearly
   (target >= 4 TF at 4096^3 and lin 4096x4096 M=2048; report honestly if not reachable and why).
2. Integrate into the torch tree (`../pytorch`, currently v2.13.0 + patches 01-13; pre-14 snapshot in `./pre14/`, do not
   modify it): fast kernels in AmdGemm.metal, dispatch in LinearAlgebra.mm inside try_amd_half_gemm: only when
   static-once env `PYTORCH_MPS_AMD_GEMM_FAST=1` AND fp16 AND shape/layout in the fast winning range; everything else
   exactly as patch 13. `PYTORCH_MPS_AMD_GEMM=0` still disables all our kernels (including fast).
3. Build p14 exactly like Phase 2 step 3 but `--out-dir ./dist/candidates/v2.13.0-p14`; venv test-results/v2.13.0-p14/.venv
   (same packages as p13 venv).
4. Verify with p14 venv, sequentially: test_amd_half_gemm.py, test_amd_transpose_copy.py, verify_mps_amd.py --keep-going,
   test_integrated.py (default, must be 529/529) — all with FAST unset; then test_integrated with
   PYTORCH_MPS_AMD_GEMM_FAST=1 using the fast gate for fast-dispatched shapes (add a --fast flag); plus a
   bit-exactness check: with FAST unset, p14 outputs must be bitwise identical to p13 (p13 venv) on the shape matrix
   (run both venvs in subprocesses, save tensors, compare). Bench p13 vs p14-fast for bench_integrated rows.
5. Patch: `../../patches/pytorch/v2.13.0/14-amd-half-gemm-fast-mode.patch` = diff pre14 -> tree, a/ b/ headers; check it
   applies on a copy of pre14 and reproduces the tree byte-for-byte.
6. RESULTS.md "Phase 3" section: kernels, BK chosen, accuracy ratios, bench table, thresholds, limitations.
Rules: same as Phase 2 (only these dirs; never git commit/stash/checkout/reset in ../pytorch; no run_upstream_tests.sh;
one heavy process at a time; never loosen the gates).
