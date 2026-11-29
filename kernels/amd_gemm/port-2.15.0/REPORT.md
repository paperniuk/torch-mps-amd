# Port of Patches 11-14 from PyTorch v2.13.0 to v2.15.0

Target: PyTorch `v2.15.0` (`MACOSX_DEPLOYMENT_TARGET=15.0`, x86_64, `AMD Radeon Pro 5300M`).

## 1. Per-Patch Adaptations

- **Patch 11 (`11-amd-tiled-transpose-copy.patch`)** — *Required (not upstream in v2.15.0)*
  - `aten/src/ATen/native/mps/kernels/Copy.metal`: Identical to v2.14.1 (`inner_contiguous_scatter`, `inner_contiguous_copy`, `contiguous_byte_copy` end at line 168). Appended `transpose_copy` and its 8 `REGISTER_TRANSPOSE_COPY` instantiations after `contiguous_byte_copy`. Compiled with zero warnings under both `-std=metal3.1` and `-std=metal4.0 -mmacos-version-min=26.2`.
  - `aten/src/ATen/native/mps/operations/Copy.mm`:
    - Upstream made `copy_cast_kernel_mps` non-`static` (line 32, also called by `copy_from_mps_`), and removed the MPSGraph gather/scatter path and `dst_byte_offset` from `copy_kernel_mps` (line 355): `!sameDataType` now unconditionally routes to `copy_cast_kernel_mps` (where `TensorIterator` coalesces identical dense strides into a flat `copy_identity_dense_castout_ilp_*` kernel), while `sameMemFormat && sameDataType` routes to `contiguous_copy_kernel_mps` (`contiguous_byte_copy`, which honors `storage_offset` via `mtl_setBuffer`).
    - Added `#include <array>`, `try_transpose_copy`, early `try_transpose_copy` call in `copy_cast_kernel_mps`, and `sameDenseStrides` (without the removed `dst_byte_offset` term) OR'd into `sameMemFormat` in `copy_kernel_mps`.
    - **v2.15.0 `MPSProfiler` API adaptation:** Upstream deprecated streamless `beginProfileKernel()` (`TORCH_WARN_DEPRECATION` at `aten/src/ATen/mps/MPSProfiler.mm:341`). Updated `try_transpose_copy` to pass `stream` to `beginProfileKernel(pso, kernel_name, {src, dst}, stream)` and `endProfileKernel(pso, stream)`.
- **Patch 12 (`12-mm-bmm-out-alias.patch`)** — *Required (not upstream in v2.15.0)*
  - `aten/src/ATen/native/mps/operations/LinearAlgebra.mm`: Line offsets shifted (`mm_out_mps_impl` alias check at line 1270, `bmm_out_mps_impl` at line 1762) due to upstream Metal LU/SVD/eigh/QR/triangular_solve updates. Logic identical.
- **Patch 13 (`13-amd-half-gemm-kernels.patch`)** — *Required*
  - `aten/src/ATen/native/mps/kernels/AmdGemm.h`, `aten/src/ATen/native/mps/kernels/AmdGemm.metal`: Verbatim port from v2.13.0. Auto-discovered via `file(GLOB_RECURSE native_mps_metal CONFIGURE_DEPENDS "native/mps/*.metal")` (`aten/src/ATen/CMakeLists.txt:160`) and `METAL_HEADER_DEPS` (`cmake/Metal.cmake:13`); compiles with 0 warnings under both Metal 3.1 and Metal 4.0.
  - `aten/src/ATen/native/mps/operations/LinearAlgebra.mm`: Placed `namespace amd_gemm_shader` inside `namespace at::native { namespace mps { namespace { ... } } }` directly after `lib` (lines 87-93), inserted `amd_gemm_choose_sk`, `amd_gemm_launch_single`, `amd_gemm_launch_splitk`, and `try_amd_half_gemm` after `amd_half_bmm_via_fp32`, and hooked `try_amd_half_gemm` before `amd_half_gemm_via_fp32` (and upstream `try_mps_gemv`) in `mm_out_mps_impl` and `addmm_out_mps_impl`.
  - **v2.15.0 `MPSProfiler` API adaptation:** Updated `amd_gemm_launch_single` and `amd_gemm_launch_splitk` to pass `stream` to `beginProfileKernel(..., stream)` and `endProfileKernel(..., stream)`, eliminating `DeprecationWarning` spam and per-launch warning overhead.
- **Patch 14 (`14-amd-half-gemm-fast-mode.patch`)** — *Required*
  - `aten/src/ATen/native/mps/kernels/AmdGemm.metal`: Verbatim append of `namespace amd_gemm_fast` and 4 `DEFINE_AMD_GEMM_FAST_F16` kernels (`64x128_nn`, `64x128_nt`, `64x64_nn`, `64x64_nt`).
  - `aten/src/ATen/native/mps/operations/LinearAlgebra.mm`: Line offset adaptation only; `at::globalContext().allowFP16AccumulationCuBLAS()` (`aten/src/ATen/Context.h:416`) and `torch._C._get/_set_cublas_allow_fp16_accumulation` (`torch/csrc/Module.cpp:2250-2254`) are unchanged in v2.15.0.
  - `torch/backends/mps/__init__.py`: Byte-identical to v2.13.0/v2.14.1; verbatim append of `_MPSMatmulModule` and `matmul = _MPSMatmulModule()`.

## 2. Build Status

- **Wheel:** `dist/candidates/v2.15.0-p14/torch-2.15.0-cp312-cp312-macosx_15_0_x86_64.whl` (172,673,966 bytes delocated; `delocate-listdeps` reports zero external non-system dylib dependencies).
- **Build notes (stale CMake cache):** Reusing `pytorch/build/CMakeCache.txt` from v2.14.1 triggered oneDNN configure errors on upgraded `ONEDNN_*` options (`DNNL_CODE_COVERAGE=OFF` -> expects `NONE`; `DNNL_GPU_VENDOR=NONE` -> expects `INTEL`) plus a stale `SLEEF_SCRIPT_PATH` path. Passing `CMAKE_ARGS="-UCXX_AVX512_FOUND -UCXX_AVX512_FLAGS -UCXX_HAS_AVX512_1 -UCXX_HAS_AVX512_2 -UC_AVX512_FOUND -UC_AVX512_FLAGS -UC_HAS_AVX512_1 -UC_HAS_AVX512_2 -UITT_INCLUDE_DIR -UMKLDNN_INCLUDE_DIR -UCAN_COMPILE_METAL_FOUND -USLEEF_SCRIPT_PATH -UDNNL_* -UONEDNN_*"` to the exact `build_torch.sh` command (`--version 2.15.0 --deployment-target 15.0`, no `--clean`, no script edits) configured and built cleanly with **zero compile errors in any ported file**. A ~2.5-minute incremental rebuild after adding the `stream` argument to `beginProfileKernel`/`endProfileKernel` also built and delocated cleanly.
- **Venv:** `test-results/v2.15.0-p14/.venv` (`torch 2.15.0`, all 21 non-torch packages matching `test-results/v2.13.0-p14/.venv`, `torchvision 0.29.2` from `dist/torchvision-0.29.2-py3-none-macosx_14_0_x86_64.whl` with `--no-deps`, plus `pillow 13.0.0` required by `import torchvision`).

## 3. Verification Results (all saved in `test-results/v2.15.0-p14/`, zero `DeprecationWarning`s)

| Suite | Command / Mode | Result | vs v2.13.0-p14 |
|---|---|---|---|
| `half_gemm.txt` | `scripts/test_amd_half_gemm.py` (default) | **279 passed, 0 failed** (rc=0) | Identical (279/0) |
| `half_gemm_env0.txt` | `PYTORCH_MPS_AMD_GEMM=0 scripts/test_amd_half_gemm.py` | **279 passed, 0 failed** (rc=0) | Identical (279/0) |
| `transpose_copy.txt` | `scripts/test_amd_transpose_copy.py` | **140 passed, 0 failed, 2 skipped** (rc=0); `t_contiguous=3.602ms`, `t_to_float32=0.834ms`, `empty_f32_copy_t=3.809ms` | Identical counts (140/0/2); timings 3.778/0.878/3.914ms on 2.13 |
| `verify.txt` | `scripts/verify_mps_amd.py --keep-going` | **104 passed, 0 failed** (`ALL CHECKS PASSED`, rc=0); 2048^3 matmul fp32=2.62 / fp16=2.71 / bf16=2.41 TF | +4 passes vs 2.13/2.14 (100/0): upstream v2.15.0 added MPS `linalg.solve` complex64 (2) & `F.scaled_mm` (2) |
| `integrated.txt` | `kernels/amd_gemm/test_integrated.py` (default) | **529/529 passed, 0 failed** (shape 347/347, slice/out 106/106, autograd 76/76; rc=0) | Identical (529/529) |
| `integrated.txt` (sub `=0`) | `PYTORCH_MPS_AMD_GEMM=0` strict gate | **489/529 passed, 40 failed, 0 in patch09-fp32 region** (rc=2) | +12 passes vs 2.13 (477/529, 52 failed): upstream `try_mps_gemv` handles rank-1 (`M==1`/`N==1`) in fp32 (matches 2.14.1) |
| `integrated_fast.txt` | `kernels/amd_gemm/test_integrated.py --fast` | **569/569 passed, 0 failed** (shape 379/379, slice/out 114/114, autograd 76/76; 52 fast checks, 8 ovf30, rel/cpu med=2.33x max=2.46x, max_err/cpu med=1.51x max=3.48x; rc=0) | Identical (569/569; identical accuracy stats) |
| `integrated_fast.txt` (sub `=0`) | `PYTORCH_MPS_AMD_GEMM=0 --flag-on` strict gate | **489/529 passed, 40 failed, 0 in patch09-fp32 region** (rc=2) | Confirms `PYTORCH_MPS_AMD_GEMM=0` disables fast mode too |
| `torchvision_smoke.txt` | `allow_fp16_accumulation` alias sync + `nms` + `resnet18(weights=None)` fp32 & fp16 | **ALL PASSED** (rc=0): alias sync ok, `nms keep=[2, 0]` exact match, `resnet18` fp32 `rel=3.348e-07`, fp16 `rel=5.239e-04` | Clean |

## 4. Integrated Benchmark (`bench_integrated.py`, median of 25 iters)

### FP16: `v2.13.0-p14` vs `v2.15.0-p14` (default) vs `v2.15.0-p14` (fast)

| Op / Shape | 2.13 def ms (TF) | 2.15 def ms (TF) | 2.15 fast ms (TF) | Fast/Def | 2.13 GPU ms (GB/s) | 2.15 def GPU ms (GB/s) | 2.15 fast GPU ms (GB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| lin 4096x4096 M=1 | 0.457 (0.073) | 0.483 (0.070) | 0.382 (0.088) | 1.26x | 0.247 (135.7) | 0.256 (131.1) | 0.256 (131.1) |
| lin 4096x4096 M=2 | 0.408 (0.165) | 0.612 (0.110) | 0.395 (0.170) | 1.55x | 0.265 (126.8) | 0.267 (125.6) | 0.267 (125.8) |
| lin 4096x4096 M=4 | 0.390 (0.344) | 0.577 (0.233) | 0.420 (0.320) | 1.37x | 0.273 (122.7) | 0.279 (120.5) | 0.278 (120.9) |
| lin 4096x4096 M=8 | 0.642 (0.418) | 0.652 (0.412) | 0.458 (0.586) | 1.42x | 0.277 (121.1) | 0.282 (118.9) | 0.282 (118.8) |
| lin 4096x4096 M=16 | 1.016 (0.529) | 1.188 (0.452) | 0.452 (1.188) | 2.63x | 0.346 (97.1) | 0.351 (95.6) | 0.351 (95.7) |
| lin 4096x4096 M=32 | 1.865 (0.576) | 2.028 (0.530) | 1.166 (0.921) | 1.74x | 0.602 (55.7) | 0.608 (55.2) | 0.607 (55.3) |
| lin 4096x4096 M=64 | 2.095 (1.025) | 2.198 (0.977) | 2.133 (1.007) | 1.03x | 0.979 (34.3) | 0.983 (34.1) | 0.983 (34.1) |
| lin 4096x4096 M=512 | 7.654 (2.245) | 7.651 (2.245) | 5.237 (3.280) | **1.46x** | - | - | - |
| lin 4096x4096 M=2048 | 26.963 (2.549) | 27.058 (2.540) | 18.398 (3.735) | **1.47x** | - | - | - |
| lin 4096x11008 M=1 | 0.996 (0.091) | 0.971 (0.093) | 0.884 (0.102) | 1.10x | 0.565 (159.6) | 0.568 (158.8) | 0.568 (158.8) |
| lin 4096x11008 M=8 | 1.316 (0.548) | 1.249 (0.577) | 1.272 (0.567) | 0.98x | 0.606 (148.9) | 0.611 (147.6) | 0.611 (147.7) |
| lin 4096x11008 M=16 | 1.631 (0.885) | 1.907 (0.757) | 1.198 (1.204) | 1.59x | 0.890 (101.3) | 0.903 (99.9) | 0.906 (99.6) |
| lin 4096x11008 M=32 | 2.184 (1.321) | 2.087 (1.383) | 2.184 (1.321) | 0.96x | 1.470 (61.3) | 1.484 (60.7) | 1.489 (60.6) |
| lin 4096x11008 M=64 | 3.024 (1.908) | 3.048 (1.894) | 3.052 (1.891) | 1.00x | 2.403 (37.5) | 2.423 (37.2) | 2.432 (37.1) |
| lin 4096x11008 M=512 | 18.461 (2.501) | 18.477 (2.499) | 12.923 (3.573) | **1.43x** | - | - | - |
| lin 11008x4096 M=1 | 0.779 (0.116) | 0.778 (0.116) | 1.141 (0.079) | 0.68x | 0.594 (151.8) | 0.596 (151.2) | 0.597 (151.0) |
| lin 11008x4096 M=8 | 1.068 (0.675) | 1.319 (0.547) | 0.996 (0.725) | 1.33x | 0.676 (133.3) | 0.674 (133.7) | 0.673 (134.0) |
| lin 11008x4096 M=16 | 1.656 (0.871) | 1.766 (0.817) | 1.324 (1.090) | 1.33x | 0.868 (103.9) | 0.879 (102.5) | 0.882 (102.2) |
| lin 11008x4096 M=32 | 2.186 (1.320) | 2.214 (1.304) | 2.024 (1.425) | 1.09x | 1.455 (62.0) | 1.464 (61.6) | 1.468 (61.4) |
| lin 11008x4096 M=64 | 3.021 (1.910) | 3.070 (1.880) | 3.079 (1.874) | 1.00x | 2.378 (37.9) | 2.395 (37.7) | 2.403 (37.5) |
| lin 11008x4096 M=512 | 18.387 (2.511) | 18.606 (2.481) | 12.625 (3.657) | **1.47x** | - | - | - |
| mm 2048^3 | 7.088 (2.424) | 7.090 (2.423) | 5.095 (3.372) | **1.39x** | - | - | - |
| mm 4096^3 | 49.535 (2.775) | 49.532 (2.775) | 34.409 (3.994) | **1.44x** | - | - | - |

### BF16: `v2.13.0-p14` vs `v2.15.0-p14` (default) vs `v2.15.0-p14` (fast)

| Op / Shape | 2.13 def ms (TF) | 2.15 def ms (TF) | 2.15 fast ms (TF) | Fast/Def | 2.13 GPU ms (GB/s) | 2.15 def GPU ms (GB/s) | 2.15 fast GPU ms (GB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| lin 4096x4096 M=1 | 0.486 (0.069) | 0.484 (0.069) | 0.450 (0.075) | 1.08x | 0.251 (133.5) | 0.255 (131.4) | 0.246 (136.3) |
| lin 4096x4096 M=2 | 0.386 (0.174) | 0.405 (0.166) | 0.384 (0.175) | 1.05x | 0.242 (138.4) | 0.269 (124.9) | 0.263 (127.8) |
| lin 4096x4096 M=4 | 0.396 (0.339) | 0.588 (0.228) | 0.398 (0.337) | 1.48x | 0.275 (121.8) | 0.280 (119.9) | 0.273 (122.8) |
| lin 4096x4096 M=8 | 0.570 (0.471) | 0.697 (0.385) | 0.457 (0.587) | 1.52x | 0.284 (118.1) | 0.291 (115.1) | 0.284 (118.0) |
| lin 4096x4096 M=16 | 1.071 (0.501) | 1.088 (0.493) | 0.558 (0.963) | 1.95x | 0.382 (87.7) | 0.390 (86.1) | 0.388 (86.5) |
| lin 4096x4096 M=32 | 1.469 (0.731) | 2.233 (0.481) | 0.857 (1.252) | 2.60x | 0.649 (51.7) | 0.682 (49.2) | 0.685 (49.0) |
| lin 4096x4096 M=64 | 2.052 (1.047) | 1.998 (1.075) | 1.704 (1.260) | 1.17x | 1.122 (29.9) | 1.127 (29.8) | 1.128 (29.8) |
| lin 4096x4096 M=512 | 8.579 (2.002) | 8.601 (1.997) | 8.630 (1.991) | 1.00x | - | - | - |
| lin 4096x4096 M=2048 | 29.667 (2.316) | 29.655 (2.317) | 29.697 (2.314) | 1.00x | - | - | - |
| lin 4096x11008 M=1 | 0.704 (0.128) | 1.253 (0.072) | 1.104 (0.082) | 1.14x | 0.566 (159.4) | 0.572 (157.7) | 0.572 (157.6) |
| lin 4096x11008 M=8 | 1.359 (0.531) | 1.369 (0.527) | 0.949 (0.760) | 1.44x | 0.627 (143.8) | 0.627 (143.7) | 0.631 (143.0) |
| lin 4096x11008 M=16 | 1.793 (0.805) | 1.902 (0.758) | 1.686 (0.856) | 1.13x | 0.950 (94.9) | 0.959 (94.1) | 0.958 (94.2) |
| lin 4096x11008 M=32 | 2.376 (1.215) | 2.407 (1.199) | 2.347 (1.230) | 1.03x | 1.696 (53.2) | 1.715 (52.6) | 1.714 (52.6) |
| lin 4096x11008 M=64 | 3.451 (1.673) | 3.437 (1.679) | 3.451 (1.672) | 1.00x | 2.746 (32.8) | 2.768 (32.6) | 2.775 (32.5) |
| lin 4096x11008 M=512 | 21.255 (2.172) | 21.289 (2.169) | 21.211 (2.177) | 1.00x | - | - | - |
| lin 11008x4096 M=1 | 0.972 (0.093) | 1.274 (0.071) | 0.742 (0.122) | 1.72x | 0.595 (151.7) | 0.598 (150.9) | 0.598 (150.7) |
| lin 11008x4096 M=8 | 1.426 (0.506) | 1.417 (0.509) | 0.966 (0.747) | 1.47x | 0.690 (130.7) | 0.690 (130.7) | 0.693 (130.1) |
| lin 11008x4096 M=16 | 1.737 (0.831) | 1.861 (0.775) | 1.438 (1.003) | 1.29x | 0.972 (92.8) | 0.983 (91.8) | 0.983 (91.7) |
| lin 11008x4096 M=32 | 2.258 (1.278) | 2.419 (1.193) | 2.362 (1.222) | 1.02x | 1.677 (53.8) | 1.686 (53.5) | 1.690 (53.4) |
| lin 11008x4096 M=64 | 3.472 (1.662) | 3.439 (1.678) | 3.503 (1.648) | 0.98x | 2.771 (32.5) | 2.777 (32.5) | 2.777 (32.5) |
| lin 11008x4096 M=512 | 21.059 (2.192) | 21.087 (2.190) | 21.036 (2.195) | 1.00x | - | - | - |
| mm 2048^3 | 7.834 (2.193) | 7.855 (2.187) | 7.863 (2.185) | 1.00x | - | - | - |
| mm 4096^3 | 59.172 (2.323) | 59.212 (2.321) | 59.189 (2.322) | 1.00x | - | - | - |

Performance between `v2.13.0-p14` and `v2.15.0-p14` default mode is within 0.97x-1.00x across GPU-batched and large-M compute rows (single-launch sync ms at small M fluctuates with macOS command-buffer scheduling jitter). Fast mode delivers **1.39x-1.47x** on large fp16 GEMMs (up to **3.994 TFLOPS** on `mm 4096^3`) and leaves bf16 untouched (1.00x).

## 5. Patch Apply Verification

Applied `patches/pytorch/v2.15.0/{11,12,13,14}-*.patch` in order via `patch -p1 --batch --forward` onto a fresh copy of `kernels/amd_gemm/port-2.15.0/pre11/`:
- All 4 patches applied cleanly with zero fuzz and zero rejects.
- `cmp` on all 6 ported/new files (`Copy.metal`, `Copy.mm`, `AmdGemm.h`, `AmdGemm.metal`, `LinearAlgebra.mm`, `torch/backends/mps/__init__.py`) and `diff -rq` over `aten/src/ATen/native/mps` (excluding pre-existing untracked `pre11/.../operations/BinaryKernel.h` absent from `pytorch/`) matched `<workspace>/pytorch` **byte-for-byte**.

## 6. Open Problems

- **None in ported code or tests.**
- Minor build-environment note: reusing `pytorch/build` from v2.14.1 across a v2.15.0 checkout leaves stale `DNNL_*`/`ONEDNN_*` (`DNNL_CODE_COVERAGE=OFF`, `DNNL_GPU_VENDOR=NONE`) and `SLEEF_SCRIPT_PATH` entries in `CMakeCache.txt` unless unset via `CMAKE_ARGS` or built in a clean directory.
- `scripts/run_upstream_tests.sh` was intentionally not run per `PORT.md` rules (left for the reviewer).
