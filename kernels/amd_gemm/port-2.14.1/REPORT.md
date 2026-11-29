# Port of Patches 11-14 from PyTorch v2.13.0 to v2.14.1

Target: PyTorch `v2.14.1` (`MACOSX_DEPLOYMENT_TARGET=14.0`, x86_64, `AMD Radeon Pro 5300M`).

## 1. Per-Patch Adaptations

- **Patch 11 (`11-amd-tiled-transpose-copy.patch`)** — *Required (not upstream in v2.14.1)*
  - `aten/src/ATen/native/mps/kernels/Copy.metal`: Upstream added `inner_contiguous_scatter`, `inner_contiguous_copy`, and `contiguous_byte_copy`, shifting EOF from line 69 to line 167. Appended `transpose_copy` and its 8 `REGISTER_TRANSPOSE_COPY` instantiations identically after `contiguous_byte_copy`. Compiled cleanly under both `-std=metal3.1` and `-std=metal4.0 -mmacos-version-min=26.2`.
  - `aten/src/ATen/native/mps/operations/Copy.mm`: Upstream added `contiguous_copy_kernel_mps`, `exec_inner_contiguous_scatter`, `inner_contiguous_scatter_mps`, and `buffer_with_offset_from_tensor`, shifting `copy_cast_kernel_mps` (line 32) and `copy_kernel_mps` (line 343). Also `if (sameDataType)` in `copy_kernel_mps` now dispatches `contiguous_copy_kernel_mps` (which uses `MetalKernelFunction::setArg` -> `mtl_setBuffer`, honoring `storage_offset` on flat dense byte runs), so `sameDenseStrides` works identically for both same-dtype and cross-dtype copies. Added `#include <array>`, `try_transpose_copy`, early check in `copy_cast_kernel_mps`, and `sameDenseStrides` in `copy_kernel_mps`.
- **Patch 12 (`12-mm-bmm-out-alias.patch`)** — *Required (not upstream in v2.14.1)*
  - `aten/src/ATen/native/mps/operations/LinearAlgebra.mm`: Line offsets shifted (`mm_out_mps_impl` alias check at line 1151, `bmm_out_mps_impl` at line 1620) due to upstream Metal GEMV (`try_mps_gemv`), LU/SVD/eigh/lstsq kernels, and `namespace mps` restructuring. Logic identical.
- **Patch 13 (`13-amd-half-gemm-kernels.patch`)** — *Required*
  - `aten/src/ATen/native/mps/kernels/AmdGemm.h`, `aten/src/ATen/native/mps/kernels/AmdGemm.metal`: Verbatim port from v2.13.0. Auto-discovered via `file(GLOB_RECURSE native_mps_metal CONFIGURE_DEPENDS "native/mps/*.metal")` (`aten/src/ATen/CMakeLists.txt:135`) and `METAL_HEADER_DEPS` (`cmake/Metal.cmake:13`); compiles with 0 warnings under both Metal 3.1 and Metal 4.0.
  - `aten/src/ATen/native/mps/operations/LinearAlgebra.mm`: Placed `namespace amd_gemm_shader` inside `namespace at::native::mps { namespace { ... } }` directly after `lib` (lines 76-87) to match v2.14.1's namespace layout. Inserted `amd_gemm_choose_sk`, `amd_gemm_launch_single`, `amd_gemm_launch_splitk`, and `try_amd_half_gemm` after `amd_half_bmm_via_fp32`, and hooked `try_amd_half_gemm` before `amd_half_gemm_via_fp32` (and thus before upstream's new `try_mps_gemv`) in `mm_out_mps_impl` and `addmm_out_mps_impl`. All headers (`<ATen/ops/empty.h>`, `<fmt/format.h>`, `<c10/util/env.h>`) already present.
- **Patch 14 (`14-amd-half-gemm-fast-mode.patch`)** — *Required*
  - `aten/src/ATen/native/mps/kernels/AmdGemm.metal`: Verbatim append of `namespace amd_gemm_fast` and 4 `DEFINE_AMD_GEMM_FAST_F16` kernels (`64x128_nn`, `64x128_nt`, `64x64_nn`, `64x64_nt`).
  - `aten/src/ATen/native/mps/operations/LinearAlgebra.mm`: Line offset adaptation only; `at::globalContext().allowFP16AccumulationCuBLAS()` and `torch._C._get/_set_cublas_allow_fp16_accumulation` are unchanged in v2.14.1.
  - `torch/backends/mps/__init__.py`: File was byte-identical to v2.13.0; verbatim append of `_MPSMatmulModule` and `matmul = _MPSMatmulModule()`.

## 2. Build Status

- **Wheel:** `dist/candidates/v2.14.1-p14/torch-2.14.1-cp312-cp312-macosx_14_0_x86_64.whl` (161,973,157 bytes delocated; `delocate-listdeps` reports zero external non-system dylib dependencies).
- **Build note (stale CMake cache):** First incremental build attempt failed at target `[446/2104]` (`third_party/fbgemm/src/QuantUtilsAvx512.cc:428`) because `pytorch/build/CMakeCache.txt` carried over from v2.13.0 had `CXX_AVX512_FOUND=TRUE` with `CXX_AVX512_FLAGS` lacking `-mavx512bf16` (added in v2.14.1's `cmake/Modules/FindAVX.cmake`). Re-running the exact `build_torch.sh` command (no `--clean`) with `CMAKE_ARGS="-UCXX_AVX512_FOUND -UCXX_AVX512_FLAGS -UCXX_HAS_AVX512_1 -UCXX_HAS_AVX512_2 -UC_AVX512_FOUND -UC_AVX512_FLAGS -UC_HAS_AVX512_1 -UC_HAS_AVX512_2 -UITT_INCLUDE_DIR -UMKLDNN_INCLUDE_DIR"` refreshed those cache entries and built cleanly with **zero compile errors in any ported file**.
- **Venv:** `test-results/v2.14.1-p14/.venv` (`torch 2.14.1`, all 21 non-torch packages matching `test-results/v2.13.0-p14/.venv`, `torchvision 0.28.0` from `dist/v2.14.1/` with `--no-deps`, plus `pillow 13.0.0` required by `import torchvision`).

## 3. Verification Results (all saved in `test-results/v2.14.1-p14/`)

| Suite | Command / Mode | Result | vs v2.13.0-p14 |
|---|---|---|---|
| `half_gemm.txt` | `scripts/test_amd_half_gemm.py` (default) | **279 passed, 0 failed** (rc=0) | Identical (279/0) |
| `half_gemm_env0.txt` | `PYTORCH_MPS_AMD_GEMM=0 scripts/test_amd_half_gemm.py` | **279 passed, 0 failed** (rc=0) | Identical (279/0) |
| `transpose_copy.txt` | `scripts/test_amd_transpose_copy.py` | **140 passed, 0 failed, 2 skipped** (rc=0); `t_contiguous=3.617ms`, `t_to_float32=0.817ms`, `empty_f32_copy_t=3.797ms` | Identical counts (140/0/2); timings 3.778/0.878/3.914ms on 2.13 |
| `verify.txt` | `scripts/verify_mps_amd.py --keep-going` | **100 passed, 0 failed** (`ALL CHECKS PASSED`, rc=0); 2048^3 matmul fp32=2.62 / fp16=2.71 / bf16=2.42 TF | Identical (100/0) |
| `integrated.txt` | `kernels/amd_gemm/test_integrated.py` (default) | **529/529 passed, 0 failed** (shape 347/347, slice/out 106/106, autograd 76/76; rc=0) | Identical (529/529) |
| `integrated.txt` (sub `=0`) | `PYTORCH_MPS_AMD_GEMM=0` strict gate | **489/529 passed, 40 failed, 0 in patch09-fp32 region** (rc=2) | +12 passes vs 2.13 (477/529, 52 failed): upstream v2.14.1's `try_mps_gemv` now handles rank-1 (`M==1`/`N==1`) in fp32 instead of native MPSGraph |
| `integrated_fast.txt` | `kernels/amd_gemm/test_integrated.py --fast` | **569/569 passed, 0 failed** (shape 379/379, slice/out 114/114, autograd 76/76; 52 fast checks, 8 ovf30, rel/cpu med=2.33x max=2.46x, max_err/cpu med=1.51x max=3.48x; rc=0) | Identical (569/569; identical accuracy stats) |
| `integrated_fast.txt` (sub `=0`) | `PYTORCH_MPS_AMD_GEMM=0 --flag-on` strict gate | **489/529 passed, 40 failed, 0 in patch09-fp32 region** (rc=2) | Confirms `PYTORCH_MPS_AMD_GEMM=0` disables fast mode too |
| `torchvision_smoke.txt` | `allow_fp16_accumulation` alias sync + `nms` + `resnet18(weights=None)` fp32 & fp16 | **ALL PASSED** (rc=0): alias sync ok, `nms keep=[2, 0]` exact match, `resnet18` fp32 `rel=3.403e-07`, fp16 `rel=5.239e-04` | Clean |

## 4. Integrated Benchmark (`bench_integrated.py`, median of 25 iters)

### FP16: `v2.13.0-p14` vs `v2.14.1-p14` (default) vs `v2.14.1-p14` (fast)

| Op / Shape | 2.13 def ms (TF) | 2.14 def ms (TF) | 2.14 fast ms (TF) | Fast/Def | 2.13 GPU ms (GB/s) | 2.14 def GPU ms (GB/s) | 2.14 fast GPU ms (GB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| lin 4096x4096 M=1 | 0.439 (0.077) | 0.441 (0.076) | 0.377 (0.089) | 1.17x | 0.251 (133.8) | 0.253 (132.6) | 0.246 (136.5) |
| lin 4096x4096 M=2 | 0.356 (0.189) | 0.378 (0.178) | 0.394 (0.170) | 0.96x | 0.264 (127.0) | 0.268 (125.2) | 0.261 (128.6) |
| lin 4096x4096 M=4 | 0.391 (0.344) | 0.512 (0.262) | 0.413 (0.325) | 1.24x | 0.274 (122.3) | 0.278 (120.6) | 0.274 (122.6) |
| lin 4096x4096 M=8 | 0.629 (0.427) | 0.472 (0.569) | 0.405 (0.662) | 1.16x | 0.279 (120.3) | 0.284 (118.2) | 0.280 (119.8) |
| lin 4096x4096 M=16 | 0.876 (0.613) | 1.210 (0.444) | 0.523 (1.026) | 2.31x | 0.347 (96.7) | 0.350 (95.9) | 0.349 (96.2) |
| lin 4096x4096 M=32 | 0.823 (1.305) | 2.004 (0.536) | 0.728 (1.475) | 2.75x | 0.605 (55.4) | 0.608 (55.2) | 0.591 (56.8) |
| lin 4096x4096 M=64 | 2.115 (1.015) | 1.186 (1.811) | 1.537 (1.397) | 0.77x | 0.981 (34.2) | 0.986 (34.0) | 0.988 (34.0) |
| lin 4096x4096 M=512 | 7.575 (2.268) | 7.705 (2.230) | 5.198 (3.305) | **1.48x** | - | - | - |
| lin 4096x4096 M=2048 | 27.058 (2.540) | 27.296 (2.518) | 18.493 (3.716) | **1.48x** | - | - | - |
| lin 4096x11008 M=1 | 0.669 (0.135) | 0.746 (0.121) | 1.051 (0.086) | 0.71x | 0.565 (159.5) | 0.568 (158.9) | 0.566 (159.3) |
| lin 4096x11008 M=8 | 1.346 (0.536) | 1.107 (0.651) | 0.964 (0.748) | 1.15x | 0.606 (148.7) | 0.609 (148.0) | 0.610 (147.9) |
| lin 4096x11008 M=16 | 1.178 (1.225) | 1.824 (0.791) | 1.358 (1.063) | 1.34x | 0.895 (100.8) | 0.905 (99.7) | 0.908 (99.3) |
| lin 4096x11008 M=32 | 2.170 (1.330) | 2.193 (1.316) | 2.197 (1.314) | 1.00x | 1.473 (61.2) | 1.484 (60.8) | 1.492 (60.5) |
| lin 4096x11008 M=64 | 2.651 (2.177) | 3.057 (1.888) | 3.051 (1.892) | 1.00x | 2.416 (37.3) | 2.432 (37.1) | 2.439 (37.0) |
| lin 4096x11008 M=512 | 18.620 (2.480) | 18.562 (2.487) | 12.949 (3.566) | **1.43x** | - | - | - |
| lin 11008x4096 M=1 | 1.033 (0.087) | 0.974 (0.093) | 1.154 (0.078) | 0.84x | 0.590 (152.7) | 0.596 (151.3) | 0.598 (150.9) |
| lin 11008x4096 M=8 | 1.379 (0.523) | 1.454 (0.496) | 1.031 (0.699) | 1.41x | 0.670 (134.6) | 0.672 (134.2) | 0.673 (134.0) |
| lin 11008x4096 M=16 | 1.532 (0.942) | 1.742 (0.828) | 1.317 (1.095) | 1.32x | 0.871 (103.5) | 0.881 (102.3) | 0.885 (101.8) |
| lin 11008x4096 M=32 | 2.203 (1.310) | 1.779 (1.622) | 2.209 (1.306) | 0.81x | 1.458 (61.8) | 1.465 (61.5) | 1.470 (61.3) |
| lin 11008x4096 M=64 | 3.072 (1.879) | 3.084 (1.871) | 3.093 (1.866) | 1.00x | 2.382 (37.9) | 2.405 (37.5) | 2.410 (37.4) |
| lin 11008x4096 M=512 | 18.473 (2.499) | 18.698 (2.469) | 12.673 (3.643) | **1.48x** | - | - | - |
| mm 2048^3 | 7.114 (2.415) | 7.108 (2.417) | 5.080 (3.382) | **1.40x** | - | - | - |
| mm 4096^3 | 49.673 (2.767) | 49.722 (2.764) | 34.707 (3.960) | **1.43x** | - | - | - |

### BF16: `v2.13.0-p14` vs `v2.14.1-p14` (default) vs `v2.14.1-p14` (fast)

| Op / Shape | 2.13 def ms (TF) | 2.14 def ms (TF) | 2.14 fast ms (TF) | Fast/Def | 2.13 GPU ms (GB/s) | 2.14 def GPU ms (GB/s) | 2.14 fast GPU ms (GB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| lin 4096x4096 M=1 | 0.536 (0.063) | 0.492 (0.068) | 0.409 (0.082) | 1.20x | 0.252 (133.2) | 0.254 (132.3) | 0.255 (131.4) |
| lin 4096x4096 M=2 | 0.372 (0.181) | 0.410 (0.164) | 0.567 (0.118) | 0.72x | 0.265 (126.8) | 0.267 (125.5) | 0.266 (126.2) |
| lin 4096x4096 M=4 | 0.645 (0.208) | 0.439 (0.305) | 0.653 (0.206) | 0.67x | 0.275 (121.8) | 0.277 (121.3) | 0.280 (119.9) |
| lin 4096x4096 M=8 | 0.693 (0.387) | 0.423 (0.634) | 0.404 (0.665) | 1.05x | 0.284 (118.2) | 0.289 (115.9) | 0.289 (116.2) |
| lin 4096x4096 M=16 | 0.728 (0.738) | 1.143 (0.470) | 1.047 (0.513) | 1.09x | 0.381 (88.1) | 0.389 (86.2) | 0.390 (86.1) |
| lin 4096x4096 M=32 | 1.201 (0.894) | 2.122 (0.506) | 1.191 (0.901) | 1.78x | 0.670 (50.1) | 0.683 (49.2) | 0.684 (49.0) |
| lin 4096x4096 M=64 | 1.989 (1.080) | 1.572 (1.366) | 2.091 (1.027) | 0.75x | 1.120 (30.0) | 1.131 (29.7) | 1.131 (29.7) |
| lin 4096x4096 M=512 | 8.611 (1.995) | 8.618 (1.993) | 8.639 (1.989) | 1.00x | - | - | - |
| lin 4096x4096 M=2048 | 29.553 (2.325) | 29.847 (2.302) | 29.844 (2.303) | 1.00x | - | - | - |
| lin 4096x11008 M=1 | 0.902 (0.100) | 0.938 (0.096) | 1.264 (0.071) | 0.74x | 0.567 (159.2) | 0.570 (158.2) | 0.570 (158.3) |
| lin 4096x11008 M=8 | 1.256 (0.574) | 1.302 (0.554) | 0.818 (0.882) | 1.59x | 0.623 (144.7) | 0.630 (143.2) | 0.632 (142.8) |
| lin 4096x11008 M=16 | 1.158 (1.246) | 1.714 (0.842) | 1.185 (1.218) | 1.45x | 0.953 (94.6) | 0.961 (93.8) | 0.964 (93.6) |
| lin 4096x11008 M=32 | 2.271 (1.271) | 2.376 (1.214) | 2.386 (1.209) | 1.00x | 1.700 (53.0) | 1.721 (52.4) | 1.722 (52.4) |
| lin 4096x11008 M=64 | 3.410 (1.693) | 3.456 (1.670) | 3.438 (1.679) | 1.01x | 2.746 (32.8) | 2.783 (32.4) | 2.783 (32.4) |
| lin 4096x11008 M=512 | 21.320 (2.166) | 21.355 (2.162) | 21.346 (2.163) | 1.00x | - | - | - |
| lin 11008x4096 M=1 | 1.160 (0.078) | 1.146 (0.079) | 0.807 (0.112) | 1.42x | 0.593 (152.0) | 0.598 (150.9) | 0.597 (151.1) |
| lin 11008x4096 M=8 | 1.210 (0.596) | 1.414 (0.510) | 1.027 (0.703) | 1.38x | 0.692 (130.4) | 0.689 (130.8) | 0.689 (130.9) |
| lin 11008x4096 M=16 | 1.604 (0.900) | 1.587 (0.909) | 1.743 (0.828) | 0.91x | 0.976 (92.4) | 0.986 (91.5) | 0.988 (91.3) |
| lin 11008x4096 M=32 | 2.652 (1.088) | 2.438 (1.184) | 2.407 (1.199) | 1.01x | 1.679 (53.7) | 1.692 (53.3) | 1.668 (54.1) |
| lin 11008x4096 M=64 | 3.155 (1.829) | 3.500 (1.649) | 3.169 (1.821) | 1.10x | 2.782 (32.4) | 2.785 (32.4) | 2.784 (32.4) |
| lin 11008x4096 M=512 | 21.097 (2.189) | 21.086 (2.190) | 21.104 (2.188) | 1.00x | - | - | - |
| mm 2048^3 | 7.869 (2.183) | 7.864 (2.185) | 7.879 (2.180) | 1.00x | - | - | - |
| mm 4096^3 | 59.403 (2.314) | 59.401 (2.314) | 59.440 (2.312) | 1.00x | - | - | - |

Performance between `v2.13.0-p14` and `v2.14.1-p14` default mode is within 0.98x-1.00x across all GPU-batched and large-M compute rows (single-launch sync ms at small M fluctuates with macOS command-buffer scheduling jitter). Fast mode delivers 1.40x-1.48x on large fp16 GEMMs (up to **3.960 TFLOPS** on `mm 4096^3`) and leaves bf16 untouched (1.00x).

## 5. Patch Apply Verification

Applied `patches/pytorch/v2.14.1/{11,12,13,14}-*.patch` in order via `patch -p1 --batch --forward` onto a fresh copy of `kernels/amd_gemm/port-2.14.1/pre11/`:
- All 4 patches applied cleanly with zero fuzz and zero rejects.
- `diff -rq` over `aten/src/ATen/native/mps` and `cmp` on `torch/backends/mps/__init__.py` against `<workspace>/pytorch` matched **byte-for-byte**.

## 6. Open Problems

- **None in ported code or tests.**
- Minor build-environment note: reusing a `pytorch/build` directory from v2.13.0 across a v2.14.1 checkout leaves stale `CXX_AVX512_FLAGS`/`C_AVX512_FLAGS` (missing `-mavx512bf16`) in `CMakeCache.txt`, causing `third_party/fbgemm/src/QuantUtilsAvx512.cc` to fail unless those cache variables are unset or a clean/v2.14.1 build directory is used.
- `scripts/run_upstream_tests.sh` was intentionally not run per `PORT.md` rules (left for the reviewer).
