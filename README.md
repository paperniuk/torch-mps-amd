# torch-mps-amd

PyTorch **2.12–2.15** (and matching TorchVision) with native **MPS (Metal 3)** GPU acceleration for **Intel Macs (`x86_64`) with AMD Radeon GPUs** on **macOS 14+ (Sonoma / Sequoia / Tahoe)**.

Official PyTorch dropped prebuilt `macOS x86_64` wheels after `2.2.2` and gates modern MPS features on Apple Silicon unified memory (`hasUnifiedMemory`, `MTLGPUFamilyApple7`, `simdgroup_matrix`, and Metal 4 MPP). `torch-mps-amd` maintains minimal, auditable per-version patch series, self-contained wheels (`delocate`-bundled with `libomp` / `libpng`), a hardware verification suite, and a PEP 503 wheel index hosted on GitHub Pages + GitHub Releases.

### Who is this for

Developers and users of Python ML applications that run on top of PyTorch and want to use the AMD GPU in an Intel Mac instead of the CPU, for example:

- **Image / video generation** — node-based UIs such as ComfyUI and pipelines built on Hugging Face `diffusers`;
- **LLM inference and fine-tuning** — Hugging Face `transformers` / `peft`, Unsloth-based tools, and similar;
- **General PyTorch work** — research code, notebooks, and TorchVision models on `device="mps"`.

These wheels are drop-in replacements for the `torch` / `torchvision` packages, so such applications are expected to work without code changes. Whether a particular application works depends on its own requirements (Python version, minimum PyTorch version, CUDA-only extensions, VRAM). The projects named above are examples of the PyTorch ecosystem only; see the [disclaimer](#disclaimer--trademarks).

---

## Quick Install

Wheels for **PyTorch 2.13.0, 2.14.1 and 2.15.0** are published as [GitHub Releases](https://github.com/paperniuk/torch-mps-amd/releases)
and served from a PEP 503 index. Pin torch and the matching TorchVision together (see the table below):

```bash
uv pip install torch==2.15.0 torchvision==0.29.2 \
  --extra-index-url https://paperniuk.github.io/torch-mps-amd/whl/
```

*(Works identically with `pip install ... --extra-index-url ...`. On macOS 14 use `torch==2.14.1 torchvision==0.28.0`.)*

### Patch series status (`Python 3.12 · macOS x86_64`)

| PyTorch | TorchVision | Min macOS | Patches | Status |
| :--- | :--- | :--- | :--- | :--- |
| `2.13.0` | `0.27.1` | **macOS 14.0+** | [13 patches](patches/pytorch/v2.13.0/) | Released ([`v2.13.0-r1`](https://github.com/paperniuk/torch-mps-amd/releases/tag/v2.13.0-r1)), tested on Radeon Pro 5300M |
| `2.14.1` | `0.28.0` | **macOS 14.0+** | [13 patches](patches/pytorch/v2.14.1/) | Released ([`v2.14.1-r1`](https://github.com/paperniuk/torch-mps-amd/releases/tag/v2.14.1-r1)), tested on Radeon Pro 5300M |
| `2.15.0` | `0.29.2` | **macOS 15.0+** | [13 patches](patches/pytorch/v2.15.0/) | Released ([`v2.15.0-r1`](https://github.com/paperniuk/torch-mps-amd/releases/tag/v2.15.0-r1)), tested on Radeon Pro 5300M |
| `2.12.1` | `0.26.0` | **macOS 14.0+** | [6 patches](patches/pytorch/v2.12.1/) | Deferred |

Verify GPU acceleration:

```bash
python -c "import torch; print(torch.__version__, 'MPS:', torch.backends.mps.is_available(), 'cores:', torch._C._mps_get_core_count()); x = torch.randn(1024, 1024, device='mps'); print((x @ x).mean().item())"
```

---

## Target Hardware & OS Compatibility

**Minimum OS:** **macOS 14.0 (Sonoma)** for PyTorch `2.12`–`2.14`, **macOS 15.0 (Sequoia)** for PyTorch `2.15+` (`macOS 26 Tahoe` supported across all versions).

**GPU Requirement:** Metal 3 (`MTLGPUFamilyMetal3`).

### Tier 1 — AMD RDNA 1 & RDNA 2 (Wave32 native)

RDNA 1 and RDNA 2 match Apple Silicon's 32-lane simdgroup width (`threadExecutionWidth == 32`). Verified end-to-end across all 18,563 kernels in `kernels_basic.metallib` plus numerical tests against CPU.

| Architecture | GPU | VRAM | Mac Models | Latest macOS |
| :--- | :--- | :--- | :--- | :--- |
| **RDNA 1** | Radeon Pro 5300M *(tested)* | 4 GB | MacBook Pro 16" (2019) | Tahoe 26 |
| **RDNA 1** | Radeon Pro 5500M | 4 / 8 GB | MacBook Pro 16" (2019) | Tahoe 26 |
| **RDNA 1** | Radeon Pro 5600M | 8 GB | MacBook Pro 16" (2019) | Tahoe 26 |
| **RDNA 1** | Radeon Pro 5300 / 5500 XT / 5700 / 5700 XT | 4–16 GB | iMac 27" (2020) | Tahoe 26 |
| **RDNA 1** | Radeon Pro W5500X / W5700X | 8 / 16 GB | Mac Pro (2019) | Tahoe 26 |
| **RDNA 2** | Radeon Pro W6600X / W6800X / W6800X Duo / W6900X | 8–64 GB | Mac Pro (2019) | Tahoe 26 |
| **RDNA 1/2** | Desktop RX 5000 / RX 6000 Series (macOS-supported) | 8–16 GB | Thunderbolt eGPU / Mac Pro PCIe | Sequoia 15 / Tahoe 26 |

### Tier 2 — AMD Vega / GCN 5 (Experimental — Wave64)

| Architecture | GPU | VRAM | Mac Models | Latest macOS |
| :--- | :--- | :--- | :--- | :--- |
| **Vega (GCN 5)** | Radeon Pro Vega 16 / Vega 20 | 4 GB | MacBook Pro 15" (2018–2019), iMac (2019) | Sequoia 15 |
| **Vega (GCN 5)** | Radeon Pro Vega 48 | 8 GB | iMac (2019) | Sequoia 15 |
| **Vega (GCN 5)** | Radeon Pro Vega 56 / 64 / 64X | 8 / 16 GB | iMac Pro (2017) | Sequoia 15 |
| **Vega (GCN 5)** | Radeon Pro Vega II / Vega II Duo | 32 / 64 GB | Mac Pro (2019) | Tahoe 26 |

> **Note for Vega (GCN 5) users:** GCN 5 executes Wave64 (`threadExecutionWidth == 64`), whereas upstream PyTorch Metal kernels currently assume `simdgroup_size = 32`. Basic MPSGraph ops (`matmul`, `Conv2d`, `SDPA`) work, while custom SIMD reduction/scan kernels may produce inaccurate results until Wave64 support lands. Please run `python scripts/verify_mps_amd.py` on Vega hardware and report the output in an issue!

---

## Using with ComfyUI and Unsloth Studio

Tested on a Radeon Pro 5300M (4 GB) with `torch==2.15.0` + `torchvision==0.29.2` from this index.

**ComfyUI.** Stock ComfyUI treats every MPS device as unified memory, so on a 4 GB Radeon it plans with system RAM. Branch [`paperniuk/ComfyUI@amd-mps-discrete-pr`](https://github.com/paperniuk/ComfyUI/tree/amd-mps-discrete-pr) adds discrete-MPS handling: real VRAM, LOW_VRAM state, fp16, capped attention/VAE tiles, and `--fast fp16_accumulation` mapped to patch 14.

| SD1.5 inpaint 512², 20 steps | Time | Peak memory |
| --- | ---: | ---: |
| upstream ComfyUI | 158 s | treated as 12.9 GB shared |
| discrete-MPS branch | 41 s | 2.5 GB VRAM |
| + `--fast fp16_accumulation` | 38 s | 2.5 GB VRAM |

**Unsloth Studio (diffusion).** Branch [`paperniuk/unsloth@amd-mps-discrete-studio`](https://github.com/paperniuk/unsloth/tree/amd-mps-discrete-studio) runs Z-Image-Turbo, FLUX.3 Klein and Qwen-Image GGUF in 4 GB. Dense text encoders use native torch BF16 on these wheels, large Q8_0 projections go through torch GEMM, and fused Metal kernels are kept only where they still win (Q2_K–Q5_K, INT4). Set `UNSLOTH_MPS_FP16_ACCUMULATION=1` for about 17% faster Qwen-Image denoising.

## Environment Variables & Multi-GPU Support

On Mac Pro (2019), Duo MPX cards, or MacBook Pro + eGPU setups, `torch-mps-amd` automatically picks the eligible Metal 3 discrete GPU with the largest VRAM (and prefers external eGPUs on ties). You can override selection explicitly:

| Variable | Description |
| :--- | :--- |
| `PYTORCH_MPS_DEVICE_NAME` | Case-insensitive substring match against Metal device name (e.g., `W6800X`, `6800`, `5300M`). |
| `PYTORCH_MPS_DEVICE_INDEX` | 0-based index among eligible Metal 3 devices. |
| `PYTORCH_ENABLE_MPS_FALLBACK=1` | Transparently run unimplemented rare MPS ops on CPU. |
| `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` | Allow Metal to page beyond dedicated VRAM into system RAM for large models (slower over PCIe, prevents early OOM on 4–8 GB GPUs). |
| `PYTORCH_MPS_AMD_GEMM=0` | *(2.13 patch series)* Disable the custom AMD fp16/bf16 GEMM kernels (including fast mode) and use the fp32-staged fallback. Read once per process. |

---

## fp16 / bf16 Matmul on AMD (PyTorch 2.13 patch series)

Native MPS fp16/bf16 matmul on AMD GPUs is slow and, for some shapes, wrong (fp16 partial sums, garbage bf16 results on odd shapes). The 2.13 series (`patches/pytorch/v2.13.0/09`–`14`) replaces it with custom Metal kernels for `mm` / `addmm` / `nn.Linear` on non-Apple7 GPUs. No code changes are needed.

**Default (exact) mode** accumulates in fp32 with one final rounding, so fp16/bf16 results match CPU accuracy. Radeon Pro 5300M, `nn.Linear`, fp16 (GPU time, bf16 is similar):

| Workload | fp32-staged path (patch 09) | Custom kernels (patch 13) |
| :--- | :--- | :--- |
| Decode `M=1`, 4096×4096 | 0.53 ms (64 GB/s) | **0.25 ms** (135 GB/s) |
| Decode `M=1`, 4096→11008 | 15.7 ms | **0.56 ms** |
| `M=8` / `M=64`, 4096×4096 | 2.9 / 2.6 ms | **0.28 / 0.92 ms** |
| Large GEMM 4096³ | 2.23 TFLOPS | **2.77 TFLOPS** (≈ the GPU's measured fp32 peak) |

Shapes or layouts the kernels do not cover (e.g. transposed-A weight gradients) fall back to an fp32-staged MPS path, which is also exact. `bmm` / SDPA are not covered yet.

**Fast mode (opt-in, fp16 only).** RDNA executes packed fp16 FMA at twice the fp32 rate. With fast mode on, large fp16 GEMMs (`M ≥ 128`, `N % 64 == 0`, `K % 32 == 0`) accumulate partial sums in fp16 and flush them to fp32 every 8 products:

```python
import torch
torch.backends.mps.matmul.allow_fp16_accumulation = True   # torch-mps-amd alias
torch.backends.cuda.matmul.allow_fp16_accumulation = True  # standard PyTorch name, same flag
```

Both names set the same global flag, can be toggled at runtime, and default to `False`. `torch.backends.mps.matmul` exists only in torch-mps-amd wheels; portable code should use the `cuda` name, which is the standard PyTorch flag for fp16 accumulation.

| | Exact (default) | Fast mode |
| :--- | :--- | :--- |
| fp16 4096³ / `nn.Linear` M=2048 | 2.54 TFLOPS | **3.8–3.9 TFLOPS** |
| Relative error vs CPU fp16 | 1.0× | ~1.8–2.4× (still ~3× more accurate than bf16) |

Recommended for inference and image generation (e.g. ComfyUI with `--force-fp16`); keep it off for training. It has no effect on bf16 (RDNA has no packed bf16 math) or on decode-sized `M < 128`, which is memory-bound.

---

## Patch Series (`patches/pytorch/v2.15.0/`)

All changes relative to upstream PyTorch `v2.15.0` start with three platform patches:

1. **`01-mps-discrete-device-and-allocator.patch`**
   - Enables Metal 3 (`MTLGPUFamilyMetal3`) devices alongside `Apple7+`, selects discrete GPU with largest VRAM (plus `PYTORCH_MPS_DEVICE_NAME` / `PYTORCH_MPS_DEVICE_INDEX`).
   - Queries AMD Compute Unit count from IOKit (`GPUConfigurationVariable`: `NumSE * NumSH * NumCUPerSH`) via `[device registryID]` so GEMV/UpSample heuristics do not collapse to 1 core.
   - Gates Metal 4.0 / MPP (`kernels_40.metallib`) to `Apple7+` so AMD GPUs cleanly run Metal 3.1/3.2 (`kernels_basic.metallib`).
   - Removes the `hasUnifiedMemory` restriction in `MPSAllocator`: uses `MTLStorageModePrivate` placement heaps in discrete VRAM and direct `MTLResourceStorageModeShared` buffers for scalars and `pin_memory` / `non_blocking` transfers.
2. **`02-metal-amd-compiler-intrinsics.patch`**
   - Replaces `simd_shuffle_and_fill_{up,down}` (which fails in Apple's AMD Metal SC compiler) with `simd_shuffle_{up,down}` + active-lane-aware masks in `c10/metal/reduction_utils.h`, `ScanKernel.metal`, and `Indexing.metal`.
3. **`03-non-apple7-simdgroup-fallbacks.patch`**
   - Routes all 6 Apple-only `simdgroup_matrix` kernel families to GPU MPSGraph / tiled Metal fallbacks on `!APPLE_7_PLUS`:
     - `Attention.mm` (SDPA prefill -> MPSGraph)
     - `Convolution.mm` (`Conv1d` -> MPSGraph 2D, `Conv3d` -> batched 2D MPSGraph slices)
     - `Quantized.mm` (`_weight_int8pack_mm` -> MPSGraph)
     - `LinearAlgebra.{metal,mm}` (`lu_factor`/`lu_solve` -> tiled scalar GEMM, `applySYRK` -> scalar path, `triangular_solve`, `cholesky` 32-thread diagonal dispatch, plus uniform `threadgroup_barrier` fixes in `laswpGatherLU` and `luStreamPivot`)
     - `ScaledMM.mm` (`_scaled_mm` -> `at::mm` + scale/bias)
     - `GroupedMM.mm` (`_grouped_mm` -> per-group `at::mm`)

On top of those, every supported version carries the AMD-specific fixes:
`04` non-negative bind offset in `flip` (2.15.0 only), `05` branch-free bitonic sort compare, `06` strided-output Metal matmul path, `07` strided-output conv scratch, `08` int64 `prod` on the innermost axis (2.13.0 / 2.14.1 only), `09` fp16/bf16 GEMM via fp32, `10` `linear` backward with 1-D weight, `11` tiled transpose copy (`.t().contiguous()` 7–60× faster), `12` `mm`/`bmm` with `out=` aliasing an input, `13` custom fp16/bf16 GEMM/GEMV kernels, `14` opt-in fp16 accumulation fast mode.
Patches `11`–`14` behave identically on 2.13.0, 2.14.1 and 2.15.0 (bit-identical default-mode output; only upstream API drift was adapted).

---

## Building from Source & Releasing

### Prerequisites
- macOS 15+ on `x86_64` with Xcode Command Line Tools / full Xcode (for `metal` / `metallib`)
- Homebrew `libomp`, `ninja`, `cmake` (and `libpng`/`libjpeg` for TorchVision)
- Python 3.11 / 3.12 / 3.13 + `uv` (or `pip`), `delocate`

### Build Portable Wheels

```bash
# 1. Build PyTorch 2.15.0 wheel (bundled with libomp via delocate, macOS 15.0+ target)
./scripts/build_torch.sh --pytorch-dir ../pytorch --out-dir ./dist

# 2. Build matching TorchVision 0.29.2 wheel (bundled with libpng via delocate)
./scripts/build_torchvision.sh --vision-dir ../vision --out-dir ./dist

# 3. Verify all Metal shaders + numerical parity on local AMD GPU
python scripts/verify_mps_amd.py
```

### Publish to GitHub Releases + PEP 503 Index

```bash
# Uploads wheels in ./dist to a GitHub Release and updates docs/whl/*/index.html
python scripts/update_index.py \
  --repo paperniuk/torch-mps-amd \
  --tag v2.13.0-r1 \
  --wheels-dir ./dist \
  --index-dir ./docs/whl \
  --upload
```

Enable **GitHub Pages** on the repository pointing to `main` -> `/docs`.

---

## Disclaimer & Trademarks

`torch-mps-amd` is an independent, community-maintained project. It is **not affiliated with, endorsed by, or sponsored by** the PyTorch Foundation, the Linux Foundation, Meta, Apple, AMD, Hugging Face, Comfy Org / ComfyUI, Unsloth AI, or any other project or company mentioned here. Mentions of third-party software describe intended technical compatibility only and do not imply that those projects test, support, or recommend these wheels.

PyTorch, the PyTorch logo and any related marks are trademarks of The Linux Foundation. Apple, Mac, macOS and Metal are trademarks of Apple Inc. AMD, Radeon and RDNA are trademarks of Advanced Micro Devices, Inc. All other names and trademarks are the property of their respective owners and are used here for identification purposes only.

The code in this repository (patches, kernels, scripts) is released under the [BSD 3-Clause License](LICENSE). The wheels are built from upstream PyTorch / TorchVision source with the patches in this repository applied. Upstream code remains under its original licenses (PyTorch: BSD-3-Clause, with third-party components under their own licenses); the upstream license files are shipped inside each wheel (`*.dist-info/licenses/`).

The software is provided **"as is", without warranty of any kind**. It is a non-official build for unsupported hardware: results may differ from official PyTorch builds, and the opt-in fp16 fast mode trades accuracy for speed. Validate outputs before relying on them, especially for training, scientific, medical, financial or other high-stakes use.
