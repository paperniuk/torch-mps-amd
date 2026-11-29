#!/usr/bin/env python3
"""Correctness and timing checks for PyTorch MPS tiled transpose(+cast) copy."""

import argparse
import statistics
import sys
import time
from typing import Callable, Optional

import torch

SAME_DTYPES = (
    torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32,
    torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.complex64,
)
CAST_PAIRS = (
    (torch.float16, torch.float32), (torch.float32, torch.float16),
    (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16),
    (torch.int32, torch.float32),  # non-fast-path control
)
INT_RANGES = {
    torch.bool: (0, 2), torch.uint8: (0, 256), torch.int8: (-128, 128),
    torch.int16: (-32768, 32768), torch.int32: (-100000, 100000), torch.int64: (-100000, 100000),
}


def dname(dt: torch.dtype) -> str:
    return str(dt).replace("torch.", "")


def make_tensor(shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    if dtype in INT_RANGES:
        lo, hi = INT_RANGES[dtype]
        return torch.randint(lo, hi, shape, dtype=dtype)
    if dtype == torch.complex64:
        return torch.complex(torch.randn(shape), torch.randn(shape))
    return torch.randn(shape, dtype=torch.float32).to(dtype)


def copy_t(t: torch.Tensor, dst_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    src = t.t() if t.ndim == 2 else t.mT
    return torch.empty(src.shape, dtype=dst_dtype or t.dtype, device=t.device).copy_(src)


def copy_offset_dst(t: torch.Tensor, offset: int, dst_dtype: torch.dtype) -> torch.Tensor:
    src = t.t()
    m, n = src.shape
    buf = torch.empty(offset + m * n + 19, dtype=dst_dtype, device=t.device).fill_(7)
    buf.narrow(0, offset, m * n).view(m, n).copy_(src)
    return buf


class Runner:
    def __init__(self) -> None:
        self.passed = self.failed = self.skipped = 0

    def record(self, status: str, name: str, detail: str = "") -> None:
        self.passed += status == "PASS"
        self.failed += status == "FAIL"
        self.skipped += status == "SKIP"
        print(f"[{status}] {name}" + (f" ({detail})" if detail else ""), flush=True)

    def check(self, name: str, got_mps: torch.Tensor, ref_cpu: torch.Tensor) -> None:
        got = got_mps.cpu()
        if got.dtype == ref_cpu.dtype and got.shape == ref_cpu.shape and torch.equal(got, ref_cpu):
            self.record("PASS", name)
            return
        detail = f"dtype={got.dtype}/{ref_cpu.dtype} shape={tuple(got.shape)}/{tuple(ref_cpu.shape)}"
        if got.dtype == ref_cpu.dtype and got.shape == ref_cpu.shape:
            try:
                detail += f" mismatches={int((got != ref_cpu).sum().item())}"
            except Exception:
                pass
        self.record("FAIL", name, detail)

    def run(self, name: str, x_cpu: torch.Tensor, op: Callable[[torch.Tensor], torch.Tensor], cleanup: bool = False) -> None:
        x_mps = got = ref = None
        big = cleanup or x_cpu.numel() >= 1_000_000
        try:
            ref = op(x_cpu)
            x_mps = x_cpu.to("mps")
            got = op(x_mps)
            self.check(name, got, ref)
        except Exception as exc:
            self.record("FAIL", name, f"{type(exc).__name__}: {exc}")
        finally:
            del x_mps, got, ref
            if big:
                torch.mps.empty_cache()


def run_dtypes_and_casts(r: Runner) -> None:
    for dt in SAME_DTYPES:
        x, dn = make_tensor((257, 259), dt), dname(dt)
        r.run(f"dtype/{dn}/t_contiguous", x, lambda t: t.t().contiguous())
        r.run(f"dtype/{dn}/empty_copy_t", x, lambda t: copy_t(t))
        r.run(f"dtype/{dn}/t_clone_contig", x, lambda t: t.t().clone(memory_format=torch.contiguous_format))
        del x
    for dt in (torch.uint8, torch.float16, torch.bfloat16, torch.float32, torch.int64, torch.complex64):
        x3 = make_tensor((3, 257, 129), dt)
        r.run(f"dtype/{dname(dt)}/3d_mT_contiguous", x3, lambda t: t.mT.contiguous())
        del x3
    for src_dt, dst_dt in CAST_PAIRS:
        tag = f"{dname(src_dt)}_to_{dname(dst_dt)}"
        x2 = make_tensor((257, 259), src_dt)
        r.run(f"cast/{tag}/t_to", x2, lambda t, d=dst_dt: t.t().to(d))
        r.run(f"cast/{tag}/transpose_to", x2, lambda t, d=dst_dt: t.transpose(-2, -1).to(d))
        r.run(f"cast/{tag}/empty_copy_t", x2, lambda t, d=dst_dt: copy_t(t, d))
        del x2
        x3 = make_tensor((3, 257, 129), src_dt)
        r.run(f"cast/{tag}/3d_transpose_to", x3, lambda t, d=dst_dt: t.transpose(-2, -1).to(d))
        r.run(f"cast/{tag}/3d_empty_copy_mT", x3, lambda t, d=dst_dt: copy_t(t, d))
        del x3


def run_shapes(r: Runner, quick: bool) -> None:
    shapes_2d = (
        (256, 256), (4096, 4096), (1000, 3001), (33, 70000), (70000, 33),
        (2, 65536), (65536, 2), (1, 70000), (70000, 1), (255, 255), (17, 19),
    )
    for shape in shapes_2d:
        if quick and shape == (4096, 4096):
            continue
        s, big = "x".join(map(str, shape)), shape[0] * shape[1] >= 1_000_000
        x16 = make_tensor(shape, torch.float16)
        r.run(f"shape/{s}/f16_t_contiguous", x16, lambda t: t.t().contiguous(), cleanup=big)
        r.run(f"shape/{s}/f16_to_f32_copy", x16, lambda t: copy_t(t, torch.float32), cleanup=big)
        r.run(f"shape/{s}/f16_to_f32_t_to", x16, lambda t: t.t().to(torch.float32), cleanup=big)
        del x16
        x32 = make_tensor(shape, torch.float32)
        r.run(f"shape/{s}/f32_empty_copy_t", x32, lambda t: copy_t(t), cleanup=big)
        del x32

    for shape in ((16, 512, 128), (3, 257, 129), (1, 1, 65536), (1, 65536, 1), (2, 17, 19)):
        s, big = "x".join(map(str, shape)), shape[0] * shape[1] * shape[2] >= 1_000_000
        x16 = make_tensor(shape, torch.float16)
        r.run(f"shape/{s}/f16_mT_contiguous", x16, lambda t: t.mT.contiguous(), cleanup=big)
        r.run(f"shape/{s}/f16_to_f32_transpose_to", x16, lambda t: t.transpose(-2, -1).to(torch.float32), cleanup=big)
        r.run(f"shape/{s}/f16_to_f32_copy_mT", x16, lambda t: copy_t(t, torch.float32), cleanup=big)
        del x16


def run_offsets_alias_scatter_views(r: Runner) -> None:
    # Non-dense source view with storage offset (fallback) & dense slice with offset (fast path)
    for tag, shape, sl in (
        ("src_nondense", (262, 266), lambda b: b[5:, 7:]),
        ("src_dense", (5, 257, 259), lambda b: b[3]),
    ):
        b32 = make_tensor(shape, torch.float32)
        r.run(f"offset/{tag}/f32_t_contiguous", b32, lambda b, f=sl: f(b).t().contiguous())
        r.run(f"offset/{tag}/f32_copy_t", b32, lambda b, f=sl: copy_t(f(b)))
        b16 = make_tensor(shape, torch.float16)
        r.run(f"offset/{tag}/f16_to_f32_t_to", b16, lambda b, f=sl: f(b).t().to(torch.float32))
        r.run(f"offset/{tag}/f16_to_f32_copy_t", b16, lambda b, f=sl: copy_t(f(b), torch.float32))
        del b32, b16

    # Destination with storage offset
    for src_dt, dst_dt in (
        (torch.float32, torch.float32), (torch.float16, torch.float16),
        (torch.float16, torch.float32), (torch.bfloat16, torch.float32),
    ):
        x = make_tensor((259, 257), src_dt)
        r.run(f"offset/dst/{dname(src_dt)}_to_{dname(dst_dt)}", x, lambda t, d=dst_dt: copy_offset_dst(t, 137, d))
        del x

    # Aliasing in-place transpose copy
    for dt in (torch.float32, torch.float16):
        name, ref = f"alias/{dname(dt)}_self_copy_t", make_tensor((512, 512), dt)
        x_mps, cpu_raised = ref.to("mps"), False
        try:
            ref.copy_(ref.t())
        except Exception:
            cpu_raised = True
        try:
            x_mps.copy_(x_mps.t())
            if cpu_raised:
                r.record("FAIL", name, "CPU raised on overlapping copy_ but MPS succeeded")
            else:
                r.check(name, x_mps, ref)
        except Exception as exc:
            r.record("SKIP" if cpu_raised else "FAIL", name, f"{type(exc).__name__}: {exc}")
        del ref, x_mps

    # Non-contiguous destination (scatter direction)
    for src_dt, dst_dt in ((torch.float32, torch.float32), (torch.float16, torch.float16), (torch.float16, torch.float32)):
        src = make_tensor((257, 259), src_dt)
        r.run(
            f"scatter/{dname(src_dt)}_to_{dname(dst_dt)}", src,
            lambda s, d=dst_dt: torch.empty((s.shape[1], s.shape[0]), dtype=d, device=s.device).t().copy_(s),
        )
        del src

    # Conj and neg views
    xc = make_tensor((300, 300), torch.complex64)
    r.run("view/c64_conj_t_contiguous", xc, lambda t: t.conj().t().contiguous())
    r.run("view/c64_t_conj_resolve", xc, lambda t: t.t().conj().resolve_conj())
    r.run("view/c64_copy_conj_t", xc, lambda t: torch.empty(t.t().shape, dtype=t.dtype, device=t.device).copy_(t.conj().t()))
    del xc
    xf = make_tensor((300, 300), torch.float32)
    if hasattr(xf, "_neg_view"):
        r.run("view/f32_neg_t_contiguous", xf, lambda t: t._neg_view().t().contiguous())
        r.run("view/f32_copy_neg_t", xf, lambda t: torch.empty(t.t().shape, dtype=t.dtype, device=t.device).copy_(t._neg_view().t()))
    del xf
    torch.mps.empty_cache()


def run_timings() -> None:
    x = make_tensor((4096, 4096), torch.float16).to("mps")

    def bench(name: str, fn: Callable[[], torch.Tensor]) -> None:
        for _ in range(2):
            fn()
        torch.mps.synchronize()
        times = []
        for _ in range(5):
            torch.mps.synchronize()
            t0 = time.perf_counter()
            res = fn()
            torch.mps.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
            del res
        print(f"TIMING {name} {statistics.median(times):.3f}", flush=True)

    bench("t_contiguous", lambda: x.t().contiguous())
    bench("t_to_float32", lambda: x.t().to(torch.float32))
    bench("empty_f32_copy_t", lambda: torch.empty(4096, 4096, dtype=torch.float32, device="mps").copy_(x.t()))
    bench("contiguous_baseline", lambda: x.contiguous())
    bench("clone_baseline", lambda: x.clone())
    del x
    torch.mps.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Test PyTorch MPS tiled transpose(+cast) copy.")
    ap.add_argument("--quick", action="store_true", help="Skip 4096x4096 tests and timing section.")
    args = ap.parse_args()
    if not torch.backends.mps.is_available():
        print("MPS device is not available.", file=sys.stderr)
        sys.exit(1)
    torch.manual_seed(0)
    r = Runner()
    run_dtypes_and_casts(r)
    run_shapes(r, quick=args.quick)
    run_offsets_alias_scatter_views(r)
    if not args.quick:
        run_timings()
    print(f"SUMMARY: {r.passed} passed, {r.failed} failed, {r.skipped} skipped", flush=True)
    sys.exit(1 if r.failed else 0)


if __name__ == "__main__":
    main()
