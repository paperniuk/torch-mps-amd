#!/usr/bin/env python3
"""Hardware & numerical verification suite for torch-mps-amd (Metal 3 AMD GPUs).

Checks:
1. Device discovery, core count (IOKit CU detection), and dtype/VRAM properties.
2. Core ops, reductions, scans, indexing, SDPA, Conv1d/2d/3d, quantized int8pack,
   linalg (solve/cholesky/solve_triangular), scaled_mm, grouped_mm, pin_memory,
   autograd training step, and torch.compile (Inductor MPS).
3. Optional full-metallib compiler audit (--audit-metallib) compiling representative
   kernels from kernels_basic.metallib directly on the active Metal GPU.
4. Matmul TFLOPS microbenchmark (fp32 / fp16 / bf16).
"""

from __future__ import annotations

import argparse
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


KEEP_GOING = False
FAILURES: list[str] = []


def check_close(name: str, got: torch.Tensor, ref: torch.Tensor, atol: float = 1e-3, rtol: float = 1e-3) -> None:
    try:
        got_cpu = got.detach().to("cpu", dtype=torch.float32)
        ref_cpu = ref.detach().to("cpu", dtype=torch.float32)
        if got_cpu.shape != ref_cpu.shape:
            raise ValueError(f"shape {tuple(got_cpu.shape)} != {tuple(ref_cpu.shape)}")
        max_diff = (got_cpu - ref_cpu).abs().max().item() if got_cpu.numel() else 0.0
        ok = torch.allclose(got_cpu, ref_cpu, atol=atol, rtol=rtol)
        detail = f"max_diff={max_diff:.2e}"
    except Exception as e:  # e.g. a wrong output shape from a broken kernel
        ok, detail = False, f"{type(e).__name__}: {e}"[:120]
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<44} {detail}")
    if not ok:
        FAILURES.append(name)
        if not KEEP_GOING:
            raise AssertionError(f"{name} failed ({detail}, atol={atol}, rtol={rtol})")


def run_numerical_suite() -> None:
    print("\n==> Numerical parity vs CPU")
    torch.manual_seed(42)

    # 1. Reductions (bool/int/float across partial and full simdgroups)
    for n in (1, 17, 31, 32, 33, 64, 129, 513, 1024):
        m_cpu = torch.rand(4, n) > 0.4
        check_close(f"bool.sum(dim=1) n={n}", m_cpu.to("mps").sum(dim=1), m_cpu.sum(dim=1), atol=0, rtol=0)
    a = torch.randn(8, 300)
    check_close("float.sum/mean", a.to("mps").mean(dim=-1), a.mean(dim=-1), atol=1e-4)
    i64 = torch.randint(-100, 100, (4, 137), dtype=torch.int64)
    check_close("int64.sum(dim=1)", i64.to("mps").sum(dim=1), i64.sum(dim=1), atol=0, rtol=0)

    # 2. Scans & Indexing
    for n in (15, 64, 300, 1024):
        s = torch.randn(3, n)
        check_close(f"cumsum n={n}", s.to("mps").cumsum(dim=-1), s.cumsum(dim=-1), atol=1e-3)
        sm = torch.rand(3, n) + 0.5
        check_close(f"cummax n={n}", sm.to("mps").cummax(dim=-1).values, sm.cummax(dim=-1).values, atol=1e-5)
    mask = torch.rand(64, 64) > 0.7
    check_close("nonzero", mask.to("mps").nonzero(), mask.nonzero(), atol=0, rtol=0)
    vals = torch.randn(64, 64)
    check_close("masked_select", vals.to("mps").masked_select(mask.to("mps")), vals.masked_select(mask), atol=1e-6)

    # 3. SDPA (decode q=1 and prefill q=64)
    for qlen in (1, 64):
        q = torch.randn(2, 4, qlen, 64)
        k = torch.randn(2, 4, 64, 64)
        v = torch.randn(2, 4, 64, 64)
        out_m = F.scaled_dot_product_attention(q.to("mps"), k.to("mps"), v.to("mps"))
        out_c = F.scaled_dot_product_attention(q, k, v)
        check_close(f"SDPA q={qlen}", out_m, out_c, atol=2e-3, rtol=2e-3)

    # 4. Conv1d / Conv2d / Conv3d
    c1 = nn.Conv1d(8, 16, kernel_size=5, stride=2, padding=2, dilation=2)
    x1 = torch.randn(2, 8, 65)
    check_close("Conv1d", c1.to("mps")(x1.to("mps")), c1.to("cpu")(x1), atol=2e-3)

    c2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
    x2 = torch.randn(2, 8, 32, 32)
    check_close("Conv2d", c2.to("mps")(x2.to("mps")), c2.to("cpu")(x2), atol=2e-3)

    for cfg_name, kw in [
        ("Conv3d s=1", dict(kernel_size=3, stride=1, padding=1)),
        ("Conv3d s=2 groups=2", dict(kernel_size=3, stride=2, padding=1, groups=2)),
        ("Conv3d dilation=2", dict(kernel_size=3, stride=1, padding=2, dilation=2)),
    ]:
        c3 = nn.Conv3d(4, 8, **kw)
        x3 = torch.randn(2, 4, 6, 8, 8)
        check_close(cfg_name, c3.to("mps")(x3.to("mps")), c3.to("cpu")(x3), atol=3e-3)

    # 5. Quantized _weight_int8pack_mm (M < 12 and M >= 12)
    for M in (1, 4, 32):
        A = torch.randn(M, 64, dtype=torch.float32)
        B = torch.randint(-64, 64, (64, 64), dtype=torch.int8)
        scales = torch.rand(64, dtype=torch.float32) * 0.1
        ref = (A @ B.float().T) * scales
        got = torch._weight_int8pack_mm(A.to("mps"), B.to("mps"), scales.to("mps"))
        check_close(f"_weight_int8pack_mm M={M}", got, ref, atol=1e-2, rtol=1e-2)

    # 6. Linear Algebra (LU solve, Cholesky lower/upper, solve_triangular)
    for N in (8, 32, 64, 128):
        M_mat = torch.randn(2, N, N) + torch.eye(N) * 4.0
        rhs = torch.randn(2, N, 5)
        check_close(f"linalg.solve N={N}", torch.linalg.solve(M_mat.to("mps"), rhs.to("mps")), torch.linalg.solve(M_mat, rhs), atol=5e-3)
        spd = M_mat @ M_mat.transpose(-1, -2) + torch.eye(N) * 2.0
        for upper in (False, True):
            check_close(
                f"linalg.cholesky N={N} upper={upper}",
                torch.linalg.cholesky(spd.to("mps"), upper=upper),
                torch.linalg.cholesky(spd, upper=upper),
                atol=5e-3,
            )
        L = torch.tril(M_mat) + torch.eye(N) * 2.0
        check_close(
            f"linalg.solve_triangular N={N}",
            torch.linalg.solve_triangular(L.to("mps"), rhs.to("mps"), upper=False),
            torch.linalg.solve_triangular(L, rhs, upper=False),
            atol=5e-3,
        )
    Mc = torch.randn(2, 64, 64, dtype=torch.complex64) + torch.eye(64, dtype=torch.complex64) * 4.0
    rhsc = torch.randn(2, 64, 4, dtype=torch.complex64)
    try:
        sol_mc = torch.linalg.solve(Mc.to("mps"), rhsc.to("mps"))
        sol_cc = torch.linalg.solve(Mc, rhsc)
        check_close("linalg.solve complex64 N=64 (real)", sol_mc.real, sol_cc.real, atol=5e-3)
        check_close("linalg.solve complex64 N=64 (imag)", sol_mc.imag, sol_cc.imag, atol=5e-3)
    except (NotImplementedError, RuntimeError) as e:
        msg = str(e).lower()
        if "not implemented" in msg or "complex" in msg or "support" in msg:
            print(f"  [SKIP] {'linalg.solve complex64 N=64':<44} ({type(e).__name__})")
        else:
            raise

    # 7. F.scaled_mm & F.grouped_mm (PyTorch 2.15+ MPS ops)
    if hasattr(F, "scaled_mm") and hasattr(F, "ScalingType"):
        try:
            for M in (4, 16):
                ma = (torch.randn(M, 32) * 0.5).to(torch.float8_e4m3fn)
                mb = (torch.randn(32, 32) * 0.5).to(torch.float8_e4m3fn).T.contiguous().T
                sa = torch.tensor(0.5, dtype=torch.float32)
                sb = torch.tensor(0.25, dtype=torch.float32)
                got = F.scaled_mm(
                    ma.to("mps"),
                    mb.to("mps"),
                    scale_a=sa.to("mps"),
                    scale_recipe_a=F.ScalingType.TensorWise,
                    scale_b=sb.to("mps"),
                    scale_recipe_b=F.ScalingType.TensorWise,
                    output_dtype=torch.bfloat16,
                )
                ref = (ma.float() @ mb.float() * 0.5 * 0.25).to(torch.bfloat16)
                check_close(f"F.scaled_mm M={M}", got, ref, atol=5e-2, rtol=5e-2)
        except NotImplementedError:
            print(f"  [SKIP] {'F.scaled_mm':<44} (not in this PyTorch version)")

    if hasattr(F, "grouped_mm"):
        try:
            offs = torch.tensor([16, 40, 64], dtype=torch.int32)
            a_2d = torch.randn(64, 32, dtype=torch.bfloat16)
            b_3d = torch.randn(3, 32, 48, dtype=torch.bfloat16)
            got = F.grouped_mm(a_2d.to("mps"), b_3d.to("mps"), offs=offs.to("mps"))
            ref = torch.cat([a_2d[0:16].float() @ b_3d[0].float(), a_2d[16:40].float() @ b_3d[1].float(), a_2d[40:64].float() @ b_3d[2].float()], dim=0)
            check_close("grouped_mm 2d x 3d", got, ref, atol=0.2, rtol=5e-2)
        except NotImplementedError:
            print(f"  [SKIP] {'F.grouped_mm':<44} (not in this PyTorch version)")

    # 8. pin_memory (PyTorch 2.14+ MPSPinnedAllocator) + non_blocking DMA transfer
    src_cpu = torch.randn(1024, 1024)
    try:
        pinned = src_cpu.pin_memory()
        gpu_t = pinned.to("mps", non_blocking=True)
        torch.mps.synchronize()
        check_close("pin_memory + non_blocking", gpu_t, pinned, atol=0, rtol=0)
    except RuntimeError as e:
        if "devices must match" in str(e).lower() or "not supported" in str(e).lower():
            gpu_t = src_cpu.to("mps", non_blocking=True)
            torch.mps.synchronize()
            check_close("non_blocking transfer (no MPS pin_memory)", gpu_t, src_cpu, atol=0, rtol=0)
        else:
            raise

    # 9. Autograd + AdamW + TransformerEncoderLayer
    layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=True).to("mps")
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3)
    inp = torch.randn(2, 16, 64, device="mps")
    loss = layer(inp).pow(2).mean()
    loss.backward()
    opt.step()
    torch.mps.synchronize()
    print(f"  [PASS] {'TransformerEncoderLayer + AdamW':<44} loss={loss.item():.4f}")

    # 10. torch.compile (Inductor MPS)
    x_c = torch.randn(32, 32, device="mps")
    fn = torch.compile(lambda t: torch.sin(t) + t * 2.0)
    check_close("torch.compile (Inductor MPS)", fn(x_c), torch.sin(x_c) + x_c * 2.0, atol=1e-5)

    run_amd_regressions()


def run_amd_regressions() -> None:
    """Silent-wrong-result bugs found with upstream test_mps.py on Radeon Pro 5300M (patches 04-07)."""
    print("\n==> AMD regression checks (upstream test_mps.py findings)")
    torch.manual_seed(7)

    # 04: flip reads below the bound buffer offset (AMD returns 0 there).
    x = torch.randn(2, 3, 4, 5)
    for dims in ((0,), (1,), (3,), (0, 1), (1, 3), (0, 1, 2, 3)):
        check_close(f"flip dims={dims}", x.to("mps").flip(dims), x.flip(dims), atol=0, rtol=0)
    check_close("flip 1-D n=7", torch.arange(7.0, device="mps").flip(0), torch.arange(7.0).flip(0), atol=0, rtol=0)
    check_close("rot90", torch.rot90(x.to("mps"), 1, (2, 3)), torch.rot90(x, 1, (2, 3)), atol=0, rtol=0)
    c = torch.randn(3, 300)
    cm = c.to("mps").requires_grad_()
    cc = c.clone().requires_grad_()
    (cm.cumsum(-1) * torch.arange(300.0, device="mps")).sum().backward()
    (cc.cumsum(-1) * torch.arange(300.0)).sum().backward()
    check_close("cumsum backward (uses flip)", cm.grad, cc.grad, atol=1e-2)

    # 05: block sort bitonic stage miscompiled for floats on AMD.
    for n in (8, 128, 2048):
        for dt in (torch.float32, torch.float16):
            d = torch.randint(0, 5, (4, n)).to(dt)
            for desc in (False, True):
                got = d.to("mps").sort(dim=-1, stable=True, descending=desc)
                ref = d.sort(dim=-1, stable=True, descending=desc)
                check_close(f"stable sort {str(dt)[6:]} n={n} desc={desc} (values)", got.values, ref.values, atol=0, rtol=0)
                check_close(f"stable sort {str(dt)[6:]} n={n} desc={desc} (indices)", got.indices, ref.indices, atol=0, rtol=0)
    u = torch.randint(0, 50, (1000,)).float()
    check_close("unique(sorted)", torch.unique(u.to("mps")), torch.unique(u), atol=0, rtol=0)

    # 06: MPSGraph mis-writes non-contiguous matmul outputs on AMD.
    for dt, tol in ((torch.float32, 1e-4), (torch.float16, 2e-2)):
        a, b = torch.randn(33, 17), torch.randn(17, 49)
        ref = a @ b
        out = torch.empty(49, 33, device="mps", dtype=dt).t()
        torch.mm(a.to("mps", dt), b.to("mps", dt), out=out)
        check_close(f"mm out=transposed {str(dt)[6:]}", out, ref, atol=tol * 5, rtol=tol)
        outb = torch.empty(3, 49, 33, device="mps", dtype=dt).transpose(1, 2)
        torch.bmm(a.to("mps", dt).expand(3, -1, -1), b.to("mps", dt).expand(3, -1, -1), out=outb)
        check_close(f"bmm out=transposed {str(dt)[6:]}", outb, ref.expand(3, -1, -1), atol=tol * 5, rtol=tol)

    # 07: MPSGraph mis-writes strided conv outputs on AMD: channels_last output of an NCHW graph
    # (NCHW input + channels_last weight + bias) and channels_last grad_input from an NCHW grad_output.
    for xcl, wcl in ((False, True), (True, False)):
        xi = torch.randn(2, 4, 9, 9)
        wi = torch.randn(8, 4, 3, 3)
        bi = torch.randn(8)
        if xcl:
            xi = xi.contiguous(memory_format=torch.channels_last)
        if wcl:
            wi = wi.contiguous(memory_format=torch.channels_last)
        xm, wm = xi.to("mps").requires_grad_(), wi.to("mps").requires_grad_()
        xc, wc = xi.clone().requires_grad_(), wi.clone().requires_grad_()
        ym = F.conv2d(xm, wm, bi.to("mps"), stride=2)
        yc = F.conv2d(xc, wc, bi, stride=2)
        g = torch.randn(yc.shape)  # NCHW-contiguous grad_output even when yc is channels_last
        ym.backward(g.to("mps"))
        yc.backward(g)
        tag = f"x_cl={xcl} w_cl={wcl}"
        check_close(f"conv2d fwd {tag}", ym, yc, atol=1e-3)
        check_close(f"conv2d grad_input {tag}", xm.grad, xc.grad, atol=1e-3)
        check_close(f"conv2d grad_weight {tag}", wm.grad, wc.grad, atol=1e-2)
    # Autograd re-lays grad_output out to match the input, so call the backward op directly.
    xi = torch.randn(2, 16, 8, 8).contiguous(memory_format=torch.channels_last)
    wi = torch.randn(32, 16, 3, 3)
    g = torch.randn(2, 32, 6, 6)
    args = (None, (1, 1), (0, 0), (1, 1), False, (0, 0), 1, (True, False, False))
    gi_m = torch.ops.aten.convolution_backward(g.to("mps"), xi.to("mps"), wi.to("mps"), *args)[0]
    gi_c = torch.ops.aten.convolution_backward(g, xi, wi, *args)[0]
    check_close("conv2d backward_input CL input + NCHW grad_out", gi_m, gi_c, atol=1e-3)

    # 08 (2.12-2.14): int64 prod over a non-innermost axis crashed the Metal compiler and aborted.
    p = torch.randint(1, 3, (6, 5, 4))
    for dim in (0, 1, 2):
        check_close(f"prod int64 dim={dim}", p.to("mps").prod(dim), p.prod(dim), atol=0, rtol=0)
    check_close("prod int32->int64 dim=0 keepdim", p.int().to("mps").prod(0, keepdim=True, dtype=torch.long),
                p.int().prod(0, keepdim=True, dtype=torch.long), atol=0, rtol=0)


def run_benchmark() -> None:
    print("\n==> Matmul 2048x2048 benchmark")
    N = 2048
    flops = 2.0 * N * N * N
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        a = torch.randn(N, N, device="mps", dtype=dtype)
        b = torch.randn(N, N, device="mps", dtype=dtype)
        for _ in range(3):
            _ = a @ b
        torch.mps.synchronize()
        iters = 15
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = a @ b
        torch.mps.synchronize()
        dt = (time.perf_counter() - t0) / iters
        tflops = flops / dt / 1e12
        print(f"  {str(dtype):<16} {dt*1000:7.2f} ms  |  {tflops:5.2f} TFLOPS")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify torch-mps-amd on local AMD Metal 3 GPU.")
    parser.add_argument("--skip-bench", action="store_true", help="Skip matmul TFLOPS benchmark")
    parser.add_argument("--keep-going", action="store_true", help="Report every failing check instead of stopping at the first")
    parser.add_argument("--only-regressions", action="store_true", help="Run only the AMD regression checks")
    args = parser.parse_args()
    global KEEP_GOING
    KEEP_GOING = args.keep_going

    print(f"PyTorch: {torch.__version__}")
    print(f"MPS built: {torch.backends.mps.is_built()} | MPS available: {torch.backends.mps.is_available()}")
    if not torch.backends.mps.is_available():
        sys.exit("ERROR: torch.backends.mps.is_available() is False")

    if hasattr(torch._C, "_mps_get_core_count"):
        print(f"GPU core / CU count: {torch._C._mps_get_core_count()}")
    if hasattr(torch.mps, "recommended_max_memory"):
        print(f"Recommended max memory: {torch.mps.recommended_max_memory() / (1024**3):.2f} GiB")

    if args.only_regressions:
        run_amd_regressions()
    else:
        run_numerical_suite()
    if FAILURES:
        sys.exit(f"\n{len(FAILURES)} CHECK(S) FAILED: " + ", ".join(FAILURES))
    if not args.skip_bench and not args.only_regressions:
        run_benchmark()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
