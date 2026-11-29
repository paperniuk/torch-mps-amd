"""Integrated correctness tests for patch 13 (AMD Metal fp16/bf16 GEMM/GEMV in PyTorch MPS).

Runs the full test_proto.py shape matrix through torch.nn.functional.linear, torch.mm,
torch.addmm, out= (contig/offset/trans/colslice/alias), sliced inputs, and autograd
backward (F.linear in fp16/bf16) under the SPEC.md accuracy gate, plus a sequential
subprocess check with PYTORCH_MPS_AMD_GEMM=0 to verify the untouched patch-09 fallback.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import test_proto  # noqa: E402


def _patch09_handles(M: int, N: int, dtype: torch.dtype) -> bool:
    """Mirror amd_half_gemm_via_fp32() in LinearAlgebra.mm."""
    if M == 1 or N == 1:
        return False
    if dtype == torch.bfloat16:
        return M >= 5 and N >= 4
    return min(M, N) >= 16 or (M <= 4 and N <= 4)


def _check_tensors(
    out: torch.Tensor,
    ref_cpu: torch.Tensor,
    ref64: torch.Tensor,
    overflow_mode: bool = False,
    fast_gate: bool = False,
):
    rel_lim_mult = 3.0 if fast_gate else 1.15
    max_lim_mult = 4.0 if fast_gate else 2.0
    if overflow_mode:
        out_inf = torch.isinf(out)
        cpu_inf = torch.isinf(ref_cpu)
        out_nan = torch.isnan(out)
        cpu_nan = torch.isnan(ref_cpu)
        inf_match = bool(torch.equal(out_inf, cpu_inf))
        sign_match = (
            bool(torch.equal(torch.sign(out[out_inf]), torch.sign(ref_cpu[cpu_inf])))
            if inf_match and out_inf.any()
            else inf_match
        )
        nan_ok = bool(torch.equal(out_nan, cpu_nan))
        fin_mask = torch.isfinite(ref_cpu) & torch.isfinite(out)
        if fin_mask.any():
            diff_out = out[fin_mask].double() - ref64[fin_mask]
            diff_cpu = ref_cpu[fin_mask].double() - ref64[fin_mask]
            denom = float(ref64[fin_mask].norm().item())
            rel = float(diff_out.norm().item()) / denom if denom > 0 else float(diff_out.norm().item())
            rel_cpu = float(diff_cpu.norm().item()) / denom if denom > 0 else float(diff_cpu.norm().item())
            abs_out = diff_out.abs()
            max_idx = int(abs_out.argmax().item())
            max_err = float(abs_out[max_idx].item())
            max_err_cpu = float(diff_cpu.abs().max().item())
            slack = test_proto._ulp_slack(ref_cpu[fin_mask], max_idx)
            acc_ok = (rel <= rel_lim_mult * rel_cpu + 1e-6) and (max_err <= max_lim_mult * max_err_cpu + slack)
        else:
            rel = rel_cpu = max_err = max_err_cpu = slack = 0.0
            acc_ok = True
        passed = inf_match and sign_match and nan_ok and acc_ok
        info = f"inf={int(out_inf.sum())}/{int(cpu_inf.sum())} sign={sign_match} nan={int(out_nan.sum())}"
        return passed, rel, rel_cpu, max_err, max_err_cpu, slack, info

    if not bool(torch.isfinite(out).all()):
        return False, float("inf"), 0.0, float("inf"), 0.0, 0.0, "NON-FINITE"

    diff_out = out.double() - ref64
    diff_cpu = ref_cpu.double() - ref64
    denom = float(ref64.norm().item())
    if denom > 0.0:
        rel = float(diff_out.norm().item()) / denom
        rel_cpu = float(diff_cpu.norm().item()) / denom
    else:
        rel = float(diff_out.norm().item())
        rel_cpu = float(diff_cpu.norm().item())

    abs_out = diff_out.abs().reshape(-1)
    max_idx = int(abs_out.argmax().item())
    max_err = float(abs_out[max_idx].item())
    max_err_cpu = float(diff_cpu.abs().max().item())
    slack = test_proto._ulp_slack(ref_cpu, max_idx)

    rel_ok = rel <= rel_lim_mult * rel_cpu + 1e-6
    max_ok = max_err <= max_lim_mult * max_err_cpu + slack
    passed = rel_ok and max_ok
    info = ""
    if not rel_ok:
        info += f"REL_FAIL({rel / max(rel_cpu, 1e-12):.2f}x) "
    if not max_ok:
        info += f"MAX_FAIL(lim={max_lim_mult * max_err_cpu + slack:.2e})"
    return passed, rel, rel_cpu, max_err, max_err_cpu, slack, info.strip()


def _record_fast_stat(stats: list, name: str, rel: float, rel_cpu: float, max_err: float, max_err_cpu: float, ovf: bool, info: str):
    if stats is None:
        return
    r_ratio = rel / rel_cpu if rel_cpu > 0.0 else 0.0
    m_ratio = max_err / max_err_cpu if max_err_cpu > 0.0 else 0.0
    stats.append((name, r_ratio, m_ratio, ovf, info))


def run_shape_matrix(fast_mode: bool = False, fast_stats: list = None):
    cases = test_proto.build_test_cases()
    if fast_mode:
        cases = cases + test_proto.build_fast_extra_cases()
    n_pass = n_fail = 0
    n_fail_p09 = 0
    failures = []

    for idx, (name, M, N, K, dtype, ta, tb, use_bias, alpha, beta, smult, ovf) in enumerate(cases):
        g = torch.Generator(device="cpu").manual_seed(100 + idx)
        scale = 30.0 if ovf else (1.0 / (max(K, 1) ** 0.5)) * smult

        if ta:
            a_base = (torch.randn(K, M, generator=g) * scale).to(dtype)
            a_cpu = a_base.t()
            a_mps = a_base.to("mps").t()
        else:
            a_cpu = (torch.randn(M, K, generator=g) * scale).to(dtype)
            a_mps = a_cpu.to("mps")

        if tb:
            b_base = (torch.randn(N, K, generator=g) * scale).to(dtype)
            b_cpu = b_base.t()
            b_mps = b_base.to("mps").t()
        else:
            b_cpu = (torch.randn(K, N, generator=g) * scale).to(dtype)
            b_mps = b_cpu.to("mps")

        bias_cpu = (torch.randn(N, generator=g) * 0.25).to(dtype) if use_bias else None
        c_cpu = (torch.randn(M, N, generator=g) * 0.5).to(dtype) if beta != 0.0 else None
        bias_mps = bias_cpu.to("mps") if use_bias else None
        c_mps = c_cpu.to("mps") if beta != 0.0 else None

        with torch.no_grad():
            if beta != 0.0:
                if use_bias:
                    # torch.addmm accepts one additive tensor; fold beta*c + bias into Cin for 2D addmm.
                    c_comb_cpu = (beta * c_cpu.float() + bias_cpu.float()).to(dtype)
                    c_comb_mps = c_comb_cpu.to("mps")
                    out_mps = torch.addmm(c_comb_mps, a_mps, b_mps, beta=1.0, alpha=alpha)
                    ref_cpu = torch.addmm(c_comb_cpu, a_cpu, b_cpu, beta=1.0, alpha=alpha)
                    ref64 = alpha * (a_cpu.double() @ b_cpu.double()) + c_comb_cpu.double()
                else:
                    out_mps = torch.addmm(c_mps, a_mps, b_mps, beta=beta, alpha=alpha)
                    ref_cpu = torch.addmm(c_cpu, a_cpu, b_cpu, beta=beta, alpha=alpha)
                    ref64 = alpha * (a_cpu.double() @ b_cpu.double()) + beta * c_cpu.double()
            elif (not ta) and tb and alpha == 1.0:
                out_mps = F.linear(a_mps, b_mps.t(), bias_mps)
                ref_cpu = F.linear(a_cpu, b_cpu.t(), bias_cpu)
                ref64 = a_cpu.double() @ b_cpu.double() + (bias_cpu.double() if use_bias else 0.0)
            elif use_bias:
                out_mps = torch.addmm(bias_mps, a_mps, b_mps, beta=1.0, alpha=alpha)
                ref_cpu = torch.addmm(bias_cpu, a_cpu, b_cpu, beta=1.0, alpha=alpha)
                ref64 = alpha * (a_cpu.double() @ b_cpu.double()) + bias_cpu.double()
            elif alpha == 1.0:
                out_mps = torch.mm(a_mps, b_mps)
                ref_cpu = torch.mm(a_cpu, b_cpu)
                ref64 = a_cpu.double() @ b_cpu.double()
            else:
                z_mps = torch.zeros((M, N), dtype=dtype, device="mps")
                z_cpu = torch.zeros((M, N), dtype=dtype)
                out_mps = torch.addmm(z_mps, a_mps, b_mps, beta=0.0, alpha=alpha)
                ref_cpu = torch.addmm(z_cpu, a_cpu, b_cpu, beta=0.0, alpha=alpha)
                ref64 = alpha * (a_cpu.double() @ b_cpu.double())

        torch.mps.synchronize()
        out = out_mps.cpu()
        a_al = (not ta) and (M <= 1 or (K & 7) == 0)
        b_al = (N <= 1 or (K & 7) == 0) if tb else (K <= 1 or (N & 7) == 0)
        use_fast = fast_mode and test_proto.is_fast_shape(M, N, K, dtype, ta, tb, a_aligned=a_al, b_aligned=b_al)
        passed, rel, rel_cpu, max_err, max_err_cpu, slack, info = _check_tensors(
            out, ref_cpu, ref64, ovf, fast_gate=use_fast
        )
        if use_fast:
            _record_fast_stat(fast_stats, name, rel, rel_cpu, max_err, max_err_cpu, ovf, info)
        if passed:
            n_pass += 1
        else:
            n_fail += 1
            p09 = _patch09_handles(M, N, dtype)
            if p09:
                n_fail_p09 += 1
            failures.append((name, f"{M}x{N}x{K}", f"p09={p09}", f"fast={use_fast}", rel, rel_cpu, max_err, max_err_cpu, info))

        if M * N + M * K + K * N >= 4_000_000:
            del a_mps, b_mps, bias_mps, c_mps, out_mps
            torch.mps.empty_cache()

    return n_pass, n_fail, n_fail_p09, failures


def run_slice_and_out_tests(fast_mode: bool = False, fast_stats: list = None):
    n_pass = n_fail = n_fail_p09 = 0
    failures = []
    g = torch.Generator(device="cpu").manual_seed(999)

    with torch.no_grad():
        # 1. Sliced input storage_offset tests (aligned and unaligned)
        for dt in (torch.float16, torch.bfloat16):
            dts = "f16" if dt == torch.float16 else "bf16"
            big_a = (torch.randn(144 if fast_mode else 80, 560, generator=g) / 20.0).to(dt)
            big_w = (torch.randn(144, 560, generator=g) / 20.0).to(dt)
            big_a_m = big_a.to("mps")
            big_w_m = big_w.to("mps")
            slice_specs = [
                (0, 8, 8, 1, 64, 128),
                (1, 3, 5, 4, 64, 128),
                (2, 8, 8, 8, 64, 512),
                (1, 8, 8, 16, 65, 512),
                (2, 8, 8, 31, 128, 512),
                (2, 8, 8, 48, 128, 512),
                (2, 8, 8, 64, 64, 128),
                (3, 5, 7, 17, 65, 130),
            ]
            if fast_mode:
                slice_specs += [
                    (0, 8, 8, 128, 128, 128),
                    (2, 8, 8, 130, 64, 128),
                    (1, 3, 5, 128, 128, 128),
                ]
            for off_m, off_k, off_n, m, n, k in slice_specs:
                a_c = big_a[off_m : off_m + m, off_k : off_k + k]
                w_c = big_w[off_n : off_n + n, off_k : off_k + k]
                a_s = big_a_m[off_m : off_m + m, off_k : off_k + k]
                w_s = big_w_m[off_n : off_n + n, off_k : off_k + k]
                out = F.linear(a_s, w_s).cpu()
                ref_cpu = F.linear(a_c, w_c)
                ref64 = a_c.double() @ w_c.t().double()
                a_al = (a_s.storage_offset() & 7) == 0 and (a_s.stride(0) & 7) == 0
                b_al = (w_s.storage_offset() & 7) == 0 and (w_s.stride(0) & 7) == 0
                use_fast = fast_mode and test_proto.is_fast_shape(
                    m, n, k, dt, False, True, a_aligned=a_al, b_aligned=b_al
                )
                ok, rel, rc, me, mc, _, info = _check_tensors(out, ref_cpu, ref64, fast_gate=use_fast)
                if use_fast:
                    _record_fast_stat(fast_stats, f"slice_{dts}_{m}x{n}x{k}", rel, rc, me, mc, False, info)
                if ok:
                    n_pass += 1
                else:
                    n_fail += 1
                    p09 = _patch09_handles(m, n, dt)
                    if p09:
                        n_fail_p09 += 1
                    failures.append((f"slice_{dts}_{m}x{n}x{k}_off{off_m}_{off_k}_{off_n}", f"p09={p09}", rel, rc, me, mc, info))

        # 2. out= variants (contiguous, aligned offset, unaligned offset, transposed, colslice) + aliasing
        for dt in (torch.float16, torch.bfloat16):
            dts = "f16" if dt == torch.float16 else "bf16"
            for m, n, k in [(1, 128, 256), (8, 128, 256), (32, 128, 512), (64, 128, 512), (128, 128, 128)]:
                scale = 1.0 / (k ** 0.5)
                a_c = (torch.randn(m, k, generator=g) * scale).to(dt)
                b_c = (torch.randn(n, k, generator=g) * scale).to(dt).t()
                c_c = (torch.randn(m, n, generator=g) * 0.5).to(dt)
                a_m = a_c.to("mps")
                b_m = b_c.t().contiguous().to("mps").t()
                ref_mm_cpu = torch.mm(a_c, b_c)
                ref_mm64 = a_c.double() @ b_c.double()
                p09 = _patch09_handles(m, n, dt)
                base_fast = fast_mode and test_proto.is_fast_shape(m, n, k, dt, False, True)

                for kind in ("contig", "off_align4", "off_unalign3", "trans", "colslice"):
                    buf = None
                    if kind == "contig":
                        out = torch.empty((m, n), dtype=dt, device="mps")
                    elif kind == "off_align4":
                        buf = torch.full((m * n + 16,), 5.0, dtype=dt, device="mps")
                        out = buf[4 : 4 + m * n].view(m, n)
                    elif kind == "off_unalign3":
                        buf = torch.full((m * n + 16,), 5.0, dtype=dt, device="mps")
                        out = buf[3 : 3 + m * n].view(m, n)
                    elif kind == "trans":
                        out = torch.empty((n, m), dtype=dt, device="mps").t()
                    else:
                        buf = torch.full((m, 2 * n), 5.0, dtype=dt, device="mps")
                        out = buf[:, :n]
                    res = torch.mm(a_m, b_m, out=out)
                    torch.mps.synchronize()
                    ptr_ok = res.data_ptr() == out.data_ptr()
                    sent_ok = True
                    if kind == "off_align4":
                        sent_ok = bool(torch.equal(buf[:4].cpu(), torch.full((4,), 5.0, dtype=dt)))
                    elif kind == "off_unalign3":
                        sent_ok = bool(torch.equal(buf[:3].cpu(), torch.full((3,), 5.0, dtype=dt)))
                    elif kind == "colslice":
                        sent_ok = bool(torch.equal(buf[:, n:].cpu(), torch.full((m, n), 5.0, dtype=dt)))
                    use_fast = base_fast and (kind in ("contig", "off_align4"))
                    ok, rel, rc, me, mc, _, info = _check_tensors(out.cpu(), ref_mm_cpu, ref_mm64, fast_gate=use_fast)
                    if use_fast:
                        _record_fast_stat(fast_stats, f"out_{kind}_{dts}_{m}x{n}x{k}", rel, rc, me, mc, False, info)
                    if ok and ptr_ok and sent_ok:
                        n_pass += 1
                    else:
                        n_fail += 1
                        if p09 or (not ptr_ok) or (not sent_ok):
                            n_fail_p09 += 1
                        failures.append((f"out_{kind}_{dts}_{m}x{n}x{k}", f"p09={p09}", ptr_ok, sent_ok, rel, rc, info))

                # In-place addmm_ and out=c, plus row-broadcast alias addmm(c[0], a, b, out=c)
                c_ip = c_c.to("mps")
                c_ip.addmm_(a_m, b_m, beta=0.75, alpha=1.25)
                torch.mps.synchronize()
                ref_add_cpu = torch.addmm(c_c, a_c, b_c, beta=0.75, alpha=1.25)
                ref_add64 = 1.25 * ref_mm64 + 0.75 * c_c.double()
                ok, rel, rc, me, mc, _, info = _check_tensors(c_ip.cpu(), ref_add_cpu, ref_add64, fast_gate=base_fast)
                if base_fast:
                    _record_fast_stat(fast_stats, f"addmm_inplace_{dts}_{m}x{n}x{k}", rel, rc, me, mc, False, info)
                if ok:
                    n_pass += 1
                else:
                    n_fail += 1
                    if p09:
                        n_fail_p09 += 1
                    failures.append((f"addmm_inplace_{dts}_{m}x{n}x{k}", f"p09={p09}", rel, rc, info))

                if m > 1:
                    c_rb = c_c.to("mps")
                    ref_rb_cpu = torch.addmm(c_c[0], a_c, b_c, beta=0.5, alpha=1.5)
                    ref_rb64 = 1.5 * ref_mm64 + 0.5 * c_c[0].double()
                    torch.addmm(c_rb[0], a_m, b_m, beta=0.5, alpha=1.5, out=c_rb)
                    torch.mps.synchronize()
                    ok, rel, rc, me, mc, _, info = _check_tensors(c_rb.cpu(), ref_rb_cpu, ref_rb64, fast_gate=base_fast)
                    if base_fast:
                        _record_fast_stat(fast_stats, f"addmm_rowbias_alias_{dts}_{m}x{n}x{k}", rel, rc, me, mc, False, info)
                    if ok:
                        n_pass += 1
                    else:
                        n_fail += 1
                        if p09:
                            n_fail_p09 += 1
                        failures.append((f"addmm_rowbias_alias_{dts}_{m}x{n}x{k}", f"p09={p09}", rel, rc, info))

            # Square out-aliasing: mm(a, b, out=a/b) and addmm(c, a, b, out=a/b/c)
            for s in (64, 512):
                scale = 1.0 / (s ** 0.5)
                sa = (torch.randn(s, s, generator=g) * scale).to(dt)
                sb = (torch.randn(s, s, generator=g) * scale).to(dt)
                sc = (torch.randn(s, s, generator=g) * 0.5).to(dt)
                ref_sq_cpu = torch.mm(sa, sb)
                ref_sq64 = sa.double() @ sb.double()
                sq_fast = fast_mode and test_proto.is_fast_shape(s, s, s, dt, False, False)
                for which in ("a", "b"):
                    xm, ym = sa.to("mps"), sb.to("mps")
                    out = xm if which == "a" else ym
                    torch.mm(xm, ym, out=out)
                    torch.mps.synchronize()
                    ok, rel, rc, me, mc, _, info = _check_tensors(out.cpu(), ref_sq_cpu, ref_sq64, fast_gate=sq_fast)
                    if sq_fast:
                        _record_fast_stat(fast_stats, f"mm_alias_{which}_{dts}_{s}", rel, rc, me, mc, False, info)
                    if ok:
                        n_pass += 1
                    else:
                        n_fail += 1
                        n_fail_p09 += 1
                        failures.append((f"mm_alias_{which}_{dts}_{s}", "p09=True", rel, rc, info))
                ref_asq_cpu = torch.addmm(sc, sa, sb, beta=0.5, alpha=1.5)
                ref_asq64 = 1.5 * ref_sq64 + 0.5 * sc.double()
                for which in ("a", "b", "c"):
                    xm, ym, zm = sa.to("mps"), sb.to("mps"), sc.to("mps")
                    out = xm if which == "a" else (ym if which == "b" else zm)
                    torch.addmm(zm, xm, ym, beta=0.5, alpha=1.5, out=out)
                    torch.mps.synchronize()
                    ok, rel, rc, me, mc, _, info = _check_tensors(out.cpu(), ref_asq_cpu, ref_asq64, fast_gate=sq_fast)
                    if sq_fast:
                        _record_fast_stat(fast_stats, f"addmm_alias_{which}_{dts}_{s}", rel, rc, me, mc, False, info)
                    if ok:
                        n_pass += 1
                    else:
                        n_fail += 1
                        n_fail_p09 += 1
                        failures.append((f"addmm_alias_{which}_{dts}_{s}", "p09=True", rel, rc, info))

            # NaN bias with beta=0 (must ignore bias completely)
            nan_shapes = [(32, 128, 256)] + ([(128, 128, 128)] if fast_mode else [])
            for nm, nn, nk in nan_shapes:
                a_c = (torch.randn(nm, nk, generator=g) / (nk ** 0.5)).to(dt)
                b_c = (torch.randn(nn, nk, generator=g) / (nk ** 0.5)).to(dt).t()
                nan_b = torch.full((nn,), float("nan"), dtype=dt, device="mps")
                out = torch.addmm(nan_b, a_c.to("mps"), b_c.t().contiguous().to("mps").t(), beta=0.0, alpha=2.0).cpu()
                ref_cpu = (2.0 * (a_c.float() @ b_c.float())).to(dt)
                ref64 = 2.0 * (a_c.double() @ b_c.double())
                use_fast = fast_mode and test_proto.is_fast_shape(nm, nn, nk, dt, False, True)
                ok, rel, rc, me, mc, _, info = _check_tensors(out, ref_cpu, ref64, fast_gate=use_fast)
                if use_fast:
                    _record_fast_stat(fast_stats, f"addmm_nan_b0_{dts}_{nm}", rel, rc, me, mc, False, info)
                if ok:
                    n_pass += 1
                else:
                    n_fail += 1
                    n_fail_p09 += 1
                    failures.append((f"addmm_nan_b0_{dts}_{nm}", "p09=True", rel, rc, info))

    torch.mps.empty_cache()
    return n_pass, n_fail, n_fail_p09, failures


def run_autograd_linear_tests(fast_mode: bool = False, fast_stats: list = None):
    n_pass = n_fail = n_fail_p09 = 0
    failures = []
    g = torch.Generator(device="cpu").manual_seed(2026)

    specs = [
        # (tag, x_shape, N, K, use_bias)
        ("2d_M1_align", (1, 256), 128, 256, True),
        ("2d_M4_align", (4, 512), 256, 512, True),
        ("2d_M8_skinny", (8, 512), 300, 512, True),
        ("2d_M16_wshare", (16, 512), 333, 512, False),
        ("2d_M32_sk32", (32, 512), 256, 512, True),
        ("2d_M64_sk64", (64, 512), 256, 512, True),
        ("2d_M128_gemm", (128, 256), 256, 256, False),
        ("2d_M512_gemm", (512, 512), 512, 512, True),
        ("2d_odd_17x37x133", (17, 133), 37, 133, True),
        ("3d_2x24_bias", (2, 24, 512), 128, 512, True),
    ]

    for dt in (torch.float16, torch.bfloat16):
        dts = "f16" if dt == torch.float16 else "bf16"
        for tag, x_shape, n, k, use_bias in specs:
            x_c = (torch.randn(x_shape, generator=g) / (k ** 0.5)).to(dt)
            w_c = (torch.randn((n, k), generator=g) / (k ** 0.5)).to(dt)
            b_c = (torch.randn((n,), generator=g) * 0.25).to(dt) if use_bias else None

            # CPU same-dtype reference
            x_rc = x_c.detach().clone().requires_grad_(True)
            w_rc = w_c.detach().clone().requires_grad_(True)
            b_rc = b_c.detach().clone().requires_grad_(True) if use_bias else None
            y_rc = F.linear(x_rc, w_rc, b_rc)
            m_eff = x_c.numel() // k
            dy_c = (torch.randn(y_rc.shape, generator=g) / (max(m_eff, n) ** 0.5)).to(dt)
            y_rc.backward(dy_c)

            # fp64 reference
            x_r64 = x_c.double().detach().requires_grad_(True)
            w_r64 = w_c.double().detach().requires_grad_(True)
            b_r64 = b_c.double().detach().requires_grad_(True) if use_bias else None
            y_r64 = F.linear(x_r64, w_r64, b_r64)
            y_r64.backward(dy_c.double())

            # MPS run
            x_m = x_c.to("mps").detach().requires_grad_(True)
            w_m = w_c.to("mps").detach().requires_grad_(True)
            b_m = b_c.to("mps").detach().requires_grad_(True) if use_bias else None
            y_m = F.linear(x_m, w_m, b_m)
            y_m.backward(dy_c.to("mps"))
            torch.mps.synchronize()

            y_fast = fast_mode and test_proto.is_fast_shape(m_eff, n, k, dt, False, True)
            dx_fast = fast_mode and test_proto.is_fast_shape(m_eff, k, n, dt, False, False)
            checks = [
                ("y", y_m.detach().cpu(), y_rc.detach(), y_r64.detach(), _patch09_handles(m_eff, n, dt), y_fast),
                ("dx", x_m.grad.detach().cpu(), x_rc.grad.detach(), x_r64.grad.detach(), _patch09_handles(m_eff, k, dt), dx_fast),
                ("dw", w_m.grad.detach().cpu(), w_rc.grad.detach(), w_r64.grad.detach(), _patch09_handles(n, k, dt), False),
            ]
            if use_bias:
                checks.append(("db", b_m.grad.detach().cpu(), b_rc.grad.detach(), b_r64.grad.detach(), True, False))

            for label, got, rc_t, r64_t, p09, use_fast in checks:
                ok, rel, rc, me, mc, _, info = _check_tensors(got, rc_t, r64_t, fast_gate=use_fast)
                if use_fast:
                    _record_fast_stat(fast_stats, f"autograd_{dts}_{tag}_{label}", rel, rc, me, mc, False, info)
                if ok:
                    n_pass += 1
                else:
                    n_fail += 1
                    if p09:
                        n_fail_p09 += 1
                    failures.append((f"autograd_{dts}_{tag}_{label}", f"p09={p09}", rel, rc, me, mc, info))

    torch.mps.empty_cache()
    return n_pass, n_fail, n_fail_p09, failures


def run_all_in_process(tag: str, fast_mode: bool = False):
    t0 = time.perf_counter()
    fast_stats = [] if fast_mode else None
    mp, mf, mf_p09, m_fails = run_shape_matrix(fast_mode=fast_mode, fast_stats=fast_stats)
    sp, sf, sf_p09, s_fails = run_slice_and_out_tests(fast_mode=fast_mode, fast_stats=fast_stats)
    ap, af, af_p09, a_fails = run_autograd_linear_tests(fast_mode=fast_mode, fast_stats=fast_stats)
    dt = time.perf_counter() - t0
    tot_p = mp + sp + ap
    tot_f = mf + sf + af
    tot_p09_f = mf_p09 + sf_p09 + af_p09
    print(f"=== [{tag}] elapsed={dt:.1f}s ===", flush=True)
    print(f"  shape_matrix: {mp}/{mp + mf} passed ({mf} failed; {mf_p09} in patch09-fp32 region)", flush=True)
    print(f"  slice_and_out: {sp}/{sp + sf} passed ({sf} failed; {sf_p09} in patch09-fp32 region)", flush=True)
    print(f"  autograd_linear: {ap}/{ap + af} passed ({af} failed; {af_p09} in patch09-fp32 region)", flush=True)
    print(
        f"  TOTAL [{tag}]: {tot_p}/{tot_p + tot_f} passed, {tot_f} failed ({tot_p09_f} in patch09-fp32 region)",
        flush=True,
    )
    if fast_stats:
        rels = sorted(r for _, r, _, _, _ in fast_stats if r > 0.0)
        maxs = sorted(m for _, _, m, _, _ in fast_stats if m > 0.0)
        worst_r = max(fast_stats, key=lambda x: x[1])
        worst_m = max(fast_stats, key=lambda x: x[2])
        ovfs = [x for x in fast_stats if x[3]]
        print(
            f"  FAST STATS ({len(fast_stats)} fast-dispatched checks, {len(ovfs)} ovf30): "
            f"rel/cpu med={rels[len(rels)//2]:.2f}x max={worst_r[1]:.2f}x ({worst_r[0]}), "
            f"max_err/cpu med={maxs[len(maxs)//2]:.2f}x max={worst_m[2]:.2f}x ({worst_m[0]})",
            flush=True,
        )
        for nm, rr, mr, _, inf in ovfs:
            print(f"    ovf30 {nm}: rel/cpu={rr:.2f}x max/cpu={mr:.2f}x {inf}", flush=True)
    for label, flist in (("shape_matrix", m_fails), ("slice_and_out", s_fails), ("autograd", a_fails)):
        if flist:
            print(f"  FAILURES ({label}, showing up to 15):", flush=True)
            for item in flist[:15]:
                print("   ", item, flush=True)
    return tot_p, tot_f, tot_p09_f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub-only", action="store_true", help="Run in current process only (no env=0 subprocess)")
    ap.add_argument(
        "--fast",
        action="store_true",
        help="Apply fast accuracy gate (3x rel, 4x max+slack) on fast-dispatched fp16 shapes (sets torch.backends.cuda.matmul.allow_fp16_accumulation=True)",
    )
    ap.add_argument("--flag-on", action="store_true", help="Set allow_fp16_accumulation=True but keep the strict gate")
    args = ap.parse_args()
    if args.fast or args.flag_on:
        torch.backends.cuda.matmul.allow_fp16_accumulation = True

    if not torch.backends.mps.is_available():
        sys.exit("MPS device is not available.")

    env_val = os.environ.get("PYTORCH_MPS_AMD_GEMM", "1(default)")
    flag = torch.backends.cuda.matmul.allow_fp16_accumulation
    tag = f"PYTORCH_MPS_AMD_GEMM={env_val}" + (" allow_fp16_accumulation=True" if flag else "")
    _, tot_f, tot_p09_f = run_all_in_process(tag, fast_mode=args.fast)

    if args.sub_only:
        if os.environ.get("PYTORCH_MPS_AMD_GEMM") == "0":
            # Exit 1 if any patch-09 fp32 shape regressed; exit 2 if only pre-existing native MPSGraph shapes missed strict 1.15x gate.
            if tot_p09_f > 0:
                sys.exit(1)
            sys.exit(2 if tot_f > 0 else 0)
        sys.exit(1 if tot_f > 0 else 0)

    if tot_f > 0:
        sys.exit(1)

    # Sequential subprocess with PYTORCH_MPS_AMD_GEMM=0 (never parallel on GPU).
    # Intentionally runs WITHOUT --fast even when parent ran --fast, verifying PYTORCH_MPS_AMD_GEMM=0
    # disables fast mode as well (all patch-09 shapes must still meet strict 1.15x exact gate).
    env0 = os.environ.copy()
    env0["PYTORCH_MPS_AMD_GEMM"] = "0"
    print("\n--- Running sequential subprocess with PYTORCH_MPS_AMD_GEMM=0 (strict gate) ---", flush=True)
    proc = subprocess.run(
        [sys.executable, __file__, "--sub-only"] + (["--flag-on"] if args.fast else []),
        env=env0,
        check=False,
    )
    print(f"Subprocess PYTORCH_MPS_AMD_GEMM=0 exit code: {proc.returncode} (0=all strict, 2=0 patch09 fails / native-MPSGraph-only strict misses)", flush=True)
    if proc.returncode not in (0, 2):
        sys.exit(1)


if __name__ == "__main__":
    main()
