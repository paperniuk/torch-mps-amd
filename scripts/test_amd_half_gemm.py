"""Correctness tests for discrete AMD MPS fp16/bf16 float32-accumulation GEMM patch.

Validates mm, addmm, bmm, baddbmm, addbmm, and nn.functional.linear (forward + backward)
on MPS for float16, bfloat16, and float32 control against CPU float64 references.
Usage: python test_amd_half_gemm.py [--quick]
"""

import argparse
import math
import sys
import torch
import torch.nn.functional as F

DEV = torch.device("mps")
TINY = 1e-12
DTYPES = [("fp16", torch.float16, 2e-3), ("bf16", torch.bfloat16, 1e-2), ("fp32", torch.float32, 1e-5)]
BETA_ALPHA_EXTRA = [(0.0, 1.0), (0.0, 2.0), (1.0, 1.0), (1.0, 2.0), (0.5, 1.0)]


def randn_scaled(shape, dtype, k):
    return (torch.randn(shape, dtype=torch.float32) * (1.0 / math.sqrt(k))).to(dtype)


def to_mps(x_cpu, trans=False):
    t = x_cpu.to(DEV)
    if not trans:
        return t
    return t.t().contiguous().t() if t.dim() == 2 else t.transpose(1, 2).contiguous().transpose(1, 2)


def tensor_error(got, ref):
    g, r = got.detach().to("cpu", dtype=torch.float64), ref.detach().to("cpu", dtype=torch.float64)
    if g.shape != r.shape:
        return float("inf"), False
    r_bad, g_bad = bool((~torch.isfinite(r)).any().item()), bool((~torch.isfinite(g)).any().item())
    if g_bad and not r_bad:
        return float("nan"), False
    if r_bad:
        same = torch.equal(torch.isnan(g), torch.isnan(r)) and torch.equal(torch.isinf(g), torch.isinf(r))
        return (0.0 if same else float("nan")), same
    diff = torch.linalg.vector_norm((g - r).reshape(-1)).item()
    base = torch.linalg.vector_norm(r.reshape(-1)).item()
    return diff / max(base, TINY), True


class Runner:
    def __init__(self):
        self.passed = 0
        self.failed = 0

    def check(self, name, pairs, tol, extra_ok=True, note=""):
        max_rel, ok, notes = 0.0, extra_ok, ([note] if note else [])
        for label, got, ref in pairs:
            if got is None:
                ok, max_rel = False, float("nan")
                notes.append(f"{label}=None")
                continue
            rel, fin_ok = tensor_error(got, ref)
            if not fin_ok or not math.isfinite(rel):
                ok, max_rel = False, float("nan")
                notes.append(f"{label}=non-finite" if not fin_ok else f"{label}={rel}")
            else:
                if math.isfinite(max_rel) and rel > max_rel:
                    max_rel = rel
                if rel > tol:
                    ok = False
                    notes.append(f"{label}={rel:.3e}")
        suffix = f" ({', '.join(notes)})" if (not ok and notes) else ""
        print(f"[{'PASS' if ok else 'FAIL'}] {name} rel={max_rel:.3e}{suffix}", flush=True)
        self.passed += int(ok)
        self.failed += int(not ok)

    def run(self, name, fn, tol):
        try:
            res = fn()
            if isinstance(res, tuple) and len(res) == 3 and isinstance(res[0], list):
                self.check(name, res[0], tol, extra_ok=res[1], note=res[2])
            else:
                self.check(name, res, tol)
        except Exception as exc:
            self.failed += 1
            print(f"[FAIL] {name} rel=nan ({type(exc).__name__}: {exc})", flush=True)
            torch.mps.empty_cache()


def _mps_matmul(op, a_cpu, b_cpu, ref, ta=False, tb=False, big=False):
    a, b = to_mps(a_cpu, ta), to_mps(b_cpu, tb)
    got = op(a, b)
    try:
        return [("out", got.cpu(), ref)]
    finally:
        del a, b, got
        if big:
            torch.mps.empty_cache()


def test_mm(r, dname, dtype, tol, quick):
    shapes = [(1, 64, 64), (7, 33, 9), (17, 64, 5), (8, 8, 8), (64, 4096, 4096), (64, 16384, 1000)]
    if not quick:
        shapes.append((4096, 4096, 4096))
    layouts = [("NN", False, False), ("NT", False, True), ("TN", True, False), ("TT", True, True)]
    with torch.no_grad():
        for m, k, n in shapes:
            a_cpu, b_cpu = randn_scaled((m, k), dtype, k), randn_scaled((k, n), dtype, k)
            ref = torch.mm(a_cpu.double(), b_cpu.double())
            big = m * k + k * n + m * n >= 1_000_000
            for lname, ta, tb in layouts:
                r.run(f"mm_{dname}_{lname}_{m}x{k}x{n}",
                      lambda ta=ta, tb=tb: _mps_matmul(torch.mm, a_cpu, b_cpu, ref, ta, tb, big), tol)
            del a_cpu, b_cpu, ref
            if big:
                torch.mps.empty_cache()

        if not quick:
            m, k, n = 4608, 16384, 256  # row-chunking stress case
            a_cpu, b_cpu = randn_scaled((m, k), dtype, k), randn_scaled((k, n), dtype, k)
            ref = torch.mm(a_cpu.double(), b_cpu.double())
            r.run(f"mm_stress_{dname}_{m}x{k}x{n}",
                  lambda: _mps_matmul(torch.mm, a_cpu, b_cpu, ref, big=True), tol)
            del a_cpu, b_cpu, ref
            torch.mps.empty_cache()

        # out= variants: contiguous, transposed, column-slice
        m, k, n = 64, 8192, 2050
        a_cpu, b_cpu = randn_scaled((m, k), dtype, k), randn_scaled((k, n), dtype, k)
        ref = torch.mm(a_cpu.double(), b_cpu.double())
        a, b = a_cpu.to(DEV), b_cpu.to(DEV)

        def _out_case(kind):
            buf = None
            if kind == "contig":
                out = torch.empty((m, n), dtype=dtype, device=DEV)
            elif kind == "trans":
                out = torch.empty((n, m), dtype=dtype, device=DEV).t()
            else:
                buf = torch.full((m, 2 * n), 3.0, dtype=dtype, device=DEV)
                out = buf[:, :n]
            res = torch.mm(a, b, out=out)
            ok, note = (res.data_ptr() == out.data_ptr()), ""
            if not ok:
                note = "out ptr changed"
            elif buf is not None and not torch.equal(buf[:, n:].cpu(), torch.full((m, n), 3.0, dtype=dtype)):
                ok, note = False, "sentinel corrupted"
            return [("out", out.cpu(), ref)], ok, note

        for kind in ("contig", "trans", "colslice"):
            r.run(f"mm_out_{kind}_{dname}_{m}x{k}x{n}", lambda kind=kind: _out_case(kind), tol)
        del a, b, a_cpu, b_cpu, ref
        torch.mps.empty_cache()


def _run_add_gemm(r, op_name, op, ip_name, a_cpu, b_cpu, ref_mm, bias_shapes, ip_shape, nan_shapes, dname, dtype, tol, do_ba):
    k = a_cpu.shape[-1]
    a_mps, b_mps, a_f64, b_f64 = a_cpu.to(DEV), b_cpu.to(DEV), a_cpu.double(), b_cpu.double()

    for bname, bshape in bias_shapes:
        c_cpu = randn_scaled(bshape, dtype, k)
        ref = op(c_cpu.double(), a_f64, b_f64, beta=0.5, alpha=2.0)
        r.run(f"{op_name}_{dname}_{bname}_b0.5_a2",
              lambda c=c_cpu, ref=ref: [("out", op(c.to(DEV), a_mps, b_mps, beta=0.5, alpha=2.0).cpu(), ref)], tol)

    c_full = randn_scaled(ip_shape, dtype, k)
    if do_ba:
        for beta, alpha in BETA_ALPHA_EXTRA:
            ref = op(c_full.double(), a_f64, b_f64, beta=beta, alpha=alpha)
            r.run(f"{op_name}_{dname}_b{beta}_a{alpha}",
                  lambda beta=beta, alpha=alpha, ref=ref: [("out", op(c_full.to(DEV), a_mps, b_mps, beta=beta, alpha=alpha).cpu(), ref)], tol)

    ref_2mm = 2.0 * ref_mm
    for bname, bshape in nan_shapes:
        r.run(f"{op_name}_{dname}_nanbias_{bname}_b0_a2",
              lambda bs=bshape: [("out", op(torch.full(bs, float("nan"), dtype=dtype, device=DEV), a_mps, b_mps, beta=0.0, alpha=2.0).cpu(), ref_2mm)], tol)

    ref_ip = op(c_full.double(), a_f64, b_f64, beta=0.5, alpha=2.0)
    def _inplace():
        c = c_full.to(DEV)
        getattr(c, ip_name)(a_mps, b_mps, beta=0.5, alpha=2.0)
        return [("out", c.cpu(), ref_ip)]
    r.run(f"{ip_name}_{dname}", _inplace, tol)
    del a_mps, b_mps


def test_addmm_and_alias(r, dname, dtype, tol):
    m, k, n, s = 64, 256, 300, 512  # s >= 512: the upstream out=input race fails every time there
    with torch.no_grad():
        a_cpu, b_cpu = randn_scaled((m, k), dtype, k), randn_scaled((k, n), dtype, k)
        _run_add_gemm(
            r, "addmm", torch.addmm, "addmm_", a_cpu, b_cpu, torch.mm(a_cpu.double(), b_cpu.double()),
            [("N", (n,)), ("1xN", (1, n)), ("Mx1", (m, 1)), ("MxN", (m, n)), ("0d", ())],
            (m, n), [("MxN", (m, n)), ("N", (n,))], dname, dtype, tol, do_ba=True,
        )
        # out= aliasing: square mm(a, b, out=a/b) and addmm(c, a, b, out=c)
        sa, sb, sc = randn_scaled((s, s), dtype, s), randn_scaled((s, s), dtype, s), randn_scaled((s, s), dtype, s)
        ref_sq = torch.mm(sa.double(), sb.double())
        ref_sq_add = torch.addmm(sc.double(), sa.double(), sb.double(), beta=0.5, alpha=2.0)
        def _alias(which):
            x, y = sa.to(DEV), sb.to(DEV)
            if which in ("a", "b"):
                out = x if which == "a" else y
                torch.mm(x, y, out=out)
                return [("out", out.cpu(), ref_sq)]
            z = sc.to(DEV)
            torch.addmm(z, x, y, beta=0.5, alpha=2.0, out=z)
            return [("out", z.cpu(), ref_sq_add)]
        for name, which in [(f"mm_alias_out_a_{dname}_{s}x{s}", "a"), (f"mm_alias_out_b_{dname}_{s}x{s}", "b"), (f"addmm_alias_out_c_{dname}_{s}x{s}", "c")]:
            r.run(name, lambda w=which: _alias(w), tol)
        # bmm(a, b, out=a/b) on square batches
        ba, bb = randn_scaled((3, s // 2, s // 2), dtype, s // 2), randn_scaled((3, s // 2, s // 2), dtype, s // 2)
        ref_b = torch.bmm(ba.double(), bb.double())
        def _balias(which):
            x, y = ba.to(DEV), bb.to(DEV)
            out = x if which == "a" else y
            torch.bmm(x, y, out=out)
            return [("out", out.cpu(), ref_b)]
        for which in "ab":
            r.run(f"bmm_alias_out_{which}_{dname}_3x{s // 2}", lambda w=which: _balias(w), tol)
        torch.mps.empty_cache()


def test_bmm_suite(r, dname, dtype, tol, quick):
    shapes = [(1, 128, 256, 512), (3, 128, 256, 512), (37, 128, 256, 512)]
    if not quick:
        shapes.append((8, 1024, 2048, 1024))
    with torch.no_grad():
        for bsz, m, k, n in shapes:
            a_cpu, b_cpu = randn_scaled((bsz, m, k), dtype, k), randn_scaled((bsz, k, n), dtype, k)
            ref = torch.bmm(a_cpu.double(), b_cpu.double())
            big = bsz * (m * k + k * n + m * n) >= 1_000_000
            for lname, tb in [("NN", False), ("NT", True)]:
                r.run(f"bmm_{dname}_{lname}_{bsz}x{m}x{k}x{n}",
                      lambda tb=tb: _mps_matmul(torch.bmm, a_cpu, b_cpu, ref, False, tb, big), tol)
            if bsz == 3:
                def _noncontig_out():
                    a, b = a_cpu.to(DEV), b_cpu.to(DEV)
                    out = torch.empty((bsz, n, m), dtype=dtype, device=DEV).transpose(1, 2)
                    ok = torch.bmm(a, b, out=out).data_ptr() == out.data_ptr()
                    return [("out", out.cpu(), ref)], ok, ("" if ok else "out ptr changed")
                r.run(f"bmm_out_trans_{dname}_{bsz}x{m}x{k}x{n}", _noncontig_out, tol)
            del a_cpu, b_cpu, ref
            if big:
                torch.mps.empty_cache()

        bsz, m, k, n = 5, 64, 128, 96
        a_cpu, b_cpu = randn_scaled((bsz, m, k), dtype, k), randn_scaled((bsz, k, n), dtype, k)
        ref_bmm = torch.bmm(a_cpu.double(), b_cpu.double())
        _run_add_gemm(
            r, "baddbmm", torch.baddbmm, "baddbmm_", a_cpu, b_cpu, ref_bmm,
            [("BMN", (bsz, m, n)), ("MN", (m, n)), ("N", (n,)), ("1x1xN", (1, 1, n))],
            (bsz, m, n), [("BMN", (bsz, m, n))], dname, dtype, tol, do_ba=True,
        )
        _run_add_gemm(
            r, "addbmm", torch.addbmm, "addbmm_", a_cpu, b_cpu, ref_bmm.sum(dim=0),
            [("MN", (m, n)), ("N", (n,))], (m, n), [("MN", (m, n))], dname, dtype, tol, do_ba=False,
        )
        torch.mps.empty_cache()


def test_linear(r, dname, dtype, tol):
    k, n = 256, 300
    specs = [(f"2d_M{m}_{'bias' if b else 'nobias'}", (m, k), (n, k), b)
             for m in (1, 2, 4, 8, 64, 2048) for b in (None, (n,))] + [
        ("3d_2x333_nobias", (2, 333, k), (n, k), None), ("3d_2x333_bias", (2, 333, k), (n, k), (n,)),
        ("1d_in_nobias", (k,), (n, k), None), ("1d_in_bias", (k,), (n, k), (n,)),
        ("1d_w_2d_in_nobias", (64, k), (k,), None), ("1d_w_2d_in_bias0d", (64, k), (k,), ()),
        ("1d_w_1d_in_nobias", (k,), (k,), None),
    ]
    for tag, x_shape, w_shape, b_shape in specs:
        def _case(x_shape=x_shape, w_shape=w_shape, b_shape=b_shape):
            x_c, w_c = randn_scaled(x_shape, dtype, k), randn_scaled(w_shape, dtype, k)
            b_c = None if b_shape is None else randn_scaled(b_shape, dtype, k)
            x_r, w_r = x_c.double().detach().requires_grad_(True), w_c.double().detach().requires_grad_(True)
            b_r = None if b_c is None else b_c.double().detach().requires_grad_(True)
            # Explicit reference: CPU F.linear rejects a 1-D weight combined with a bias.
            y_r = x_r @ (w_r.t() if w_r.dim() == 2 else w_r)
            y_r = y_r if b_r is None else y_r + b_r
            m_eff = math.prod(x_shape[:-1]) if len(x_shape) > 1 else 1
            dy_c = randn_scaled(y_r.shape, dtype, max(m_eff, w_shape[0] if len(w_shape) == 2 else 1))
            y_r.backward(dy_c.double())

            x_m, w_m = x_c.to(DEV).detach().requires_grad_(True), w_c.to(DEV).detach().requires_grad_(True)
            b_m = None if b_c is None else b_c.to(DEV).detach().requires_grad_(True)
            y_m = F.linear(x_m, w_m, b_m)
            y_m.backward(dy_c.to(DEV))

            g = lambda t: None if t.grad is None else t.grad.detach().cpu()
            pairs = [("y", y_m.detach().cpu(), y_r.detach()), ("dx", g(x_m), x_r.grad), ("dw", g(w_m), w_r.grad)]
            if b_m is not None:
                pairs.append(("db", g(b_m), b_r.grad))
            return pairs
        r.run(f"linear_{dname}_{tag}", _case, tol)
    torch.mps.empty_cache()


def main():
    ap = argparse.ArgumentParser(description="Correctness tests for AMD MPS half GEMM patch")
    ap.add_argument("--quick", action="store_true", help="Skip the largest stress/chunking cases")
    args = ap.parse_args()
    if not torch.backends.mps.is_available():
        sys.exit("MPS device is not available.")
    torch.manual_seed(0)
    r = Runner()
    for dname, dtype, tol in DTYPES:
        test_mm(r, dname, dtype, tol, args.quick)
        test_addmm_and_alias(r, dname, dtype, tol)
        test_bmm_suite(r, dname, dtype, tol, args.quick)
        test_linear(r, dname, dtype, tol)
    print(f"SUMMARY: {r.passed} passed, {r.failed} failed")
    sys.exit(1 if r.failed else 0)


if __name__ == "__main__":
    main()
