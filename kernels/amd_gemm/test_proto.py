"""Correctness test suite for AMD Metal fp16/bf16 GEMM & GEMV kernels."""

import argparse
import sys
import time
import torch
import proto


def _ulp_slack(ref_dtype: torch.Tensor, idx_flat: int) -> float:
    """1 ULP at the value where max abs error occurs (strict 1 ULP slack)."""
    dt = ref_dtype.dtype
    v = ref_dtype.reshape(-1)[idx_flat]
    if not torch.isfinite(v):
        return 0.0
    nxt = torch.nextafter(v, torch.tensor(float("inf"), dtype=dt))
    ulp = abs(float(nxt) - float(v))
    # Minimum positive subnormal/normal floor
    floor = 2.0 ** -14 if dt == torch.float16 else 2.0 ** -126
    return max(ulp, floor)


def is_fast_shape(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    trans_a: bool,
    trans_b: bool,
    a_aligned: bool = True,
    b_aligned: bool = True,
    out_vec4: bool = True,
) -> bool:
    """Mirror proto.can_use_fast_f16 / LinearAlgebra.mm fast fp16 dispatch eligibility."""
    return (
        dtype == torch.float16
        and (not trans_a)
        and a_aligned
        and b_aligned
        and out_vec4
        and M >= 128
        and N >= 64
        and K >= 64
        and (N & 63) == 0
        and (K & 31) == 0
    )


def check_case(
    name: str,
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    trans_a: bool = False,
    trans_b: bool = True,
    use_bias: bool = False,
    alpha: float = 1.0,
    beta: float = 0.0,
    scale_mult: float = 1.0,
    overflow_mode: bool = False,
    variant: str = "auto",
    seed: int = 42,
    fast: bool = False,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale = (1.0 / (max(K, 1) ** 0.5)) * scale_mult
    if overflow_mode:
        # Large inputs (randn * 30) to exercise fp16 intermediate sums & overflow
        scale = 30.0

    # Construct A with requested layout
    if trans_a:
        a_base = (torch.randn(K, M, generator=g) * scale).to(dtype)
        a_cpu = a_base.t()
    else:
        a_cpu = (torch.randn(M, K, generator=g) * scale).to(dtype)

    # Construct B with requested layout
    if trans_b:
        b_base = (torch.randn(N, K, generator=g) * scale).to(dtype)
        b_cpu = b_base.t()
    else:
        b_cpu = (torch.randn(K, N, generator=g) * scale).to(dtype)

    bias_cpu = (torch.randn(N, generator=g) * 0.25).to(dtype) if use_bias else None
    c_cpu = (torch.randn(M, N, generator=g) * 0.5).to(dtype) if beta != 0 else None

    # Move to MPS preserving layout (no host copies / contiguous conversions!)
    if trans_a:
        a_mps = a_base.to("mps").t()
    else:
        a_mps = a_cpu.to("mps")

    if trans_b:
        b_mps = b_base.to("mps").t()
    else:
        b_mps = b_cpu.to("mps")

    bias_mps = bias_cpu.to("mps") if use_bias else None
    c_mps = c_cpu.to("mps") if beta != 0 else None

    # Run our Metal kernel
    if variant == "auto":
        if (not trans_a) and trans_b and alpha == 1.0 and beta == 0.0:
            out_mps = proto.linear(a_mps, b_mps.t(), bias=bias_mps, fast=fast)
        else:
            out_mps = proto.mm(a_mps, b_mps, bias=bias_mps, alpha=alpha, beta=beta, c=c_mps, fast=fast)
    else:
        out_mps = proto.mm_variant(
            a_mps, b_mps, bias=bias_mps, alpha=alpha, beta=beta, c=c_mps, variant=variant, fast=fast
        )
    torch.mps.synchronize()
    out = out_mps.cpu()

    # Determine whether fast gate applies (only when fast mode actually dispatches fast fp16 kernel)
    a_aligned = (not trans_a) and (M <= 1 or (K & 7) == 0)
    b_aligned = (N <= 1 or (K & 7) == 0) if trans_b else (K <= 1 or (N & 7) == 0)
    use_fast_gate = fast and (variant in ("auto", "gemm_fast_64x128", "gemm_fast_64x64")) and is_fast_shape(
        M, N, K, dtype, trans_a, trans_b, a_aligned=a_aligned, b_aligned=b_aligned
    )
    rel_lim_mult = 3.0 if use_fast_gate else 1.15
    max_lim_mult = 4.0 if use_fast_gate else 2.0

    # CPU same-dtype reference (single op in same dtype)
    if beta != 0.0:
        ref_cpu = torch.addmm(c_cpu, a_cpu, b_cpu, beta=beta, alpha=alpha)
        if use_bias:
            ref_cpu_f32 = alpha * (a_cpu.float() @ b_cpu.float()) + beta * c_cpu.float() + bias_cpu.float()
            ref_cpu = ref_cpu_f32.to(dtype)
    elif use_bias and alpha == 1.0:
        ref_cpu = torch.nn.functional.linear(a_cpu, b_cpu.t(), bias_cpu)
    elif alpha == 1.0:
        ref_cpu = torch.mm(a_cpu, b_cpu)
    else:
        ref_cpu = (alpha * (a_cpu.float() @ b_cpu.float()) + (bias_cpu.float() if use_bias else 0.0)).to(dtype)

    # fp64 reference
    ref64 = alpha * (a_cpu.double() @ b_cpu.double())
    if beta != 0.0:
        ref64 = ref64 + beta * c_cpu.double()
    if use_bias:
        ref64 = ref64 + bias_cpu.double()

    if overflow_mode:
        # Must match CPU: inf (with same sign) where CPU gives inf, finite otherwise, no NaNs
        out_inf = torch.isinf(out)
        cpu_inf = torch.isinf(ref_cpu)
        out_nan = torch.isnan(out)
        cpu_nan = torch.isnan(ref_cpu)
        inf_match = bool(torch.equal(out_inf, cpu_inf))
        sign_match = bool(torch.equal(torch.sign(out[out_inf]), torch.sign(ref_cpu[cpu_inf]))) if inf_match and out_inf.any() else inf_match
        nan_ok = bool(torch.equal(out_nan, cpu_nan))
        fin_mask = torch.isfinite(ref_cpu) & torch.isfinite(out)
        if fin_mask.any():
            diff_out = (out[fin_mask].double() - ref64[fin_mask])
            diff_cpu = (ref_cpu[fin_mask].double() - ref64[fin_mask])
            denom = ref64[fin_mask].norm().item()
            rel = (diff_out.norm().item() / denom) if denom > 0 else diff_out.norm().item()
            rel_cpu = (diff_cpu.norm().item() / denom) if denom > 0 else diff_cpu.norm().item()
            abs_out = diff_out.abs()
            max_idx = int(abs_out.argmax().item())
            max_err = float(abs_out[max_idx].item())
            max_err_cpu = float(diff_cpu.abs().max().item())
            slack = _ulp_slack(ref_cpu[fin_mask], max_idx)
            rel_ok = (rel <= rel_lim_mult * rel_cpu) if (use_fast_gate and rel_cpu > 0.0) else (rel <= rel_lim_mult * rel_cpu + 1e-6)
            acc_ok = rel_ok and (max_err <= max_lim_mult * max_err_cpu + slack)
        else:
            rel = rel_cpu = max_err = max_err_cpu = slack = 0.0
            acc_ok = True
        passed = inf_match and sign_match and nan_ok and acc_ok
        tag = "[FAST] " if use_fast_gate else ""
        info = f"{tag}inf={int(out_inf.sum())}/{int(cpu_inf.sum())} sign={sign_match} nan={int(out_nan.sum())}"
        return passed, rel, rel_cpu, max_err, max_err_cpu, slack, info, use_fast_gate

    # Standard finite accuracy gate
    all_finite = bool(torch.isfinite(out).all())
    if not all_finite:
        return False, float("inf"), 0.0, float("inf"), 0.0, 0.0, "NON-FINITE OUTPUT", use_fast_gate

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
    slack = _ulp_slack(ref_cpu, max_idx)

    rel_ok = (rel <= rel_lim_mult * rel_cpu) if (use_fast_gate and rel_cpu > 0.0) else (rel <= rel_lim_mult * rel_cpu + 1e-6)
    max_ok = max_err <= max_lim_mult * max_err_cpu + slack
    passed = all_finite and rel_ok and max_ok
    info = "[FAST]" if use_fast_gate else ""
    if not rel_ok:
        info += f" REL_FAIL({rel/max(rel_cpu,1e-12):.2f}x)"
    if not max_ok:
        info += f" MAX_FAIL(lim={max_lim_mult*max_err_cpu+slack:.2e})"
    return passed, rel, rel_cpu, max_err, max_err_cpu, slack, info.strip(), use_fast_gate


def test_unsupported_layouts():
    a = torch.randn(16, 16, device="mps", dtype=torch.float16)[::2, ::2]
    b = torch.randn(8, 8, device="mps", dtype=torch.float16)
    try:
        proto.mm(a, b)
        return False, "Did not raise on non-unit stride A"
    except ValueError:
        pass
    a2 = torch.randn(8, 8, device="mps", dtype=torch.float16)
    b2 = torch.randn(16, 16, device="mps", dtype=torch.float16)[::2, ::2]
    try:
        proto.mm(a2, b2)
        return False, "Did not raise on non-unit stride B"
    except ValueError:
        pass
    return True, "ValueError raised as expected"


def build_test_cases():
    cases = []

    # 1. Comprehensive M x (N, K) grid covering all required sizes from SPEC.md:
    # M in {1,2,3,4,5,7,8,15,16,17,33,64,100,512,2048} (plus 32 to hit 32x64 tile)
    # N,K in {1,3,5,37,64,333,4096} subset
    ms = [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 33, 64, 100, 512, 2048]
    nk_small = [(1, 1), (3, 5), (5, 37), (37, 64), (64, 333), (333, 37)]

    for dt in [torch.float16, torch.bfloat16]:
        dt_s = "f16" if dt == torch.float16 else "bf16"
        # Every M with multiple tricky odd N,K pairs + 4096
        for idx, m in enumerate(ms):
            n, k = nk_small[idx % len(nk_small)]
            cases.append((f"{dt_s}_odd_{m}x{n}x{k}", m, n, k, dt, False, True, idx % 2 == 0, 1.0, 0.0, 1.0, False))
            if m in (1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 33, 64):
                cases.append((f"{dt_s}_edge_{m}x64x333", m, 64, 333, dt, False, True, True, 1.0, 0.0, 1.0, False))
            if m in (1, 4, 17, 64, 512):
                cases.append((f"{dt_s}_N1_{m}x1x333", m, 1, 333, dt, False, True, True, 1.0, 0.0, 1.0, False))
                cases.append((f"{dt_s}_K1_{m}x37x1", m, 37, 1, dt, False, True, False, 1.0, 0.0, 1.0, False))

        # LLM Linear shapes: 4096x4096, 4096x11008, 11008x4096
        for m in [1, 2, 4, 8, 16, 32, 64, 512, 2048]:
            cases.append((f"{dt_s}_lin4096_M{m}", m, 4096, 4096, dt, False, True, True, 1.0, 0.0, 1.0, False))
        for m in [1, 4, 8, 16, 32, 64, 512]:
            cases.append((f"{dt_s}_lin4k11k_M{m}", m, 4096, 11008, dt, False, True, True, 1.0, 0.0, 1.0, False))
            cases.append((f"{dt_s}_lin11k4k_M{m}", m, 11008, 4096, dt, False, True, False, 1.0, 0.0, 1.0, False))

        # Phase 1b small-M suite: M in {5,6,8,9,12,16,24,31,32,48,64} x odd N/K + aligned Split-K, bias on/off
        p1b_ms = [5, 6, 8, 9, 12, 16, 24, 31, 32, 48, 64]
        for idx, m in enumerate(p1b_ms):
            # Odd N with K%8==0 (exercises skinny_wave / skinny_wshare edge-N clamping)
            cases.append((f"{dt_s}_p1b_oddN_{m}x37x256_b0", m, 37, 256, dt, False, True, False, 1.0, 0.0, 1.0, False))
            cases.append((f"{dt_s}_p1b_oddN_{m}x333x512_b1", m, 333, 512, dt, False, True, True, 1.0, 0.0, 1.0, False))
            # Odd N and odd K (exercises general fallback path for arbitrary small-M)
            odd_n, odd_k = [(37, 37), (65, 133), (333, 37), (1, 133)][idx % 4]
            cases.append((f"{dt_s}_p1b_oddNK_{m}x{odd_n}x{odd_k}_b{idx%2}", m, odd_n, odd_k, dt, False, True, idx % 2 == 1, 1.0, 0.0, 1.0, False))
            # Aligned N%64==0, K>=512 (exercises skinny_wave / skinny_wshare / gemm_sk_32 / gemm_sk_64)
            cases.append((f"{dt_s}_p1b_skNT_{m}x128x512_b0", m, 128, 512, dt, False, True, False, 1.0, 0.0, 1.0, False))
            cases.append((f"{dt_s}_p1b_skNT_{m}x128x512_b1", m, 128, 512, dt, False, True, True, 1.0, 0.0, 1.0, False))

        # Phase 1b NN Split-K & alpha/beta/bias on skinny + Split-K paths
        for m in [6, 12, 24, 31, 48, 64]:
            cases.append((f"{dt_s}_p1b_NN_{m}x128x512", m, 128, 512, dt, False, False, True, 1.0, 0.0, 1.0, False))
            cases.append((f"{dt_s}_p1b_abNT_{m}x128x512", m, 128, 512, dt, False, True, True, 1.25, -0.5, 1.0, False))
            cases.append((f"{dt_s}_p1b_abNN_{m}x128x512", m, 128, 512, dt, False, False, False, 0.75, 1.5, 1.0, False))

        # All 4 transpose combinations (NN, NT, TN, TT) for GEMV-range, small-M, medium-M, odd sizes, and fast-interior multiples
        for (ta, tb, tag) in [(False, False, "NN"), (False, True, "NT"), (True, False, "TN"), (True, True, "TT")]:
            for (m, n, k) in [(1, 64, 64), (4, 333, 37), (17, 65, 130), (100, 128, 256), (256, 256, 256)]:
                cases.append((f"{dt_s}_{tag}_{m}x{n}x{k}", m, n, k, dt, ta, tb, True, 1.0, 0.0, 1.0, False))
        # Fast-interior NN without bias (exercises gemm_af_*_nn_m0 / gemm_af_bf16_64_nn_flds)
        cases.append((f"{dt_s}_NN_nobias_256", 256, 256, 256, dt, False, False, False, 1.0, 0.0, 1.0, False))
        cases.append((f"{dt_s}_NN_nobias_8x64", 8, 64, 128, dt, False, False, False, 1.0, 0.0, 1.0, False))
        cases.append((f"{dt_s}_NN_nobias_16x64", 16, 64, 128, dt, False, False, False, 1.0, 0.0, 1.0, False))
        cases.append((f"{dt_s}_NN_nobias_32x64", 32, 64, 128, dt, False, False, False, 1.0, 0.0, 1.0, False))

        # alpha / beta / bias combinations
        for (m, n, k) in [(1, 64, 128), (4, 333, 64), (16, 64, 128), (64, 128, 256)]:
            cases.append((f"{dt_s}_ab_{m}x{n}x{k}", m, n, k, dt, False, True, False, 1.5, -0.75, 1.0, False))
            cases.append((f"{dt_s}_abbias_{m}x{n}x{k}", m, n, k, dt, False, False, True, 0.5, 1.25, 1.0, False))

    # Large-magnitude & fp16 overflow tests (x*30)
    for (m, n, k) in [(1, 64, 64), (4, 128, 256), (8, 128, 512), (24, 128, 512), (64, 64, 64), (64, 128, 512)]:
        cases.append((f"f16_big30_fin_{m}x{n}x{k}", m, n, k, torch.float16, False, True, False, 1.0, 0.0, 30.0, False))
    for (m, n, k) in [(1, 128, 512), (4, 128, 512), (8, 128, 512), (16, 128, 512), (31, 128, 512), (48, 128, 1024), (64, 128, 1024)]:
        cases.append((f"f16_ovf30_{m}x{n}x{k}", m, n, k, torch.float16, False, True, False, 1.0, 0.0, 30.0, True))

    return cases


def build_fast_extra_cases():
    """Additional Phase 3 fast-mode test cases (M >= 128, 64x128 & 64x64 tiles, clamped M, NN/NT, ovf30, bf16 check)."""
    cases = []
    # 1. Fast fp16 NT & NN covering 64x64 (clamped & aligned) and 64x128 tiles
    for (m, n, k, tb, use_bias, alpha, beta, tag) in [
        (128, 128, 64,  True,  False, 1.0,  0.0,  "f64_NT_128x128x64"),
        (128, 128, 64,  False, True,  1.0,  0.0,  "f64_NN_128x128x64"),
        (128, 192, 96,  True,  True,  1.25, -0.5, "f64_NT_128x192x96_ab"),
        (128, 192, 96,  False, False, 0.75, 1.5,  "f64_NN_128x192x96_ab"),
        (130, 256, 128, True,  True,  1.0,  0.0,  "f64_NT_clampM130"),
        (130, 256, 128, False, False, 1.0,  0.0,  "f64_NN_clampM130"),
        (192, 320, 256, True,  True,  1.0,  0.0,  "f64_NT_192x320x256"),
        (256, 512, 512, False, False, 1.0,  0.0,  "f128_NN_256x512x512"),
        (256, 512, 512, True,  True,  1.5,  -0.25,"f64_NT_256x512x512_ab"),
        (300, 512, 256, True,  True,  1.0,  0.0,  "f64_NT_clampM300"),
        (300, 512, 256, False, True,  0.5,  0.75, "f64_NN_clampM300_ab"),
        (384, 4096, 256, True, True,  1.0,  0.0,  "f128_NT_384x4096x256"),
        (512, 1024, 512, False, True, 1.25, -0.5, "f128_NN_512x1024_ab"),
        (512, 4096, 512, True, True,  1.0,  0.0,  "f128_NT_512x4096x512"),
        (1024, 1024, 1024, False, False, 1.0, 0.0,"f128_NN_1024cubed"),
        (1024, 4096, 1024, True, True, 1.0, 0.0,  "f128_NT_1024x4096"),
        (2048, 2048, 2048, False, False, 1.0, 0.0,"f128_NN_2048cubed"),
    ]:
        cases.append((f"f16_fast_{tag}", m, n, k, torch.float16, False, tb, use_bias, alpha, beta, 1.0, False))

    # 2. BF16 at M >= 128 must NEVER enter fast mode (must still pass strict 1.15x exact gate)
    for (m, n, k, tb, tag) in [
        (128, 256, 256, True,  "bf16_stay_exact_NT128"),
        (512, 1024, 512, False,"bf16_stay_exact_NN512"),
        (512, 4096, 512, True, "bf16_stay_exact_NT512"),
    ]:
        cases.append((tag, m, n, k, torch.bfloat16, False, tb, True, 1.0, 0.0, 1.0, False))

    # 3. Large-magnitude & x*30 overflow tests at M >= 128 (exercises both 64x64 and 64x128 fast tiles!)
    for (m, n, k, tb) in [
        (128, 128, 512, True),
        (128, 256, 512, False),
        (256, 512, 512, False),
        (384, 4096, 512, True),
    ]:
        lay = "NT" if tb else "NN"
        cases.append((f"f16_fast_big30_{lay}_{m}x{n}x{k}", m, n, k, torch.float16, False, tb, False, 1.0, 0.0, 30.0, False))

    for (m, n, k, tb) in [
        (128, 128, 512, True),   # 64x64 NT
        (128, 128, 512, False),  # 64x64 NN
        (130, 128, 512, True),   # 64x64 NT clamped M
        (192, 128, 512, True),   # 64x64 NT
        (256, 128, 512, False),  # 64x64 NN
        (256, 512, 512, False),  # 64x128 NN
        (128, 128, 768, True),   # 64x64 NT higher overflow count (~135 infs)
        (384, 4096, 256, True),  # 64x128 NT
    ]:
        lay = "NT" if tb else "NN"
        cases.append((f"f16_fast_ovf30_{lay}_{m}x{n}x{k}", m, n, k, torch.float16, False, tb, False, 1.0, 0.0, 30.0, True))

    return cases


def test_sliced_offsets(fast: bool = False):
    """Verify non-zero storage_offset (aligned and unaligned) without host copies."""
    g = torch.Generator(device="cpu").manual_seed(999)
    for dt in (torch.float16, torch.bfloat16):
        big_a = (torch.randn(160, 560, generator=g) / 20.0).to(dt)
        big_w = (torch.randn(272, 560, generator=g) / 20.0).to(dt)
        cases = [
            (0, 8, 8, 1, 64, 128),    # aligned offset, GEMV M=1
            (1, 3, 5, 4, 64, 128),    # unaligned offset, GEMV M=4
            (2, 8, 8, 8, 64, 512),    # aligned offset, skinny_wave M=8
            (1, 8, 8, 16, 65, 512),   # aligned offset, skinny_wshare M=16 odd N
            (2, 8, 8, 31, 128, 512),  # aligned offset, gemm_sk_32 M=31
            (2, 8, 8, 48, 128, 512),  # aligned offset, gemm_sk_64 M=48
            (2, 8, 8, 64, 64, 128),   # aligned offset, GEMM 64x64
            (3, 5, 7, 17, 65, 130),   # unaligned offset, odd GEMM
        ]
        if fast:
            cases += [
                (2, 8, 8, 128, 128, 256),  # aligned offset, fast 64x64 NT
                (2, 8, 8, 130, 256, 256),  # aligned offset, fast clamped-M NT
                (3, 5, 7, 128, 128, 256),  # unaligned offset, stays exact
            ]
        for off_m, off_k, off_n, m, n, k in cases:
            a_c = big_a[off_m:off_m + m, off_k:off_k + k]
            w_c = big_w[off_n:off_n + n, off_k:off_k + k]
            a_m = big_a.to("mps")[off_m:off_m + m, off_k:off_k + k]
            w_m = big_w.to("mps")[off_n:off_n + n, off_k:off_k + k]
            out = proto.linear(a_m, w_m, fast=fast).cpu()
            ref_cpu = torch.nn.functional.linear(a_c, w_c)
            ref64 = a_c.double() @ w_c.t().double()
            rel = (out.double() - ref64).norm().item() / ref64.norm().item()
            rel_cpu = (ref_cpu.double() - ref64).norm().item() / ref64.norm().item()
            a_al = (a_m.storage_offset() % 8 == 0) and (a_m.stride(0) % 8 == 0)
            b_al = (w_m.storage_offset() % 8 == 0) and (w_m.stride(0) % 8 == 0)
            used_fast = fast and is_fast_shape(m, n, k, dt, False, True, a_aligned=a_al, b_aligned=b_al)
            lim = 3.0 if used_fast else 1.15
            if not (torch.isfinite(out).all() and rel <= lim * rel_cpu + 1e-6):
                return False, f"Slice failed {dt} off=({off_m},{off_k},{off_n}) rel={rel:.3e} cpu={rel_cpu:.3e} fast={used_fast}"
    return True, f"All {len(cases) * 2} aligned/unaligned slice offset tests passed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="auto", help="Specific kernel variant to test (default: auto)")
    parser.add_argument("--dtype", choices=["all", "f16", "bf16"], default="all")
    parser.add_argument("--quick", action="store_true", help="Run a smaller subset for fast iteration")
    parser.add_argument("--fast", action="store_true", help="Enable opt-in fast fp16 mode and fast accuracy gate for fast-dispatched shapes")
    args = parser.parse_args()

    t_start = time.perf_counter()
    ok_layout, msg_layout = test_unsupported_layouts()
    print(f"[LAYOUT CHECK] {'PASS' if ok_layout else 'FAIL'}: {msg_layout}")
    ok_slice, msg_slice = test_sliced_offsets(fast=args.fast)
    print(f"[SLICE  CHECK] {'PASS' if ok_slice else 'FAIL'}: {msg_slice}")

    cases = build_test_cases()
    if args.fast:
        cases = cases + build_fast_extra_cases()
    if args.dtype != "all":
        want = torch.float16 if args.dtype == "f16" else torch.bfloat16
        cases = [c for c in cases if c[4] == want]
    if args.quick:
        cases = [c for c in cases if c[1] <= 512 and c[2] <= 4096 and c[3] <= 4096][::2]

    # Filter if testing a GEMV-only variant (M <= 4 and B transposed)
    if args.variant.startswith("gemv_"):
        cases = [c for c in cases if c[1] <= 4 and c[6]]

    print(f"{'Case':32s} {'Shape':16s} {'Status':6s} {'rel':10s} {'rel_cpu':10s} {'max_err':10s} {'cpu_max':10s} {'Note'}")
    print("-" * 114)

    n_pass = 0
    n_fail = 0
    failures = []
    fast_rel_ratios = []
    fast_max_ratios = []
    fast_ovf_pass = 0
    fast_ovf_tot = 0
    for idx, (name, m, n, k, dt, ta, tb, use_bias, alpha, beta, smult, ovf) in enumerate(cases):
        passed, rel, rel_cpu, max_err, max_err_cpu, slack, info, used_fast = check_case(
            name, m, n, k, dt, ta, tb, use_bias, alpha, beta, smult, ovf,
            variant=args.variant, seed=100 + idx, fast=args.fast,
        )
        if used_fast:
            if rel_cpu > 0.0:
                fast_rel_ratios.append((rel / rel_cpu, name))
            if max_err_cpu > 0.0:
                fast_max_ratios.append((max_err / max_err_cpu, name))
            if ovf:
                fast_ovf_tot += 1
                if passed:
                    fast_ovf_pass += 1
        status = "PASS" if passed else "FAIL"
        if passed:
            n_pass += 1
        else:
            n_fail += 1
            failures.append((name, m, n, k, rel, rel_cpu, max_err, max_err_cpu, slack, info))
        print(
            f"{name:32s} {f'{m}x{n}x{k}':16s} {status:6s} "
            f"{rel:10.3e} {rel_cpu:10.3e} {max_err:10.3e} {max_err_cpu:10.3e} {info}"
        )

    elapsed = time.perf_counter() - t_start
    print("-" * 114)
    mode_tag = f"{args.variant}+fast" if args.fast else args.variant
    print(f"Summary ({mode_tag}): {n_pass} passed, {n_fail} failed in {elapsed:.1f}s")
    if fast_rel_ratios:
        w_rel, w_rel_name = max(fast_rel_ratios)
        med_rel = sorted(r for r, _ in fast_rel_ratios)[len(fast_rel_ratios) // 2]
        w_max, w_max_name = max(fast_max_ratios)
        med_max = sorted(r for r, _ in fast_max_ratios)[len(fast_max_ratios) // 2]
        print(
            f"Fast-dispatched stats ({len(fast_rel_ratios)} shapes): "
            f"rel/cpu med={med_rel:.2f}x max={w_rel:.2f}x ({w_rel_name}) | "
            f"max_err/cpu med={med_max:.2f}x max={w_max:.2f}x ({w_max_name}) | "
            f"ovf30 inf-parity={fast_ovf_pass}/{fast_ovf_tot}"
        )
    if failures:
        print("FAILURES:")
        for f in failures[:20]:
            print(" ", f)
    if (not ok_layout) or (not ok_slice) or n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
