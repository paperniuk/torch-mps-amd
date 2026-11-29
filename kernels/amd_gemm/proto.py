"""Standalone prototype Python wrappers for AMD RDNA1 Metal GEMM/GEMV kernels."""

from pathlib import Path
import torch

_SHADER_PATH = Path(__file__).parent / "amd_gemm.metal"
_FAST_SHADER_PATH = Path(__file__).parent / "amd_gemm_fast.metal"
_LIB = None
_FAST_LIB = None
_KERNELS = {}
_FAST_KERNELS = {}
_DUMMY_BUFFERS = {}
_SK_SCRATCH = {}


def _get_sk_scratch(needed: int, device: torch.device) -> torch.Tensor:
    """Reusable fp32 Split-K scratch buffer on the single serial MPS stream."""
    buf = _SK_SCRATCH.get(device)
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, dtype=torch.float32, device=device)
        _SK_SCRATCH[device] = buf
    return buf


def _choose_sk(M: int, N: int, K: int, bm: int) -> int:
    """Choose K-split factor for RDNA1 (20 CUs): target ~256-320 TGs when under-saturated."""
    ntg_2d = ((N + 63) >> 6) * ((M + bm - 1) // bm)
    total_kt = K >> 5  # K // 32
    max_sk = min(8, total_kt >> 3)  # require >= 8 K-tiles (256 K-elems) per split
    if max_sk < 2:
        return 1
    if bm == 32:
        if ntg_2d >= 256:
            return 1
        sk = max(2, (256 + ntg_2d - 1) // ntg_2d)
    else:
        if ntg_2d <= 64:
            sk = 5
        elif ntg_2d <= 128:
            sk = 2
        elif M <= 64 and ntg_2d <= 192:
            sk = 4 if total_kt >= 128 else 2
        else:
            return 1
    return min(sk, max_sk)


def _get_lib():
    global _LIB
    if _LIB is None:
        src = _SHADER_PATH.read_text()
        _LIB = torch.mps.compile_shader(src)
        _KERNELS.clear()
    return _LIB


def _get_kernel(name: str):
    """Cache MetalKernelFunction handles; getattr(lib, name) recreates PSO (~0.95ms/call!)."""
    fn = _KERNELS.get(name)
    if fn is None:
        fn = getattr(_get_lib(), name)
        _KERNELS[name] = fn
    return fn


def _get_fast_lib():
    global _FAST_LIB
    if _FAST_LIB is None:
        src = _FAST_SHADER_PATH.read_text()
        _FAST_LIB = torch.mps.compile_shader(src)
        _FAST_KERNELS.clear()
    return _FAST_LIB


def _get_fast_kernel(name: str):
    fn = _FAST_KERNELS.get(name)
    if fn is None:
        fn = getattr(_get_fast_lib(), name)
        _FAST_KERNELS[name] = fn
    return fn


def reload_shaders():
    """Force recompile of amd_gemm.metal and amd_gemm_fast.metal."""
    global _LIB, _FAST_LIB
    _LIB = None
    _FAST_LIB = None
    _KERNELS.clear()
    _FAST_KERNELS.clear()
    return _get_lib()


def _get_dummy(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (dtype, device)
    buf = _DUMMY_BUFFERS.get(key)
    if buf is None:
        buf = torch.zeros(1, dtype=dtype, device=device)
        _DUMMY_BUFFERS[key] = buf
    return buf


def _validate_2d(t: torch.Tensor, name: str):
    if t.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {tuple(t.shape)}")
    if t.device.type != "mps":
        raise ValueError(f"{name} must be on mps device, got {t.device}")
    if t.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"{name} must be float16 or bfloat16, got {t.dtype}")
    d0, d1 = t.shape
    s0, s1 = t.stride()
    if (d0 > 1 or d1 > 1) and s0 != 1 and s1 != 1:
        raise ValueError(
            f"Unsupported layout for {name} (non-unit stride in both dims): "
            f"shape={tuple(t.shape)}, stride={tuple(t.stride())}"
        )


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _prepare_args(a, b, bias, alpha, beta, c, b_is_w: bool = False):
    _validate_2d(a, "a")
    _validate_2d(b, "b")
    if a.dtype != b.dtype:
        raise ValueError(f"dtype mismatch: a is {a.dtype}, b is {b.dtype}")
    M, K = a.shape
    if b_is_w:
        N, K2 = b.shape
        sb0, sb1 = b.stride(1), b.stride(0)
    else:
        K2, N = b.shape
        sb0, sb1 = b.stride()
    if K != K2:
        raise ValueError(f"shape mismatch: a is {(M, K)}, b is {(K2, N)}")

    dtype = a.dtype
    device = a.device
    has_bias = bias is not None
    has_beta = (beta != 0)

    if has_bias:
        if bias.ndim != 1 or bias.shape[0] != N:
            raise ValueError(f"bias must have shape ({N},), got {tuple(bias.shape)}")
        if bias.device != device or bias.dtype != dtype:
            raise ValueError("bias device/dtype mismatch")
        bias_buf = bias
        sbias = bias.stride(0)
    else:
        bias_buf = _get_dummy(dtype, device)
        sbias = 0

    if has_beta:
        if c is None:
            raise ValueError("c must be provided when beta != 0")
        if c.device != device or c.dtype != dtype:
            raise ValueError("c device/dtype mismatch")
        c_exp = c.expand(M, N)
        cin_buf = c_exp
        sc0, sc1 = c_exp.stride()
    else:
        cin_buf = _get_dummy(dtype, device)
        sc0, sc1 = 0, 0

    sa0, sa1 = a.stride()
    a_off = a.storage_offset()
    b_off = b.storage_offset()

    b_k_contig = (sb0 == 1)
    a_trans = (sa0 == 1) and (M > 1) and (sa1 != 1)
    b_trans = (sb0 == 1) and (N == 1 or sb1 != 1)

    b_vec8_t = (sb0 == 1) and (N <= 1 or (sb1 % 8 == 0)) and (b_off % 8 == 0)
    a_vec8_n = (sa1 == 1) and (M <= 1 or (sa0 % 8 == 0)) and (a_off % 8 == 0)
    b_vec8_n = (sb1 == 1) and (K <= 1 or (sb0 % 8 == 0)) and (b_off % 8 == 0)
    a_vec8_t = (sa0 == 1) and (K <= 1 or (sa1 % 8 == 0)) and (a_off % 8 == 0)

    flags = (
        (1 if has_bias else 0)
        | (2 if has_beta else 0)
        | (4 if b_vec8_t else 0)
        | (8 if a_vec8_n else 0)
        | (16 if a_trans else 0)
        | (32 if b_trans else 0)
        | (64 if b_vec8_n else 0)
        | (128 if a_vec8_t else 0)
    )

    args_tuple = (M, N, K, sa0, sa1, sb0, sb1, sc0, sc1, sbias, flags, 1)
    ab_tuple = (float(alpha), float(beta))
    meta = {
        "b_k_contig": b_k_contig,
        "a_trans": a_trans,
        "b_trans": b_trans,
        "b_vec8_t": b_vec8_t,
        "a_vec8_n": a_vec8_n,
        "b_vec8_n": b_vec8_n,
        "has_beta": has_beta,
    }
    return M, N, K, dtype, device, cin_buf, bias_buf, args_tuple, ab_tuple, meta


def can_use_fast_f16(M: int, N: int, K: int, dtype: torch.dtype, a_fast_ok: bool, b_fast_ok: bool) -> bool:
    """Measured fast fp16 winning range: fp16 only, M>=128, N>=64 (N%64==0), K>=64 (K%32==0), NT/NN aligned."""
    return (
        dtype == torch.float16
        and a_fast_ok
        and b_fast_ok
        and M >= 128
        and N >= 64
        and K >= 64
        and (N & 63) == 0
        and (K & 31) == 0
    )


def _select_fast_f16_tile(M: int, N: int, K: int, b_trans: bool) -> int:
    """Choose BN=128 vs BN=64 for fast fp16 kernels based on measured RDNA1 crossovers."""
    if (M & 63) == 0 and (N & 127) == 0:
        ntg_128 = (M >> 6) * (N >> 7)
        if b_trans:
            if ntg_128 >= 160 or (ntg_128 >= 128 and K > 4096):
                return 128
        else:
            if ntg_128 >= 32:
                return 128
    return 64


def mm_variant(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    c: torch.Tensor | None = None,
    variant: str = "auto",
    _b_is_w: bool = False,
    fast: bool = False,
) -> torch.Tensor:
    """Matrix multiply with explicit kernel variant selector for testing & tuning."""
    M, N, K, dtype, device, cin_buf, bias_buf, args_tuple, ab_tuple, meta = (
        _prepare_args(a, b, bias, alpha, beta, c, b_is_w=_b_is_w)
    )
    out = torch.empty((M, N), dtype=dtype, device=device)
    if M == 0 or N == 0:
        return out
    if K == 0:
        val = torch.zeros((M, N), dtype=torch.float32, device=device)
        if beta != 0:
            val = val + float(beta) * c.expand(M, N).float()
        if bias is not None:
            val = val + bias.float()
        return val.to(dtype)

    dt_tag = "f16" if dtype == torch.float16 else "bf16"
    b_k_contig = meta["b_k_contig"]
    gemv_fast_ok = (
        meta["b_vec8_t"] and meta["a_vec8_n"]
        and (K >= 8) and ((K & 7) == 0)
        and (not meta["has_beta"])
    )
    skinny_ok = (
        meta["b_vec8_t"] and meta["a_vec8_n"]
        and (K >= 8) and ((K & 7) == 0)
    )

    # Helper to check fast-interior & Split-K GEMM eligibility
    a_fast_ok = (not meta["a_trans"]) and meta["a_vec8_n"]
    b_trans = meta["b_trans"]
    b_fast_ok = meta["b_vec8_t"] if b_trans else meta["b_vec8_n"]
    lay_tag = "nt" if b_trans else "nn"
    sk_ok = a_fast_ok and b_fast_ok and ((N & 63) == 0) and ((K & 31) == 0) and (K >= 256)

    # Opt-in FAST fp16 path (half accumulation, BK=32 flush every 8 via v_fma_mix_f32)
    if (fast and variant == "auto") or variant in ("gemm_fast_64x128", "gemm_fast_64x64"):
        if can_use_fast_f16(M, N, K, dtype, a_fast_ok, b_fast_ok):
            if variant == "gemm_fast_64x128" and (M & 63) == 0 and (N & 127) == 0:
                bn_f = 128
            elif variant == "gemm_fast_64x64":
                bn_f = 64
            else:
                bn_f = _select_fast_f16_tile(M, N, K, b_trans)
            fn = _get_fast_kernel(f"gemm_fast_f16_64x{bn_f}_{lay_tag}")
            nth = 128 if bn_f == 128 else 64
            ntg_x = N // bn_f
            ntg_y = _cdiv(M, 64)
            fn(
                a, b, cin_buf, bias_buf, out, args_tuple, ab_tuple,
                threads=(ntg_x * nth, ntg_y, 1),
                group_size=(nth, 1, 1),
            )
            return out
        if variant in ("gemm_fast_64x128", "gemm_fast_64x64"):
            variant = "auto"

    def can_fast(bm: int, bn: int, bk: int) -> bool:
        return (
            a_fast_ok and b_fast_ok and (not meta["has_beta"])
            and (M % bm == 0) and (N % bn == 0) and (K % bk == 0)
        )

    if variant == "auto":
        if M <= 4 and b_k_contig:
            if M == 1 and K >= 8192 and gemv_fast_ok:
                variant = "gemv_sub16"
            else:
                variant = "gemv_simd"
        elif M <= 8:
            variant = "skinny_wave" if skinny_ok else "gemm_a_8x64"
        elif M <= 24:
            if skinny_ok:
                variant = "skinny_wshare"
            elif M <= 12:
                variant = "gemm_a_8x64"
            else:
                variant = "gemm_a_16x64"
        elif M <= 32:
            if sk_ok and _choose_sk(M, N, K, 32) >= 2:
                variant = "gemm_sk_32"
            elif skinny_ok:
                variant = "skinny_wshare"
            else:
                variant = "gemm_a_32x64"
        elif M <= 128:
            if sk_ok and _choose_sk(M, N, K, 64) >= 2:
                variant = "gemm_sk_64"
            elif M <= 64 and skinny_ok and not can_fast(64, 64, 32):
                variant = "skinny_wshare"
            else:
                variant = "gemm_a_64x64"
        else:
            variant = "gemm_a_64x64"

    # ---- Phase 1b Skinny Wave-GEMV (M=5..8): 4 waves/TG, 16 N-rows/TG, 8 M-rows ----
    if variant == "skinny_wave":
        if not skinny_ok:
            variant = "gemm_a_8x64"
        else:
            fn = _get_kernel(f"skinny_wave_8x4_{dt_tag}")
            ntg_x = _cdiv(N, 16)
            ntg_y = _cdiv(M, 8)
            fn(
                a, b, cin_buf, bias_buf, out, args_tuple, ab_tuple,
                threads=(ntg_x * 128, ntg_y, 1),
                group_size=(128, 1, 1),
            )
            return out

    # ---- Phase 1b Skinny W-Share Wave-GEMV (M=9..24, odd-N fallback up to 64) ----
    if variant == "skinny_wshare":
        if not skinny_ok:
            variant = "gemm_a_16x64" if M <= 24 else "gemm_a_64x64"
        else:
            fn = _get_kernel(f"skinny_wshare_8x4_{dt_tag}")
            mw = min(_cdiv(M, 8), 4)
            tg_size = mw * 32
            ntg_x = _cdiv(N, 4)
            ntg_y = _cdiv(M, mw * 8)
            fn(
                a, b, cin_buf, bias_buf, out, args_tuple, ab_tuple,
                threads=(ntg_x * tg_size, ntg_y, 1),
                group_size=(tg_size, 1, 1),
            )
            return out

    # ---- Phase 1b Split-K Staggered Tiled GEMM (32x64 for M=25..32, 64x64 for M=33..128) ----
    if variant in ("gemm_sk_32", "gemm_sk_64"):
        bm_sk = 32 if variant == "gemm_sk_32" else 64
        if not sk_ok:
            variant = "gemm_a_32x64" if bm_sk == 32 else "gemm_a_64x64"
        else:
            sk = _choose_sk(M, N, K, bm_sk)
            if sk < 2:
                # Allow explicit variant calls to force sk=2 when K>=64
                sk = min(2, max(1, K >> 5))
            scratch = _get_sk_scratch(sk * M * N, device)
            sk_args = args_tuple[:-1] + (sk,)
            fn_p1 = _get_kernel(f"gemm_sk_{dt_tag}_{bm_sk}_{lay_tag}")
            fn_p2 = _get_kernel(f"splitk_reduce_{dt_tag}")
            ntg_x = N >> 6
            ntg_y = _cdiv(M, bm_sk)
            fn_p1(
                a, b, scratch, sk_args,
                threads=(ntg_x * 64, ntg_y, sk),
                group_size=(64, 1, 1),
            )
            tot4 = (M * N) >> 2
            fn_p2(
                scratch, cin_buf, bias_buf, out, sk_args, ab_tuple,
                threads=(_cdiv(tot4, 256) * 256, 1, 1),
                group_size=(256, 1, 1),
            )
            return out

    # ---- GEMV Design 1: Wave32 per row, 2x K-unroll, staggered ----
    if variant == "gemv_simd":
        if not b_k_contig or M > 4:
            variant = "gemm_a_16x64"
        else:
            tg_size = 128
            ntg = _cdiv(N, 4)
            if gemv_fast_ok:
                fn = _get_kernel(f"gemv_simd_fast_{dt_tag}_m{M}")
                fn(
                    a, b, bias_buf, out, args_tuple, ab_tuple,
                    threads=(ntg * tg_size, 1, 1),
                    group_size=(tg_size, 1, 1),
                )
            else:
                fn = _get_kernel(f"gemv_simd_gen_{dt_tag}_m{M}")
                fn(
                    a, b, cin_buf, bias_buf, out, args_tuple, ab_tuple,
                    threads=(ntg * tg_size, 1, 1),
                    group_size=(tg_size, 1, 1),
                )
            return out

    # ---- GEMV Design 2: Half-wave (16 lanes/row, 2 rows/Wave32), staggered ----
    if variant == "gemv_sub16":
        if not b_k_contig or M > 4:
            variant = "gemm_a_16x64"
        else:
            if gemv_fast_ok:
                fn = _get_kernel(f"gemv_sub16_fast_{dt_tag}_m{M}")
                tg_size = 256
                ntg = _cdiv(N, 16)
                fn(
                    a, b, bias_buf, out, args_tuple, ab_tuple,
                    threads=(ntg * tg_size, 1, 1),
                    group_size=(tg_size, 1, 1),
                )
            else:
                fn = _get_kernel(f"gemv_simd_gen_{dt_tag}_m{M}")
                tg_size = 128
                ntg = _cdiv(N, 4)
                fn(
                    a, b, cin_buf, bias_buf, out, args_tuple, ab_tuple,
                    threads=(ntg * tg_size, 1, 1),
                    group_size=(tg_size, 1, 1),
                )
            return out

    # ---- GEMV Design 3: Multi-wave cooperative K-reduction per 4 rows ----
    if variant == "gemv_coop":
        if not b_k_contig or M > 4:
            variant = "gemm_a_16x64"
        else:
            tg_size = 128
            ntg = _cdiv(N, 4)
            if M in (2, 3):
                fn = _get_kernel(f"gemv_simd_gen_{dt_tag}_m{M}")
            else:
                fn = _get_kernel(f"gemv_coop_{dt_tag}_m{M}")
            fn(
                a, b, cin_buf, bias_buf, out, args_tuple, ab_tuple,
                threads=(ntg * tg_size, 1, 1),
                group_size=(tg_size, 1, 1),
            )
            return out

    # ---- GEMM Variant (a) tiles ----
    if variant == "gemm_a_8x64":
        if can_fast(8, 64, 64):
            fn = _get_kernel(f"gemm_af_{dt_tag}_8_{lay_tag}")
            bm, bn, tx, ty = 8, 64, 16, 4
            fn(a, b, bias_buf, out, args_tuple, ab_tuple,
               threads=(_cdiv(N, bn) * tx, _cdiv(M, bm) * ty, 1), group_size=(tx, ty, 1))
            return out
        fn = _get_kernel(f"gemm_ag_{dt_tag}_16")
        bm, bn, tx, ty = 16, 64, 16, 4
    elif variant == "gemm_a_16x64":
        if can_fast(16, 64, 32):
            fn = _get_kernel(f"gemm_af_{dt_tag}_16_{lay_tag}")
            bm, bn, tx, ty = 16, 64, 16, 4
            fn(a, b, bias_buf, out, args_tuple, ab_tuple,
               threads=(_cdiv(N, bn) * tx, _cdiv(M, bm) * ty, 1), group_size=(tx, ty, 1))
            return out
        fn = _get_kernel(f"gemm_ag_{dt_tag}_16")
        bm, bn, tx, ty = 16, 64, 16, 4
    elif variant == "gemm_a_32x64":
        if can_fast(32, 64, 32):
            fn = _get_kernel(f"gemm_af_{dt_tag}_32_{lay_tag}")
            bm, bn, tx, ty = 32, 64, 16, 8
            fn(a, b, bias_buf, out, args_tuple, ab_tuple,
               threads=(_cdiv(N, bn) * tx, _cdiv(M, bm) * ty, 1), group_size=(tx, ty, 1))
            return out
        fn = _get_kernel(f"gemm_ag_{dt_tag}_16")
        bm, bn, tx, ty = 16, 64, 16, 4
    elif variant == "gemm_a_64x64":
        if can_fast(64, 64, 32):
            if dtype == torch.float16:
                if b_trans and M <= 256:
                    fn = _get_kernel("gemm_af_f16_64_nt_pf")
                else:
                    fn = _get_kernel(f"gemm_af_f16_64_{lay_tag}_m0")
            else:
                if (not b_trans) and M <= 2048:
                    fn = _get_kernel("gemm_af_bf16_64_nn_flds")
                else:
                    fn = _get_kernel(f"gemm_af_bf16_64_{lay_tag}_pf")
            bm, bn, tx, ty = 64, 64, 8, 8
            fn(a, b, bias_buf, out, args_tuple, ab_tuple,
               threads=(_cdiv(N, bn) * tx, _cdiv(M, bm) * ty, 1), group_size=(tx, ty, 1))
            return out
        fn = _get_kernel(f"gemm_ag_{dt_tag}_64")
        bm, bn, tx, ty = 64, 64, 8, 8
    # ---- GEMM Variants (b) & (c) (fp16 only, kept for reproducible evaluation) ----
    elif variant == "gemm_b_f16":
        if dtype != torch.float16:
            raise ValueError("gemm_b_f16 only supports float16")
        fn = _get_kernel("gemm_b_f16_64x64")
        bm, bn, tx, ty = 64, 64, 8, 8
    elif variant == "gemm_c_f16_f4":
        if dtype != torch.float16:
            raise ValueError("gemm_c_f16_f4 only supports float16")
        fn = _get_kernel("gemm_c_f16_f4")
        bm, bn, tx, ty = 64, 128, 16, 16
    elif variant == "gemm_c_f16_f8":
        if dtype != torch.float16:
            raise ValueError("gemm_c_f16_f8 only supports float16")
        fn = _get_kernel("gemm_c_f16_f8")
        bm, bn, tx, ty = 64, 128, 16, 16
    else:
        raise ValueError(f"Unknown variant: {variant}")

    ntg_x = _cdiv(N, bn)
    ntg_y = _cdiv(M, bm)
    fn(
        a, b, cin_buf, bias_buf, out, args_tuple, ab_tuple,
        threads=(ntg_x * tx, ntg_y * ty, 1),
        group_size=(tx, ty, 1),
    )
    return out


def mm(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    c: torch.Tensor | None = None,
    fast: bool = False,
) -> torch.Tensor:
    """C[M,N] = alpha * a[M,K] @ b[K,N] + beta * c (+ bias[N])."""
    return mm_variant(a, b, bias=bias, alpha=alpha, beta=beta, c=c, variant="auto", fast=fast)


def linear(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    fast: bool = False,
) -> torch.Tensor:
    """y[..., N] = x[..., K] @ w[N, K]^T + bias[N]."""
    if w.ndim != 2:
        raise ValueError(f"w must be 2D [N, K], got {tuple(w.shape)}")

    # Ultra-low-overhead fast path for hot 2D decode & small-M linear (M <= 128, contiguous aligned W & x)
    # Note: when fast=True and M==128 on fp16, bypass this shortcut so fast fp16 GEMM handles M=128.
    if (
        x.ndim == 2
        and 1 <= x.shape[0] <= (127 if (fast and x.dtype == torch.float16) else 128)
        and x.is_contiguous()
        and w.is_contiguous()
        and x.device.type == "mps"
        and w.device.type == "mps"
        and x.dtype == w.dtype
        and (x.dtype == torch.float16 or x.dtype == torch.bfloat16)
    ):
        M, K = x.shape
        N, K2 = w.shape
        if (
            K == K2
            and K >= 8
            and (K & 7) == 0
            and N > 0
            and (x.storage_offset() & 7) == 0
            and (w.storage_offset() & 7) == 0
            and (bias is None or (bias.ndim == 1 and bias.shape[0] == N and bias.dtype == x.dtype and bias.device == x.device))
        ):
            dt_tag = "f16" if x.dtype == torch.float16 else "bf16"
            dummy = _get_dummy(x.dtype, x.device)
            if bias is not None:
                bias_buf = bias
                sbias = bias.stride(0)
                flags = 45  # 1 | 4 | 8 | 32
            else:
                bias_buf = dummy
                sbias = 0
                flags = 44  # 4 | 8 | 32
            if M <= 4:
                out = torch.empty((M, N), dtype=x.dtype, device=x.device)
                args_tuple = (M, N, K, K, 1, 1, K, 0, 0, sbias, flags, 1)
                if M == 1 and K >= 8192:
                    fn = _get_kernel(f"gemv_sub16_fast_{dt_tag}_m1")
                    fn(x, w, bias_buf, out, args_tuple, (1.0, 0.0),
                       threads=(((N + 15) >> 4) << 8, 1, 1), group_size=(256, 1, 1))
                else:
                    fn = _get_kernel(f"gemv_simd_fast_{dt_tag}_m{M}")
                    fn(x, w, bias_buf, out, args_tuple, (1.0, 0.0),
                       threads=(((N + 3) >> 2) << 7, 1, 1), group_size=(128, 1, 1))
                return out
            if M <= 8:
                out = torch.empty((M, N), dtype=x.dtype, device=x.device)
                args_tuple = (M, N, K, K, 1, 1, K, 0, 0, sbias, flags, 1)
                fn = _get_kernel(f"skinny_wave_8x4_{dt_tag}")
                fn(x, w, dummy, bias_buf, out, args_tuple, (1.0, 0.0),
                   threads=(((N + 15) >> 4) << 7, 1, 1), group_size=(128, 1, 1))
                return out
            if M <= 24:
                out = torch.empty((M, N), dtype=x.dtype, device=x.device)
                args_tuple = (M, N, K, K, 1, 1, K, 0, 0, sbias, flags, 1)
                mw = (M + 7) >> 3
                tg_size = mw << 5
                fn = _get_kernel(f"skinny_wshare_8x4_{dt_tag}")
                fn(x, w, dummy, bias_buf, out, args_tuple, (1.0, 0.0),
                   threads=(((N + 3) >> 2) * tg_size, 1, 1), group_size=(tg_size, 1, 1))
                return out
            if M <= 32:
                if (N & 63) == 0 and (K & 31) == 0 and K >= 256:
                    sk = _choose_sk(M, N, K, 32)
                    if sk >= 2:
                        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
                        scratch = _get_sk_scratch(sk * M * N, x.device)
                        sk_args = (M, N, K, K, 1, 1, K, 0, 0, sbias, flags, sk)
                        fn_p1 = _get_kernel(f"gemm_sk_{dt_tag}_32_nt")
                        fn_p2 = _get_kernel(f"splitk_reduce_{dt_tag}")
                        fn_p1(x, w, scratch, sk_args,
                              threads=(N, 1, sk), group_size=(64, 1, 1))
                        tot4 = (M * N) >> 2
                        fn_p2(scratch, dummy, bias_buf, out, sk_args, (1.0, 0.0),
                              threads=(((tot4 + 255) >> 8) << 8, 1, 1), group_size=(256, 1, 1))
                        return out
                out = torch.empty((M, N), dtype=x.dtype, device=x.device)
                args_tuple = (M, N, K, K, 1, 1, K, 0, 0, sbias, flags, 1)
                fn = _get_kernel(f"skinny_wshare_8x4_{dt_tag}")
                fn(x, w, dummy, bias_buf, out, args_tuple, (1.0, 0.0),
                   threads=(((N + 3) >> 2) << 7, 1, 1), group_size=(128, 1, 1))
                return out
            # 33 <= M <= 128
            if (N & 63) == 0 and (K & 31) == 0 and K >= 256:
                sk = _choose_sk(M, N, K, 64)
                if sk >= 2:
                    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
                    scratch = _get_sk_scratch(sk * M * N, x.device)
                    sk_args = (M, N, K, K, 1, 1, K, 0, 0, sbias, flags, sk)
                    fn_p1 = _get_kernel(f"gemm_sk_{dt_tag}_64_nt")
                    fn_p2 = _get_kernel(f"splitk_reduce_{dt_tag}")
                    ntg_y = (M + 63) >> 6
                    fn_p1(x, w, scratch, sk_args,
                          threads=(N, ntg_y, sk), group_size=(64, 1, 1))
                    tot4 = (M * N) >> 2
                    fn_p2(scratch, dummy, bias_buf, out, sk_args, (1.0, 0.0),
                          threads=(((tot4 + 255) >> 8) << 8, 1, 1), group_size=(256, 1, 1))
                    return out

    orig_shape = x.shape
    if x.ndim == 1:
        x2d = x.unsqueeze(0)
        out = mm_variant(x2d, w, bias=bias, variant="auto", _b_is_w=True, fast=fast)
        return out.squeeze(0)
    elif x.ndim == 2:
        return mm_variant(x, w, bias=bias, variant="auto", _b_is_w=True, fast=fast)
    else:
        x2d = x.reshape(-1, orig_shape[-1])
        out = mm_variant(x2d, w, bias=bias, variant="auto", _b_is_w=True, fast=fast)
        return out.reshape(*orig_shape[:-1], w.shape[0])
