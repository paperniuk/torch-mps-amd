"""Benchmark AMD Metal fp16/bf16 GEMM & GEMV kernels vs PyTorch MPS baseline."""

import argparse
import statistics
import time
import torch
import proto


def time_ms_sync(fn, warmup: int = 8, iters: int = 25) -> float:
    """Median single-call latency with torch.mps.synchronize() around each call."""
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    times = []
    for _ in range(iters):
        torch.mps.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.mps.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def time_ms_batched(fn, reps: int = 10, warmup: int = 4, iters: int = 25) -> float:
    """Median per-call GPU time over `reps` back-to-back calls inside synchronize()."""
    for _ in range(warmup):
        for _ in range(reps):
            fn()
        torch.mps.synchronize()
    times = []
    for _ in range(iters):
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.mps.synchronize()
        times.append((time.perf_counter() - t0) * 1e3 / reps)
    return statistics.median(times)


def run_suite(dtype: torch.dtype, variant: str = "auto", iters: int = 25):
    dt_name = "fp16" if dtype == torch.float16 else "bf16"
    print(f"\n=== Benchmark [{dt_name}] variant={variant} (median of {iters} iters, sync-per-iter) ===")
    print(
        f"{'Op / Shape':24s} {'Torch ms':>9s} {'Ours ms':>9s} {'Speedup':>8s} "
        f"{'Torch TF':>9s} {'Ours TF':>9s} {'W GB/s':>8s} | {'GPU ms':>7s} {'GPU GB/s':>9s} {'GPU Spd':>8s}"
    )
    print("-" * 112)

    def run_row(label, torch_fn, our_fn, M, N, K, big=False):
        wup = 4 if big else 8
        t_torch = time_ms_sync(torch_fn, warmup=wup, iters=iters)
        t_ours = time_ms_sync(our_fn, warmup=wup, iters=iters)
        flops = 2.0 * M * N * K
        tf_torch = flops / (t_torch * 1e-3) / 1e12
        tf_ours = flops / (t_ours * 1e-3) / 1e12
        wb = N * K * 2.0
        if M <= 64:
            bw_sync = wb / (t_ours * 1e-3) / 1e9
            reps_ours = 20 if M <= 16 else (12 if M <= 32 else 8)
            reps_torch = min(reps_ours, 5 if t_torch >= 10.0 else (10 if t_torch >= 4.0 else reps_ours))
            b_torch = time_ms_batched(torch_fn, reps=reps_torch, warmup=4, iters=iters)
            b_ours = time_ms_batched(our_fn, reps=reps_ours, warmup=4, iters=iters)
            bw_gpu = wb / (b_ours * 1e-3) / 1e9
            tail = f"{bw_sync:8.1f} | {b_ours:7.3f} {bw_gpu:9.1f} {b_torch/b_ours:7.2f}x"
        else:
            tail = "       - |       -         -        -"
        print(
            f"{label:24s} {t_torch:9.3f} {t_ours:9.3f} {t_torch/t_ours:7.2f}x "
            f"{tf_torch:9.3f} {tf_ours:9.3f} {tail}"
        )

    # 1. Linear 4096x4096, M in {1,2,4,8,16,32,64,512,2048}
    W44 = torch.randn(4096, 4096, device="mps", dtype=dtype)
    for M in [1, 2, 4, 8, 16, 32, 64, 512, 2048]:
        x = torch.randn(M, 4096, device="mps", dtype=dtype)
        torch_fn = lambda x=x, W=W44: torch.nn.functional.linear(x, W)
        our_fn = (
            (lambda x=x, W=W44: proto.linear(x, W))
            if variant == "auto"
            else (lambda x=x, W=W44: proto.mm_variant(x, W.t(), variant=variant))
        )
        run_row(f"lin 4096x4096 M={M}", torch_fn, our_fn, M, 4096, 4096, big=(M >= 2048))
    del W44

    # 2. Linear 4096x11008 and 11008x4096, M in {1, 8, 16, 32, 64, 512}
    for (N, K, tag) in [(4096, 11008, "4096x11008"), (11008, 4096, "11008x4096")]:
        W = torch.randn(N, K, device="mps", dtype=dtype)
        for M in [1, 8, 16, 32, 64, 512]:
            x = torch.randn(M, K, device="mps", dtype=dtype)
            torch_fn = lambda x=x, W=W: torch.nn.functional.linear(x, W)
            our_fn = (
                (lambda x=x, W=W: proto.linear(x, W))
                if variant == "auto"
                else (lambda x=x, W=W: proto.mm_variant(x, W.t(), variant=variant))
            )
            run_row(f"lin {tag} M={M}", torch_fn, our_fn, M, N, K, big=(M >= 512))
        del W

    # 3. mm 2048^3 and 4096^3
    for S in [2048, 4096]:
        A = torch.randn(S, S, device="mps", dtype=dtype)
        B = torch.randn(S, S, device="mps", dtype=dtype)
        torch_fn = lambda A=A, B=B: torch.mm(A, B)
        our_fn = (
            (lambda A=A, B=B: proto.mm(A, B))
            if variant == "auto"
            else (lambda A=A, B=B: proto.mm_variant(A, B, variant=variant))
        )
        run_row(f"mm {S}^3", torch_fn, our_fn, S, S, S, big=True)
        del A, B


def warmup_gpu_clocks():
    """Bring laptop GPU out of low-power idle P-state before timing both torch & ours."""
    a = torch.randn(2048, 2048, device="mps", dtype=torch.float16)
    for _ in range(15):
        proto.mm(a, a)
    torch.mps.synchronize()
    del a


def run_fast_comparison(iters: int = 25):
    """Compare proto exact vs proto fast on fp16 across M=64..4096 (NT linear + NN mm)."""
    dtype = torch.float16
    print(f"\n=== Benchmark [fp16] Exact vs Fast (median of {iters} iters, sync-per-iter) ===")
    print(
        f"{'Op / Shape':24s} {'Exact ms':>9s} {'Fast ms':>9s} {'Fast/Ex':>8s} "
        f"{'Exact TF':>9s} {'Fast TF':>9s}"
    )
    print("-" * 74)

    def run_row(label, ex_fn, fa_fn, M, N, K, big=False):
        wup = 4 if big else 8
        t_ex = time_ms_sync(ex_fn, warmup=wup, iters=iters)
        t_fa = time_ms_sync(fa_fn, warmup=wup, iters=iters)
        flops = 2.0 * M * N * K
        tf_ex = flops / (t_ex * 1e-3) / 1e12
        tf_fa = flops / (t_fa * 1e-3) / 1e12
        print(
            f"{label:24s} {t_ex:9.3f} {t_fa:9.3f} {t_ex / t_fa:7.2f}x "
            f"{tf_ex:9.3f} {tf_fa:9.3f}"
        )

    W44 = torch.randn(4096, 4096, device="mps", dtype=dtype)
    for M in [64, 128, 256, 512, 2048]:
        x = torch.randn(M, 4096, device="mps", dtype=dtype)
        run_row(
            f"lin 4096x4096 M={M}",
            lambda x=x, W=W44: proto.linear(x, W, fast=False),
            lambda x=x, W=W44: proto.linear(x, W, fast=True),
            M, 4096, 4096, big=(M >= 512),
        )
    del W44
    torch.mps.empty_cache()

    for (N, K, tag) in [(4096, 11008, "4096x11008"), (11008, 4096, "11008x4096")]:
        W = torch.randn(N, K, device="mps", dtype=dtype)
        for M in [64, 128, 256, 512]:
            x = torch.randn(M, K, device="mps", dtype=dtype)
            run_row(
                f"lin {tag} M={M}",
                lambda x=x, W=W: proto.linear(x, W, fast=False),
                lambda x=x, W=W: proto.linear(x, W, fast=True),
                M, N, K, big=(M >= 512),
            )
        del W
        torch.mps.empty_cache()

    for S in [512, 1024, 2048, 4096]:
        A = torch.randn(S, S, device="mps", dtype=dtype)
        B = torch.randn(S, S, device="mps", dtype=dtype)
        run_row(
            f"mm {S}^3",
            lambda A=A, B=B: proto.mm(A, B, fast=False),
            lambda A=A, B=B: proto.mm(A, B, fast=True),
            S, S, S, big=(S >= 2048),
        )
        del A, B
        torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["fp16", "bf16", "both"], default="both")
    parser.add_argument("--variant", default="auto")
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--fast", action="store_true", help="Benchmark fp16 exact vs fast side-by-side")
    args = parser.parse_args()

    warmup_gpu_clocks()

    if args.fast:
        run_fast_comparison(iters=args.iters)
        return

    dtypes = (
        [torch.float16, torch.bfloat16]
        if args.dtype == "both"
        else [torch.float16 if args.dtype == "fp16" else torch.bfloat16]
    )
    for dt in dtypes:
        run_suite(dt, variant=args.variant, iters=args.iters)


if __name__ == "__main__":
    main()
