"""Integrated benchmark comparing p12 venv vs p13 venv on the bench_proto.py matrix.

Runs p12 and p13 sequentially in separate subprocesses (never in parallel on the GPU)
using torch.nn.functional.linear and torch.mm directly, saving both raw outputs and a
side-by-side comparison table.
"""

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch

# Bench-only convenience: torch itself reads torch.backends.cuda.matmul.allow_fp16_accumulation.
if os.environ.get("PYTORCH_MPS_AMD_GEMM_FAST") == "1":
    torch.backends.cuda.matmul.allow_fp16_accumulation = True


def time_ms_sync(fn, warmup: int = 8, iters: int = 25) -> float:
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


def warmup_gpu_clocks():
    a = torch.randn(2048, 2048, device="mps", dtype=torch.float16)
    for _ in range(15):
        torch.mm(a, a)
    torch.mps.synchronize()
    del a


def run_worker(dtype_arg: str, iters: int, json_out: str):
    warmup_gpu_clocks()
    dtypes = (
        [torch.float16, torch.bfloat16]
        if dtype_arg == "both"
        else [torch.float16 if dtype_arg == "fp16" else torch.bfloat16]
    )
    results = {"torch_version": torch.__version__, "iters": iters, "rows": []}

    for dtype in dtypes:
        dt_name = "fp16" if dtype == torch.float16 else "bf16"
        print(f"\n=== Integrated Benchmark [{dt_name}] (median of {iters} iters) ===", flush=True)
        print(
            f"{'Op / Shape':24s} {'Sync ms':>9s} {'Sync TF':>9s} {'W GB/s':>8s} | {'GPU ms':>7s} {'GPU GB/s':>9s}",
            flush=True,
        )
        print("-" * 74, flush=True)

        def run_row(label, fn, M, N, K, big=False):
            wup = 4 if big else 8
            t_sync = time_ms_sync(fn, warmup=wup, iters=iters)
            flops = 2.0 * M * N * K
            tf_sync = flops / (t_sync * 1e-3) / 1e12
            wb = N * K * 2.0
            gpu_ms = None
            gpu_gbps = None
            bw_sync = None
            if M <= 64:
                bw_sync = wb / (t_sync * 1e-3) / 1e9
                reps = 20 if M <= 16 else (12 if M <= 32 else 8)
                if t_sync >= 10.0:
                    reps = min(reps, 5)
                elif t_sync >= 4.0:
                    reps = min(reps, 10)
                gpu_ms = time_ms_batched(fn, reps=reps, warmup=4, iters=iters)
                gpu_gbps = wb / (gpu_ms * 1e-3) / 1e9
                tail = f"{bw_sync:8.1f} | {gpu_ms:7.3f} {gpu_gbps:9.1f}"
            else:
                tail = "       - |       -         -"
            print(f"{label:24s} {t_sync:9.3f} {tf_sync:9.3f} {tail}", flush=True)
            results["rows"].append(
                {
                    "dtype": dt_name,
                    "label": label,
                    "M": M,
                    "N": N,
                    "K": K,
                    "sync_ms": t_sync,
                    "sync_tf": tf_sync,
                    "bw_sync": bw_sync,
                    "gpu_ms": gpu_ms,
                    "gpu_gbps": gpu_gbps,
                }
            )

        W44 = torch.randn(4096, 4096, device="mps", dtype=dtype)
        for M in [1, 2, 4, 8, 16, 32, 64, 512, 2048]:
            x = torch.randn(M, 4096, device="mps", dtype=dtype)
            run_row(
                f"lin 4096x4096 M={M}",
                lambda x=x, W=W44: torch.nn.functional.linear(x, W),
                M, 4096, 4096, big=(M >= 2048),
            )
        del W44
        torch.mps.empty_cache()

        for N, K, tag in [(4096, 11008, "4096x11008"), (11008, 4096, "11008x4096")]:
            W = torch.randn(N, K, device="mps", dtype=dtype)
            for M in [1, 8, 16, 32, 64, 512]:
                x = torch.randn(M, K, device="mps", dtype=dtype)
                run_row(
                    f"lin {tag} M={M}",
                    lambda x=x, W=W: torch.nn.functional.linear(x, W),
                    M, N, K, big=(M >= 512),
                )
            del W
            torch.mps.empty_cache()

        for S in [2048, 4096]:
            A = torch.randn(S, S, device="mps", dtype=dtype)
            B = torch.randn(S, S, device="mps", dtype=dtype)
            run_row(f"mm {S}^3", lambda A=A, B=B: torch.mm(A, B), S, S, S, big=True)
            del A, B
            torch.mps.empty_cache()

    if json_out:
        Path(json_out).write_text(json.dumps(results, indent=2))


def format_comparison(base: dict, target: dict, base_tag: str = "p12", target_tag: str = "p13") -> str:
    lines = []
    map_base = {(r["dtype"], r["label"]): r for r in base["rows"]}
    for dt_name in ("fp16", "bf16"):
        rows_t = [r for r in target["rows"] if r["dtype"] == dt_name]
        if not rows_t:
            continue
        lines.append(
            f"\n=== Integrated Benchmark [{dt_name}] {base_tag} vs {target_tag} (median of {target['iters']} iters) ==="
        )
        lines.append(
            f"{'Op / Shape':24s} {base_tag + ' ms':>9s} {target_tag + ' ms':>9s} {'SyncSpd':>8s} "
            f"{base_tag + ' TF':>8s} {target_tag + ' TF':>8s} | "
            f"{base_tag + ' GPU':>9s} {target_tag + ' GPU':>9s} {target_tag + ' GB/s':>10s} {'GPUSpd':>7s}"
        )
        lines.append("-" * 116)
        for rt in rows_t:
            rb = map_base[(dt_name, rt["label"])]
            spd_sync = rb["sync_ms"] / rt["sync_ms"]
            if rt["gpu_ms"] is not None and rb["gpu_ms"] is not None:
                spd_gpu = rb["gpu_ms"] / rt["gpu_ms"]
                tail = f"{rb['gpu_ms']:9.3f} {rt['gpu_ms']:9.3f} {rt['gpu_gbps']:10.1f} {spd_gpu:6.2f}x"
            else:
                tail = "        -         -          -       -"
            lines.append(
                f"{rt['label']:24s} {rb['sync_ms']:9.3f} {rt['sync_ms']:9.3f} {spd_sync:7.2f}x "
                f"{rb['sync_tf']:8.3f} {rt['sync_tf']:8.3f} | {tail}"
            )
    return "\n".join(lines) + "\n"


def _parse_env_list(pairs: list[str]) -> dict[str, str]:
    env = os.environ.copy()
    for item in pairs:
        if "=" in item:
            k, v = item.split("=", 1)
            env[k] = v
        else:
            env.pop(item, None)
    return env


def main():
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--dtype", choices=["fp16", "bf16", "both"], default="both")
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--base-tag", default="p12")
    ap.add_argument("--target-tag", default="p13")
    ap.add_argument(
        "--p12-python",
        "--base-python",
        dest="base_python",
        default=str(repo_root / "test-results/v2.13.0-p12/.venv/bin/python"),
    )
    ap.add_argument(
        "--p13-python",
        "--target-python",
        dest="target_python",
        default=str(repo_root / "test-results/v2.13.0-p13/.venv/bin/python"),
    )
    ap.add_argument("--base-env", action="append", default=[], help="KEY=VAL env override for base worker")
    ap.add_argument("--target-env", action="append", default=[], help="KEY=VAL env override for target worker")
    ap.add_argument(
        "--out-dir",
        default=str(repo_root / "test-results/v2.13.0-p13"),
    )
    args = ap.parse_args()

    if args.worker:
        run_worker(args.dtype, args.iters, args.json_out)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b_tag = args.base_tag
    t_tag = args.target_tag
    b_json = out_dir / f"bench_{b_tag}.json"
    t_json = out_dir / f"bench_{t_tag}.json"
    b_txt = out_dir / f"bench_{b_tag}.txt"
    t_txt = out_dir / f"bench_{t_tag}.txt"
    cmp_txt = out_dir / f"bench_{b_tag}_vs_{t_tag}.txt"

    # Run strictly sequentially (one GPU process at a time)
    for tag, pybin, env_pairs, jpath, tpath in (
        (b_tag, args.base_python, args.base_env, b_json, b_txt),
        (t_tag, args.target_python, args.target_env, t_json, t_txt),
    ):
        print(f"==> Running {tag} benchmark worker ({pybin}) env={env_pairs}...", flush=True)
        proc = subprocess.run(
            [pybin, __file__, "--worker", "--dtype", args.dtype, "--iters", str(args.iters), "--json-out", str(jpath)],
            env=_parse_env_list(env_pairs),
            capture_output=True,
            text=True,
            check=True,
        )
        tpath.write_text(proc.stdout)
        print(proc.stdout, flush=True)

    b_data = json.loads(b_json.read_text())
    t_data = json.loads(t_json.read_text())
    table = format_comparison(b_data, t_data, base_tag=b_tag, target_tag=t_tag)
    cmp_txt.write_text(table)
    print(table, flush=True)


if __name__ == "__main__":
    main()
