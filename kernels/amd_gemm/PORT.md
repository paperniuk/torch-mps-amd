# Port patches 11-14 from 2.13.0 to another PyTorch version (task for the implementer)

Placeholders: `<V>` = target version (e.g. 2.14.1). Paths below are relative to
`<repo>` unless absolute.

## Starting state (prepared by the reviewer, do not redo)
- `<workspace>/pytorch` is checked out at tag `v<V>` with submodules synced and
  `patches/pytorch/v<V>/*.patch` already applied (uncommitted). The 2.13 tree is in `git stash` - never touch the
  stash, never git commit/stash/checkout/reset/clean in that repo.
- Snapshot of the touched dirs before your work: `kernels/amd_gemm/port-<V>/pre11/` (do not modify).

## Source of truth
`patches/pytorch/v2.13.0/11-amd-tiled-transpose-copy.patch`, `12-mm-bmm-out-alias.patch`,
`13-amd-half-gemm-kernels.patch`, `14-amd-half-gemm-fast-mode.patch` (2.13 versions, fully verified there).
Behaviour must be identical on <V>: same kernels, same dispatch rules, same env var `PYTORCH_MPS_AMD_GEMM=0`,
same opt-in flags `torch.backends.cuda.matmul.allow_fp16_accumulation` / `torch.backends.mps.matmul.allow_fp16_accumulation`.
Adapt only what the newer upstream code requires (moved functions, renamed helpers, changed signatures,
different kernel library loading). If upstream <V> already contains an equivalent fix for 11 or 12, say so and skip it.

## Steps
1. For each patch N in 11, 12, 13, 14, in order: before editing, copy every file you will touch (that is not
   already snapshotted for this step) to `kernels/amd_gemm/port-<V>/pre<N>/<repo path>`; port the change; write
   `patches/pytorch/v<V>/<N>-<same name as 2.13>.patch` = diff from the pre<N> state to the tree after step N
   (`a/` `b/` headers like the existing patches; new files as `--- /dev/null`).
2. Build: `cd <repo> && MAX_JOBS=5 PYTHON_BIN=<workspace>/.venv/bin/python ./scripts/build_torch.sh --pytorch-dir ../pytorch --out-dir ./dist/candidates/v<V>-p14 --version <V> --deployment-target <T>`
   where `<T>` = 14.0 for 2.14.1, 15.0 for 2.15.0. No clean flag. Foreground, long timeout (a near-full rebuild,
   1-2 h). Fix compile errors (in your ported code only) and rebuild until it builds.
3. Venv `test-results/v<V>-p14/.venv` from `<workspace>/.venv/bin/python -m venv`;
   install the new wheel plus the same packages as `test-results/v2.13.0-p14/.venv` minus torch (pip freeze there),
   and the matching torchvision wheel from `dist/v<V>/` (or `dist/` for 2.15.0) with `--no-deps`.
4. Verify with that venv, ONE process at a time, saving outputs to `test-results/v<V>-p14/`:
   `scripts/test_amd_half_gemm.py` (also with `PYTORCH_MPS_AMD_GEMM=0`), `scripts/test_amd_transpose_copy.py`,
   `scripts/verify_mps_amd.py --keep-going`, `kernels/amd_gemm/test_integrated.py` and
   `kernels/amd_gemm/test_integrated.py --fast`, a torchvision smoke test (import, `torchvision.ops.nms`,
   `resnet18(weights=None).to('mps')` forward in fp32 and fp16), and `kernels/amd_gemm/bench_integrated.py`
   comparing `test-results/v2.13.0-p14/.venv` vs the new venv (both default mode, plus the new venv with fast mode).
   Every test must pass exactly as on 2.13 (same counts or a clear explanation if upstream changed something).
5. Check each new patch applies: on a copy of `pre11/`, apply `patches/pytorch/v<V>/11..14` in order with
   `patch -p1` and compare byte-for-byte with the tree.
6. Write `kernels/amd_gemm/port-<V>/REPORT.md`: what had to be adapted per patch and why, build status, every
   test result with counts, bench table (2.13-p14 vs <V>-p14 default/fast), open problems.

## Rules
- Do NOT run `scripts/run_upstream_tests.sh` (the reviewer does). One heavy process at a time.
- Do not modify files outside: the pytorch tree files you port, `patches/pytorch/v<V>/`, `kernels/amd_gemm/port-<V>/`,
  `dist/candidates/v<V>-p14/`, `test-results/v<V>-p14/`.
- Never loosen a test gate; never edit the test scripts to make something pass. Report failures honestly.
