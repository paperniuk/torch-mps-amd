#!/usr/bin/env bash
set -uo pipefail

# Run upstream PyTorch MPS tests (test/test_mps.py + test/test_metal.py from a given tag)
# against a torch-mps-amd wheel on the local AMD GPU, one test class per pytest process
# (so a crash only loses one class). Produces JUnit XML per class, summary.txt and a
# sorted failures.txt usable as a baseline for scripts/compare_test_results.py.
#
# Usage:
#   ./scripts/run_upstream_tests.sh --wheel dist/torch-2.15.0-...whl --tag v2.15.0 \
#       [--pytorch-dir ../pytorch] [--venv /path/to/venv] [--out ./test-results/v2.15.0] \
#       [--classes "TestMPS TestSDPA"]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTORCH_DIR="${REPO_ROOT}/../pytorch"
WHEEL=""
TAG=""
VENV=""
OUT=""
ONLY_CLASSES=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel) WHEEL="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --pytorch-dir) PYTORCH_DIR="$2"; shift 2 ;;
    --venv) VENV="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --classes) ONLY_CLASSES="$2"; shift 2 ;;
    -h|--help) sed -n '3,14p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -n "${TAG}" ]] || { echo "--tag is required" >&2; exit 1; }
OUT="${OUT:-${REPO_ROOT}/test-results/${TAG}}"
mkdir -p "${OUT}/junit" "${OUT}/work/test"
OUT="$(cd "${OUT}" && pwd)"  # the class loop runs from ${WORK}/test, so paths must be absolute
VENV="${VENV:-${OUT}/.venv}"
WORK="${OUT}/work"
# Per-run cpp_extension cache: a run killed mid-build leaves a stale lock that makes every
# later load_inline() wait forever (TestBinaryIteratorConformance hung 7.5 h on one).
export TORCH_EXTENSIONS_DIR="${OUT}/torch_extensions"
rm -f "${TORCH_EXTENSIONS_DIR}"/*/lock

if [[ ! -x "${VENV}/bin/python" ]]; then
  uv venv -q -p 3.12 "${VENV}"
fi
if [[ -n "${WHEEL}" ]]; then
  VIRTUAL_ENV="${VENV}" uv pip install -q --reinstall-package torch "${WHEEL}" numpy
fi
VIRTUAL_ENV="${VENV}" uv pip install -q pytest expecttest hypothesis pytest-timeout pyyaml psutil
PY="${VENV}/bin/python"
"${PY}" -c "import torch; assert torch.backends.mps.is_available(), 'MPS not available'; print('torch', torch.__version__, torch.version.git_version)" \
  | tee "${OUT}/torch_version.txt"

# Tests and the Metal headers some tests embed, taken from the matching upstream tag.
git -C "${PYTORCH_DIR}" archive "${TAG}" test/test_mps.py test/test_metal.py c10/metal aten/src/ATen/native/mps/kernels \
  | tar -x -C "${WORK}"

cd "${WORK}/test"
CLASSES="${ONLY_CLASSES:-$(grep -oE '^class (Test[A-Za-z0-9_]+)\((TestCase|TestCaseMPS|NNTestCase)\)' test_mps.py | awk '{print $2}' | cut -d'(' -f1)}"
: > "${OUT}/summary.txt"
: > "${OUT}/crashes.txt"
for c in ${CLASSES}; do
  start=$(date +%s)
  deselect=()
  # A test that aborts the process (e.g. an MPS/Metal assertion) loses the whole class's JUnit
  # file. Find it from the verbose log (the last node id that never got an outcome), record it
  # in crashes.txt, deselect it and rerun the class, up to 8 times.
  for attempt in 1 2 3 4 5 6 7 8 9; do
    PYTHONUNBUFFERED=1 "${PY}" -m pytest test_mps.py -k "${c}" -v -p no:cacheprovider --timeout=600 \
      ${deselect[@]+"${deselect[@]}"} --junitxml="${OUT}/junit/${c}.xml" -o junit_family=xunit1 > "${OUT}/junit/${c}.log" 2>&1
    rc=$?
    [[ ${rc} -ge 128 && ${attempt} -lt 9 ]] || break
    crashed="$(grep -oE '^test_mps\.py::[A-Za-z0-9_]+::[^ ]+' "${OUT}/junit/${c}.log" | tail -1)"
    [[ -n "${crashed}" ]] || break
    printf '%s\trc=%s\n' "${crashed#test_mps.py::}" "${rc}" >> "${OUT}/crashes.txt"
    deselect+=(--deselect "${crashed}")
  done
  echo "${c} rc=${rc} $(( $(date +%s) - start ))s crashes=$(( ${#deselect[@]} / 2 )) $(tail -1 "${OUT}/junit/${c}.log")" >> "${OUT}/summary.txt"
done
if [[ -z "${ONLY_CLASSES}" ]]; then
  "${PY}" -m pytest test_metal.py -q -p no:cacheprovider --timeout=600 \
    --junitxml="${OUT}/junit/test_metal.xml" -o junit_family=xunit1 > "${OUT}/junit/test_metal.log" 2>&1
  echo "test_metal rc=$? $(tail -1 "${OUT}/junit/test_metal.log")" >> "${OUT}/summary.txt"
fi

"${PY}" "${SCRIPT_DIR}/compare_test_results.py" --results "${OUT}" --write-failures
echo "DONE" >> "${OUT}/summary.txt"
