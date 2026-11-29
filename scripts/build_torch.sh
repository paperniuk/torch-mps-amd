#!/usr/bin/env bash
set -euo pipefail

# Build a self-contained macOS 15.0+ x86_64 PyTorch wheel with AMD Metal 3 MPS patches.
#
# Usage:
#   ./scripts/build_torch.sh [--pytorch-dir ../pytorch] [--out-dir ./dist] \
#       [--python /path/to/python] [--version 2.15.0] [--deployment-target 15.0] \
#       [--apply-patches] [--clean]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTORCH_DIR="${REPO_ROOT}/../pytorch"
OUT_DIR="${REPO_ROOT}/dist"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
PYTORCH_VERSION="2.15.0"
DEPLOYMENT_TARGET="15.0"
APPLY_PATCHES=0
CLEAN_BUILD=0
MAX_JOBS="${MAX_JOBS:-$(sysctl -n hw.physicalcpu)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pytorch-dir) PYTORCH_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --version) PYTORCH_VERSION="$2"; shift 2 ;;
    --deployment-target) DEPLOYMENT_TARGET="$2"; shift 2 ;;
    --apply-patches) APPLY_PATCHES=1; shift ;;
    --clean) CLEAN_BUILD=1; shift ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

PYTORCH_DIR="$(cd "${PYTORCH_DIR}" && pwd)"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

PATCH_DIR="${REPO_ROOT}/patches/pytorch/v${PYTORCH_VERSION}"
if [[ "${APPLY_PATCHES}" -eq 1 ]]; then
  echo "==> Applying patch series from ${PATCH_DIR}"
  for patch in "${PATCH_DIR}"/*.patch; do
    echo "    applying $(basename "${patch}")"
    git -C "${PYTORCH_DIR}" apply --check "${patch}"
    git -C "${PYTORCH_DIR}" apply "${patch}"
  done
fi

if [[ "${CLEAN_BUILD}" -eq 1 ]]; then
  echo "==> Cleaning ${PYTORCH_DIR}/build"
  rm -rf "${PYTORCH_DIR}/build"
fi

LIBOMP_PREFIX="${LIBOMP_PREFIX:-$(brew --prefix libomp 2>/dev/null || echo /usr/local/opt/libomp)}"
if [[ ! -d "${LIBOMP_PREFIX}" ]]; then
  echo "ERROR: libomp not found at ${LIBOMP_PREFIX}. Install with: brew install libomp" >&2
  exit 1
fi

RAW_DIR="$(mktemp -d)"
trap 'rm -rf "${RAW_DIR}"' EXIT

echo "==> Building PyTorch ${PYTORCH_VERSION} (MACOSX_DEPLOYMENT_TARGET=${DEPLOYMENT_TARGET}, jobs=${MAX_JOBS})"
(
  cd "${PYTORCH_DIR}"
  export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
  export MACOSX_DEPLOYMENT_TARGET="${DEPLOYMENT_TARGET}"
  export CMAKE_OSX_DEPLOYMENT_TARGET="${DEPLOYMENT_TARGET}"
  export CMAKE_POLICY_VERSION_MINIMUM=3.5
  export PYTHON_EXECUTABLE="${PYTHON_BIN}"
  export PYTORCH_BUILD_VERSION="${PYTORCH_VERSION}"
  export PYTORCH_BUILD_NUMBER=1
  export CMAKE_BUILD_TYPE=Release
  export CMAKE_GENERATOR=Ninja
  export USE_MPS=1
  export USE_CUDA=0
  export USE_ROCM=0
  export USE_XPU=0
  export BUILD_TEST=0
  export USE_KINETO=0
  export MAX_JOBS="${MAX_JOBS}"
  export CMAKE_PREFIX_PATH="${LIBOMP_PREFIX}"

  "${PYTHON_BIN}" -m pip wheel --no-build-isolation --no-deps -w "${RAW_DIR}" .
)

RAW_WHEEL="$(find "${RAW_DIR}" -maxdepth 1 -name 'torch-*.whl' | head -n 1)"
if [[ -z "${RAW_WHEEL}" ]]; then
  echo "ERROR: No torch wheel produced in ${RAW_DIR}" >&2
  exit 1
fi

echo "==> Bundling external dylibs with delocate-wheel"
"${PYTHON_BIN}" -m delocate.cmd.delocate_wheel \
  --require-archs x86_64 \
  -w "${OUT_DIR}" \
  -v \
  "${RAW_WHEEL}"

FINAL_WHEEL="$(ls -t "${OUT_DIR}"/torch-"${PYTORCH_VERSION}"-*.whl | head -n 1)"
echo "==> Verifying external dependencies in ${FINAL_WHEEL}"
"${PYTHON_BIN}" -m delocate.cmd.delocate_listdeps --depending "${FINAL_WHEEL}"
echo "==> Done: ${FINAL_WHEEL}"
