#!/usr/bin/env bash
set -euo pipefail

# Build a self-contained macOS x86_64 TorchVision wheel against the local PyTorch build.
#
# Usage:
#   ./scripts/build_torchvision.sh [--vision-dir ../vision] [--out-dir ./dist] \
#       [--python /path/to/python] [--version 0.29.2] [--deployment-target 15.0]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VISION_DIR="${REPO_ROOT}/../vision"
OUT_DIR="${REPO_ROOT}/dist"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
VISION_VERSION="0.29.2"
DEPLOYMENT_TARGET="15.0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --vision-dir) VISION_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --version) VISION_VERSION="$2"; shift 2 ;;
    --deployment-target) DEPLOYMENT_TARGET="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,9p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

VISION_DIR="$(cd "${VISION_DIR}" && pwd)"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

RAW_DIR="$(mktemp -d)"
trap 'rm -rf "${RAW_DIR}"' EXIT

echo "==> Building TorchVision ${VISION_VERSION} (MACOSX_DEPLOYMENT_TARGET=${DEPLOYMENT_TARGET})"
(
  cd "${VISION_DIR}"
  export MACOSX_DEPLOYMENT_TARGET="${DEPLOYMENT_TARGET}"
  export BUILD_VERSION="${VISION_VERSION}"
  export FORCE_CUDA=0
  "${PYTHON_BIN}" -m pip wheel --no-build-isolation --no-deps -w "${RAW_DIR}" .
)

RAW_WHEEL="$(find "${RAW_DIR}" -maxdepth 1 -name 'torchvision-*.whl' | head -n 1)"
if [[ -z "${RAW_WHEEL}" ]]; then
  echo "ERROR: No torchvision wheel produced in ${RAW_DIR}" >&2
  exit 1
fi

echo "==> Bundling external dylibs (e.g. libpng/libjpeg) with delocate-wheel"
"${PYTHON_BIN}" -m delocate.cmd.delocate_wheel \
  --require-archs x86_64 \
  --exclude libc10.dylib \
  --exclude libtorch.dylib \
  --exclude libtorch_cpu.dylib \
  --exclude libtorch_python.dylib \
  --ignore-missing-dependencies \
  --no-sanitize-rpaths \
  -w "${OUT_DIR}" \
  -v \
  "${RAW_WHEEL}"

FINAL_WHEEL="$(ls -t "${OUT_DIR}"/torchvision-"${VISION_VERSION}"-*.whl | head -n 1)"
echo "==> Done: ${FINAL_WHEEL}"
