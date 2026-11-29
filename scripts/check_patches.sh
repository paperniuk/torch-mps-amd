#!/usr/bin/env bash
# Check that every patch series in patches/pytorch/v<version>/ applies cleanly, in order, on top
# of the matching upstream PyTorch tag. Uses a blob-less shallow fetch plus sparse checkout of only
# the files the patches touch, so it needs a few MB of network instead of a full PyTorch clone.
#
# Usage: ./scripts/check_patches.sh [version ...]   (default: every directory in patches/pytorch/)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="${PYTORCH_UPSTREAM:-https://github.com/pytorch/pytorch.git}"

if [[ $# -gt 0 ]]; then
  versions=("$@")
else
  versions=()
  for d in "${REPO_ROOT}"/patches/pytorch/v*/; do
    versions+=("$(basename "${d}" | sed 's/^v//')")
  done
fi

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
failed=0

for ver in "${versions[@]}"; do
  tag="v${ver}"
  pdir="${REPO_ROOT}/patches/pytorch/${tag}"
  patches=("${pdir}"/*.patch)
  if [[ ! -e "${patches[0]}" ]]; then
    echo "::error::no patches in ${pdir}"
    failed=1
    continue
  fi
  echo "==> ${tag}: ${#patches[@]} patches"

  # Existing files the series modifies (files created by a patch need no checkout).
  files="$(grep -h '^--- a/' "${patches[@]}" | sed 's|^--- a/||; s|[[:space:]].*$||' | sort -u)"

  repo="${work}/${tag}"
  git init -q "${repo}"
  git -C "${repo}" remote add origin "${UPSTREAM}"
  git -C "${repo}" fetch -q --depth 1 --filter=blob:none origin "refs/tags/${tag}:refs/tags/${tag}"
  sparse=()
  while IFS= read -r f; do sparse+=("/${f}"); done <<<"${files}"
  git -C "${repo}" sparse-checkout set --no-cone "${sparse[@]}"
  git -C "${repo}" checkout -q "${tag}"

  for p in "${patches[@]}"; do
    if git -C "${repo}" apply --whitespace=nowarn "${p}"; then
      echo "    ok   $(basename "${p}")"
    else
      echo "::error file=patches/pytorch/${tag}/$(basename "${p}")::does not apply on ${tag} after the preceding patches"
      failed=1
      break
    fi
  done
done

exit "${failed}"
