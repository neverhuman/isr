#!/usr/bin/env bash
# Verify local workstation toolchain parity with GitHub Actions CI.
set -euo pipefail

# shellcheck source=ops/ci/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../ops/ci/lib.sh"
cd "$(isr_repo_root)"

echo "=== ISR CI Doctor ==="
for tool in bash git cargo rustc rustfmt node npm; do
  if command -v "${tool}" >/dev/null 2>&1; then
    ver="$("${tool}" --version 2>&1 | head -n 1)"
    echo "[OK]   ${tool}: ${ver}"
  else
    echo "[MISS] ${tool}: not found on PATH" >&2
    exit 1
  fi
done

if cargo clippy --version >/dev/null 2>&1; then
  echo "[OK]   clippy: $(cargo clippy --version)"
else
  echo "[MISS] clippy: install via rustup component add clippy" >&2
  exit 1
fi

hooks_path="$(git config --get core.hooksPath 2>/dev/null || true)"
if [ "${hooks_path}" = "ops/git-hooks" ]; then
  echo "[OK]   git hooksPath: ${hooks_path}"
else
  echo "[INFO] Enable pre-push gate with: git config core.hooksPath ops/git-hooks"
fi
