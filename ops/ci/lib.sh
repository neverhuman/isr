#!/usr/bin/env bash
# Shared CI helpers and pinned tool expectations sourced by ops/ci/*.sh lanes.
set -euo pipefail

export ISR_NODE_MIN_MAJOR="20"
export ISR_RUST_CHANNEL="stable"

isr_repo_root() {
  cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P
}

isr_require_tool() {
  local tool="$1"
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "[ci:lib] missing required tool: ${tool} (run bash scripts/ci-doctor.sh)" >&2
    exit 1
  fi
}

isr_assert_file() {
  local path="$1"
  if [ ! -f "${path}" ]; then
    echo "[ci:lib] required artifact missing: ${path}" >&2
    exit 1
  fi
}
