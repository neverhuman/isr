#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

test -f Cargo.lock || { echo "[ci:security] Cargo.lock is missing" >&2; exit 1; }

if [ -f package-lock.json ]; then
  if grep -nE '"resolved": "(http:|git|file:)' package-lock.json; then
    echo "[ci:security] package-lock.json resolves a dependency outside the HTTPS registry" >&2
    exit 1
  fi
fi

echo "[ci:security] lockfile trust checks passed"
