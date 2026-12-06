#!/usr/bin/env bash
# Canonical local CI runner with full GitHub Actions / forge parity (HLT-042 / HLT-048).
# Usage: bash scripts/ci-local.sh {required|fast|security|audit|gates}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

lane="${1:-required}"

case "$lane" in
  required)
    bash ops/ci/hygiene.sh
    bash ops/ci/ts-check.sh
    bash ops/ci/rust-check.sh
    bash ops/ci/schema-drift.sh
    ;;
  fast)
    cargo fmt --all --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace
    if [ -f package.json ]; then
      npm run typecheck
      npm test
    fi
    ;;
  security)
    bash ops/ci/lockfile-trust.sh
    bash ops/ci/hygiene.sh
    ;;
  audit)
    bash ops/ci/lockfile-trust.sh
    if [ -f package-lock.json ]; then
      npm audit --audit-level=high
    fi
    ;;
  gates)
    bash ops/ci/hygiene.sh
    bash ops/ci/lockfile-trust.sh
    bash ops/ci/ts-check.sh
    bash ops/ci/rust-check.sh
    bash ops/ci/schema-drift.sh
    ;;
  *)
    echo "usage: $0 {required|fast|security|audit|gates}" >&2
    exit 2
    ;;
esac
