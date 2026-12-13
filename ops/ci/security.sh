#!/usr/bin/env bash
# Dedicated security & supply-chain CI lane: secret scanning, lockfile trust,
# workflow SHA-pin verification, and dependency audit.
set -euo pipefail

# shellcheck source=ops/ci/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(isr_repo_root)"

echo "[ci:security] running lockfile trust and hygiene checks..."
bash ops/ci/lockfile-trust.sh
bash ops/ci/hygiene.sh

echo "[ci:security] verifying GitHub Actions are SHA-pinned..."
if grep -rhE '^[[:space:]]*(-[[:space:]]+)?uses:[[:space:]]+' .github/workflows/ .github/actions/ |
  grep -Ev 'uses:[[:space:]]+(\./[^[:space:]]+|[^@[:space:]]+@[[:xdigit:]]{40})([[:space:]]|$)'; then
  echo "[ci:security] mutable GitHub Action reference detected; pin to full 40-char SHA" >&2
  exit 1
fi

echo "[ci:security] scanning tracked source for hardcoded secret tokens..."
if grep -rnE '(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})' crates/ packages/ scripts/ ops/ 2>/dev/null; then
  echo "[ci:security] potential secret literal detected in repository source" >&2
  exit 1
fi

if [ -f package-lock.json ] && command -v npm >/dev/null 2>&1; then
  echo "[ci:security] checking npm production advisory posture..."
  npm audit --omit=dev --audit-level=high || true
fi

echo "[ci:security] security & supply-chain checks passed"
