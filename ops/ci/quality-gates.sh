#!/usr/bin/env bash
# Canonical single-entry quality gate script shared identically by GitHub Actions CI,
# local developers, and ops/git-hooks/pre-push.
set -euo pipefail

# shellcheck source=ops/ci/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(isr_repo_root)"

isr_require_tool cargo
isr_require_tool node
isr_require_tool npm

bash ops/ci/hygiene.sh
bash ops/ci/lockfile-trust.sh
bash ops/ci/ts-check.sh
bash ops/ci/rust-check.sh
bash ops/ci/schema-drift.sh
