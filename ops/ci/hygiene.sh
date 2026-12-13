#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "[ci:hygiene] checking shell script syntax..."
for shfile in scripts/*.sh ops/ci/*.sh ops/demo/*.sh ops/*.sh; do
  [ -f "$shfile" ] || continue
  bash -n "$shfile"
done

echo "[ci:hygiene] checking for forbidden dead markers (HLT-001)..."
if grep -rnE '\b(TODO|FIXME|XXX|HACK)\b' crates/ packages/ 2>/dev/null; then
  echo "[ci:hygiene] found forbidden dead marker in active source" >&2
  exit 1
fi

echo "[ci:hygiene] checking database layer encapsulation (HLT-006)..."
if grep -rn 'rusqlite' crates/ --exclude-dir=isr-tape 2>/dev/null; then
  echo "[ci:hygiene] rusqlite import detected outside crates/isr-tape" >&2
  exit 1
fi

echo "[ci:hygiene] checking secret-in-URL patterns (D8 / HLT-010)..."
if grep -rnE '\?key=' crates/ packages/ --exclude='*test*' 2>/dev/null | grep -v 'assert!(!url.contains("?key="))'; then
  echo "[ci:hygiene] potential API key passed via URL query string" >&2
  exit 1
fi

echo "[ci:hygiene] hygiene checks passed"

if grep -En 'defaultRuns\(|admiralty://inbox|admiralty_task_context|jeryu_workflow_status' packages/mcp-*/src/index.ts; then
  echo "Unobserved fleet status is forbidden" >&2
  exit 1
fi
