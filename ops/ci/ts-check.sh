#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [ ! -f package.json ]; then
  echo "[ci:ts] no package.json yet (skipping)"
  exit 0
fi

if [ -f package-lock.json ] && [ ! -d node_modules ]; then
  echo "[ci:ts] installing locked dependencies (--ignore-scripts)..."
  npm ci --ignore-scripts --no-audit --no-fund
fi

echo "[ci:ts] typecheck..."
npm run typecheck

echo "[ci:ts] lint..."
npm run lint

echo "[ci:ts] unit & contract tests..."
npm test
