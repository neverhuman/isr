#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [ ! -d contracts/schemas ]; then
  echo "[ci:schema-drift] contracts/schemas not generated yet (skipping until Phase 1)"
  exit 0
fi

echo "[ci:schema-drift] verifying generated JSON Schemas and TypeScript bindings..."
cargo run -p isr-cli -- schema-export --check
