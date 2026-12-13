#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "[ci:schema-drift] verifying generated JSON Schemas and TypeScript bindings..."
cargo test --locked -p isr-config --test schema_drift
