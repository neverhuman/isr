#!/usr/bin/env bash
# Synthetic fixtures only. Never consume personal tapes or model data in CI.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ -d /dev/shm && -w /dev/shm ]]; then
  export TMPDIR=/dev/shm
fi
cargo test --locked -p isr-mcp --lib --test operation -- --nocapture
cargo test --locked -p isr-runtime --test hub -- --nocapture
cargo test --locked -p isr-tools --test instant -- --nocapture
cargo test --locked -p isr-tools --lib ten_thousand -- --nocapture
cargo run --locked -p isr-cli -- bench-duplex
