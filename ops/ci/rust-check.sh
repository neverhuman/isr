#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "[ci:rust] checking formatting..."
cargo fmt --all --check

echo "[ci:rust] running clippy (-D warnings)..."
cargo clippy --locked --workspace --all-targets -- -D warnings

echo "[ci:rust] running workspace tests..."
# Keep disposable fixtures off slow virtual disks, as in reflex-fast.
# Cargo build products remain in this checkout's target directory.
if [[ -d /dev/shm && -w /dev/shm ]]; then
    TMPDIR=/dev/shm cargo test --locked --workspace
else
    cargo test --locked --workspace
fi

echo "[ci:rust] running zero-audio automated TUI action & hook proof..."
cargo test --locked -p isr-cli tui::action_tests -- --nocapture

echo "[ci:rust] verifying pins & headless smoke render..."
cargo run --locked -p isr-cli -- verify-pins
cargo run --locked -p isr-cli -- tui --no-audio --fast-backend mock --teacher-provider mock --smoke-render
