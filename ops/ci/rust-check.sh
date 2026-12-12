#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "[ci:rust] checking formatting..."
cargo fmt --all --check

echo "[ci:rust] running clippy (-D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[ci:rust] running workspace tests..."
cargo test --workspace

echo "[ci:rust] running zero-audio automated TUI action & hook proof..."
cargo test -p isr-cli tui::action_tests -- --nocapture

echo "[ci:rust] verifying pins & headless smoke render..."
cargo run -p isr-cli -- verify-pins
cargo run -p isr-cli -- tui --no-audio --fast-backend mock --teacher-provider mock --smoke-render
