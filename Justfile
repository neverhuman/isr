set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

fmt:
    cargo fmt --all

check:
    cargo fmt --all --check
    cargo clippy --workspace --all-targets -- -D warnings

test:
    cargo test --workspace

build:
    cargo build --release -p isr-cli

install-models:
    ./ops/install-models.sh

verify-pins:
    cargo run --release -p isr-cli -- verify-pins

smoke:
    cargo run --release -p isr-cli -- tui --no-audio --fast-backend mock --teacher-provider mock --smoke-render

doctor:
    cargo run --release -p isr-cli -- doctor

export-dataset out="./exports":
    cargo run --release -p isr-cli -- export-dataset --out "{{out}}"
