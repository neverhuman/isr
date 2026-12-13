set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

fmt:
    cargo fmt --all

check:
    bash scripts/ci-local.sh required

gates:
    bash scripts/ci-local.sh gates

reflex:
    bash ops/ci/reflex-fast.sh

replay:
    bash ops/ci/replay.sh

bench-duplex:
    cargo run --locked -p isr-cli -- bench-duplex

schema-export:
    cargo run -p isr-cli -- schema-export

test:
    cargo test --workspace

build:
    cargo build --release -p isr-cli -p isr-daemon
    npm run build

demo-build:
    ./ops/demo/build-local.sh

demo-speech preset="4b":
    ./ops/demo/speech-showcase.sh --preset "{{preset}}"

demo-inject:
    ./ops/demo/live-mcp-inject.sh

demo-audit:
    ./ops/demo/post-session-audit.sh

demo-wav:
    ./ops/demo/replay-wav-showcase.sh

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

# Keep a full, reproducible release-floor report independent of the PR summary.
audit:
    mkdir -p target/audit
    jankurai audit . --full --mode standard --fail-under 85 --json target/audit/repo-score.json --md target/audit/repo-score.md
