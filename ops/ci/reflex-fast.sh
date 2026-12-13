#!/usr/bin/env bash
# Model-free regression checks. Keep the hardware and complete release gates separate.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CARGO_INCREMENTAL=${CARGO_INCREMENTAL:-0}
export CARGO_PROFILE_DEV_DEBUG=${CARGO_PROFILE_DEV_DEBUG:-line-tables-only}
start=$SECONDS
# Put only ephemeral fixtures on the Linux RAM filesystem. Build artifacts stay in target/.
if [[ -d /dev/shm && -w /dev/shm ]]; then
    export TMPDIR=/dev/shm
fi
cargo test --locked --lib --test reflex --test schema_drift --test integration --test temporal_index \
    -p isr-tools -p isr-floor -p isr-memory -p isr-critic -p isr-dream -p isr-forge -p isr-state \
    -p isr-core -p isr-config -p isr-runtime -p isr-tape -- --nocapture
echo "Reflex proof completed in $((SECONDS-start))s"
