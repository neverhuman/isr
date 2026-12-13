#!/usr/bin/env bash
# Opt-in offline training transcription. No global installation or audio input.
# Usage: bash ops/install-training-asr.sh [--from-model /path/to/ggml-large-v3.bin]
set -euo pipefail
umask 077

die() {
  printf 'training-asr: %s\n' "$*" >&2
  exit 1
}

seed=
if [ "$#" -gt 0 ]; then
  [ "$#" -eq 2 ] && [ "$1" = --from-model ] || die "expected --from-model FILE or no arguments"
  seed=$2
  [ -f "$seed" ] || die "model file missing: $seed"
fi

# ggml-org/whisper.cpp v1.9.6 and the full multilingual large-v3 GGML model.
cli_rev=96ec4d9823e9d0211944172da35f9f29134af990
source_sha=4d46e659151f31535b3947e322a58b0c604d3cbe93dfb284294e989a19d25ad7
model_rev=5359861c739e955e79d9a303bcbc70fb988958b1
model_sha=64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2
model_bytes=3095033483
cache="${HOME:?HOME is required}/.cache/isr/training-asr"
cli="$cache/bin/whisper-cli"
volume=/Volumes/playground
if [ -n "${ISR_TRAINING_MODEL_DIR:-}" ]; then
  model_dir="$ISR_TRAINING_MODEL_DIR"
elif [ -d "$volume" ] && [ -w "$volume" ] && df -P "$volume" | grep -Eq ' /Volumes/playground$'; then
  model_dir="$volume/isr/training-asr"
else
  model_dir="$cache"
fi
model="$model_dir/ggml-large-v3.bin"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum < "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 < "$1" | awk '{print $1}'
  else
    die "need sha256sum or shasum"
  fi
}

download() {
  curl --disable --fail --show-error --location --proto '=https' --proto-redir '=https' \
    --connect-timeout 30 --retry 3 --output "$2" "$1"
}

verified_model() {
  [ -f "$1" ] && [ "$(wc -c < "$1")" -eq "$model_bytes" ] && [ "$(sha256 "$1")" = "$model_sha" ]
}

mkdir -p "$cache/bin" "$model_dir"
[ ! -d "$cli" ] && [ ! -d "$model" ] || die "installation target is a directory"
build=
staging=
cleanup() {
  if [ -n "$build" ]; then rm -rf "$build"; fi
  if [ -n "$staging" ]; then rm -rf "$staging"; fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM HUP

metal=OFF
if [ "$(uname -s)" = Darwin ]; then metal=ON; fi
flavor="$cli_rev $(uname -s) $(uname -m) metal=$metal"
if [ -x "$cli" ] && [ -f "$cli.receipt" ] && [ "$(cat "$cli.receipt")" = "$flavor $(sha256 "$cli")" ]; then
  echo "Reusing verified local whisper-cli"
else
  command -v cmake >/dev/null 2>&1 || die "install CMake and a native C++ toolchain first"
  build=$(mktemp -d "$cache/.whisper-build.XXXXXXXX")
  echo "Building whisper.cpp v1.9.6 at $cli_rev"
  download "https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/$cli_rev" "$build/source.tar.gz"
  [ "$(sha256 "$build/source.tar.gz")" = "$source_sha" ] || die "source archive SHA-256 mismatch"
  mkdir "$build/src"
  tar -xzf "$build/source.tar.gz" -C "$build/src" --strip-components=1
  cmake -S "$build/src" -B "$build/out" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_EXAMPLES=ON -DWHISPER_BUILD_TESTS=OFF \
    -DWHISPER_BUILD_SERVER=OFF -DWHISPER_BUILD_IS_DEV=OFF -DWHISPER_BUILD_COMMIT="$cli_rev" \
    -DWHISPER_CURL=OFF -DGGML_OPENMP=OFF -DGGML_METAL="$metal" -DGGML_METAL_EMBED_LIBRARY="$metal"
  cmake --build "$build/out" --config Release --parallel 4 --target whisper-cli
  binary="$build/out/bin/whisper-cli"
  "$binary" --version
  printf '%s %s\n' "$flavor" "$(sha256 "$binary")" > "$build/receipt"
  mv -f "$binary" "$cli"
  mv -f "$build/receipt" "$cli.receipt"
fi
printf 'CLI: %s\n' "$cli"

if ! verified_model "$model"; then
  # Stage on the destination volume. An interrupted transfer leaves the prior model intact.
  staging=$(mktemp -d "$model_dir/.whisper-model.XXXXXXXX")
  incoming="$staging/ggml-large-v3.bin"
  if [ -n "$seed" ]; then
    cp "$seed" "$incoming"
  else
    echo "Downloading Whisper large-v3 ($model_bytes bytes)"
    download "https://huggingface.co/ggerganov/whisper.cpp/resolve/$model_rev/ggml-large-v3.bin" "$incoming"
  fi
  verified_model "$incoming" || die "model size or SHA-256 mismatch"
  mv -f "$incoming" "$model"
fi
printf 'Verified model: %s\nSHA-256: %s\n' "$model" "$model_sha"
