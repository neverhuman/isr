#!/usr/bin/env bash
# Download & verify the pinned JSR/Isosyll (v6.2.0) and XSR (v6.1.0 "Kestrel" 48 kHz) INT8 model bundles.
# Pass --force (or ISR_FORCE_INSTALL=1) to re-download / upgrade existing bundles.
# Installs into:
#   ~/.local/share/isosyll/model
#   ~/.local/share/xsr/model
set -euo pipefail

FORCE_INSTALL="${ISR_FORCE_INSTALL:-0}"
for arg in "$@"; do
  if [ "${arg}" = "--force" ] || [ "${arg}" = "-f" ]; then
    FORCE_INSTALL=1
  fi
done

JSR_REPO="${JSR_REPO:-neverhuman/jsr}"
JSR_TAG="${JSR_TAG:-v6.2.0}"
XSR_REPO="${XSR_REPO:-neverhuman/xsr}"
XSR_TAG="${XSR_TAG:-v6.1.0}"
XSR_BUNDLE_ASSET="${XSR_BUNDLE_ASSET:-xsr-${XSR_TAG}-jenny-48k.tar.gz}"

JSR_DIR="${ISOSYLL_MODEL:-${HOME}/.local/share/isosyll/model}"
XSR_DIR="${XSR_MODEL:-${HOME}/.local/share/xsr/model}"

_download() {
  local repo="$1" tag="$2" asset="$3" dst="$4"
  local url="https://github.com/${repo}/releases/download/${tag}/${asset}"
  if command -v curl >/dev/null 2>&1; then
    if curl -fsSL --retry 3 -o "${dst}" "${url}"; then
      return 0
    fi
  fi
  if command -v gh >/dev/null 2>&1; then
    gh release download "${tag}" -R "${repo}" -p "${asset}" -O "${dst}" --clobber
    return 0
  fi
  echo "[isr-install] ERROR: failed to download ${url} (install curl or gh)" >&2
  return 1
}

_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "[isr-install] ERROR: sha256sum or shasum is required to verify release checksums" >&2
    return 1
  fi
}

echo "[isr-install] 1/2 Installing JSR/Isosyll INT8 ASR model (${JSR_REPO} @ ${JSR_TAG})..."
if [ -f "${JSR_DIR}/arch.json" ] && [ "${FORCE_INSTALL}" != "1" ]; then
  if [ ! -f "${JSR_DIR}/lm/live-content-fit.json" ]; then
    echo "[isr-install] WARN: existing JSR bundle at ${JSR_DIR} is missing lm/live-content-fit.json (older than ${JSR_TAG}) — re-run with --force to upgrade"
  else
    echo "[isr-install] JSR model already present at ${JSR_DIR} (skipping download)"
  fi
else
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "https://github.com/${JSR_REPO}/releases/download/${JSR_TAG}/install.sh" | sh -s -- --version "${JSR_TAG}"
  else
    echo "[isr-install] Install curl to run JSR's signed installer, or set ISOSYLL_MODEL" >&2
    exit 1
  fi
fi

echo "[isr-install] 2/2 Installing XSR INT8 TTS bundle (${XSR_REPO} @ ${XSR_TAG})..."
if [ -f "${XSR_DIR}/MANIFEST.json" ] && [ "${FORCE_INSTALL}" != "1" ]; then
  if grep -qE '"stft_sub_hops"[[:space:]]*:[[:space:]]*[2-9]' "${XSR_DIR}/arch.json" 2>/dev/null \
    || { [ -f "${XSR_DIR}/hsi_v6_receipt.json" ] && grep -q '"wise_a05_int8"' "${XSR_DIR}/provenance.json" 2>/dev/null; }; then
    echo "[isr-install] XSR model already present at ${XSR_DIR} (skipping download)"
  else
    echo "[isr-install] WARN: existing XSR bundle at ${XSR_DIR} looks older than ${XSR_TAG} Kestrel — re-run with --force to upgrade"
  fi
else
  TMPDIR_DL="$(mktemp -d)"
  trap 'rm -rf "${TMPDIR_DL:-}"' EXIT
  BUNDLE="${XSR_BUNDLE_ASSET}"
  _download "${XSR_REPO}" "${XSR_TAG}" "SHA256SUMS.txt" "${TMPDIR_DL}/SHA256SUMS.txt"
  _download "${XSR_REPO}" "${XSR_TAG}" "${BUNDLE}" "${TMPDIR_DL}/${BUNDLE}"
  EXPECTED_SHA="$(awk -v f="${BUNDLE}" '$2 == f || $2 == "*"f {print $1}' "${TMPDIR_DL}/SHA256SUMS.txt")"
  if [ -z "${EXPECTED_SHA}" ]; then
    echo "[isr-install] ERROR: ${BUNDLE} not listed in ${XSR_REPO}@${XSR_TAG} SHA256SUMS.txt" >&2
    exit 1
  fi
  ACTUAL_SHA="$(_sha256 "${TMPDIR_DL}/${BUNDLE}")"
  if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
    echo "[isr-install] ERROR: SHA-256 mismatch for ${BUNDLE} (expected ${EXPECTED_SHA}, got ${ACTUAL_SHA})" >&2
    exit 1
  fi
  echo "[isr-install] Verified SHA-256 for ${BUNDLE} (${ACTUAL_SHA})"
  mkdir -p "$(dirname "${XSR_DIR}")"
  rm -rf "${XSR_DIR}.next"
  mkdir -p "${XSR_DIR}.next"
  tar -xzf "${TMPDIR_DL}/${BUNDLE}" -C "${XSR_DIR}.next"
  if [ ! -f "${XSR_DIR}.next/MANIFEST.json" ]; then
    inner="$(find "${XSR_DIR}.next" -maxdepth 2 -name MANIFEST.json -print -quit || true)"
    if [ -n "${inner}" ]; then
      mv "$(dirname "${inner}")"/* "${XSR_DIR}.next/"
    fi
  fi
  rm -rf "${XSR_DIR}"
  mv "${XSR_DIR}.next" "${XSR_DIR}"
  echo "[isr-install] Installed XSR INT8 bundle -> ${XSR_DIR}"
fi

echo ""
echo "[isr-install] Done! Verify pins & bundles with:"
echo "  cargo run --release -p isr-cli -- verify-pins"
