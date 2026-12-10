#!/usr/bin/env bash
# Download & verify the pinned JSR/Isosyll (v5.2.0) and XSR (v5.0.0 48 kHz) INT8 model bundles.
# Pass --force (or ISR_FORCE_INSTALL=1) to re-download / upgrade an existing bundle.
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
JSR_TAG="${JSR_TAG:-v5.2.0}"
XSR_REPO="${XSR_REPO:-neverhuman/xsr}"
XSR_TAG="${XSR_TAG:-v5.0.0}"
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

echo "[isr-install] 1/2 Installing JSR/Isosyll INT8 ASR model (${JSR_REPO} @ ${JSR_TAG})..."
if [ -f "${JSR_DIR}/arch.json" ]; then
  echo "[isr-install] JSR model already present at ${JSR_DIR} (skipping download)"
else
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "https://github.com/${JSR_REPO}/releases/download/${JSR_TAG}/install.sh" | sh
  else
    echo "[isr-install] Install curl to run JSR's signed installer, or set ISOSYLL_MODEL" >&2
    exit 1
  fi
fi

echo "[isr-install] 2/2 Installing XSR INT8 TTS bundle (${XSR_REPO} @ ${XSR_TAG})..."
if [ -f "${XSR_DIR}/MANIFEST.json" ] && [ "${FORCE_INSTALL}" != "1" ]; then
  if ! grep -q '"xsr\.bundle/v[56]"' "${XSR_DIR}/MANIFEST.json" 2>/dev/null; then
    echo "[isr-install] WARN: existing XSR bundle at ${XSR_DIR} looks older than v5/v6 — re-run with --force to upgrade to ${XSR_TAG}"
  else
    echo "[isr-install] XSR model already present at ${XSR_DIR} (skipping download)"
  fi
else
  TMPDIR_DL="$(mktemp -d)"
  trap 'rm -rf "${TMPDIR_DL}"' EXIT
  BUNDLE="${XSR_BUNDLE_ASSET}"
  _download "${XSR_REPO}" "${XSR_TAG}" "${BUNDLE}" "${TMPDIR_DL}/${BUNDLE}"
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
