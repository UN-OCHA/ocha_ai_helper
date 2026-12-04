#!/usr/bin/env bash
# Ensure Model2Vec release tarballs exist under artifacts/ and match the
# SHA256 pins in docker/model-assets.env (overridable via local/.env).
#
# MODEL_ASSETS_SOURCE:
#   local  (default) — use artifacts/*.tar.gz when present and SHA matches;
#                      otherwise download from *_URL
#   github           — always download from *_URL (overwrite local tarballs)
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
ARTIFACTS="$root/artifacts"

if [[ -f "$root/docker/model-assets.env" ]]; then
  # shellcheck disable=SC1091
  source "$root/docker/model-assets.env"
fi
if [[ -f "$root/local/.env" ]]; then
  # shellcheck disable=SC1091
  source "$root/local/.env"
fi

MODEL_ASSETS_SOURCE="${MODEL_ASSETS_SOURCE:-local}"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

ensure_asset() {
  local name="$1" url="$2" expected="$3" how="$4"
  local tarball="$ARTIFACTS/${name}.tar.gz"

  if [[ -z "$expected" ]]; then
    echo "${name}: SHA256 pin is empty (see docker/model-assets.env)." >&2
    exit 1
  fi

  mkdir -p "$ARTIFACTS"

  if [[ "$MODEL_ASSETS_SOURCE" != "github" && -f "$tarball" ]]; then
    local got
    got="$(sha256_of "$tarball")"
    if [[ "$got" != "$expected" ]]; then
      echo "SHA256 mismatch for $tarball" >&2
      echo "  expected: $expected" >&2
      echo "  got:      $got" >&2
      exit 1
    fi
    echo "Using existing $tarball"
    return 0
  fi

  if [[ -z "$url" ]]; then
    echo "Missing $tarball and download URL is empty." >&2
    echo "Run: $how" >&2
    echo "Or set the corresponding *_URL / MODEL_ASSETS_SOURCE=github." >&2
    exit 1
  fi

  echo "Downloading $url …"
  curl -fsSL -o "$tarball" "$url"
  local got
  got="$(sha256_of "$tarball")"
  if [[ "$got" != "$expected" ]]; then
    echo "SHA256 mismatch for downloaded $tarball" >&2
    echo "  expected: $expected" >&2
    echo "  got:      $got" >&2
    rm -f "$tarball"
    exit 1
  fi
  echo "Fetched $tarball"
}

ensure_asset \
  "potion-multilingual-128M-int8" \
  "${DEDUP_MODEL_URL:-}" \
  "${DEDUP_MODEL_SHA256:-}" \
  "python scripts/quantize_potion_int8.py"

ensure_asset \
  "blink-multilingual-64M-int8" \
  "${CONTENT_FORMAT_ENCODER_URL:-}" \
  "${CONTENT_FORMAT_ENCODER_SHA256:-}" \
  "python scripts/package_blink_int8.py"
