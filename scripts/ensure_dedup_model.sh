#!/usr/bin/env bash
# Back-compat wrapper; prefer scripts/ensure_model_assets.sh.
exec "$(cd "$(dirname "$0")" && pwd)/ensure_model_assets.sh"
