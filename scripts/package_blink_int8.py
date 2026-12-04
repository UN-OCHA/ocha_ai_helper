#!/usr/bin/env python3
"""
Package the official Minish blink-multilingual-64M-int8 Hub snapshot as a
tarball for a GitHub Release asset (same pattern as potion int8).

No re-quantization: files are copied as published by Minish Lab.

Usage (from repo root):

  python scripts/package_blink_int8.py
  python scripts/package_blink_int8.py --source /path/to/local/blink
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_SOURCE = "minishlab/blink-multilingual-64M-int8"
# Must match html/models/content_format/meta.json title_encoder.revision.
DEFAULT_REVISION = "be9afd08023ccaee679d5a8039c05dc16e3c6d38"
ASSET_NAME = "blink-multilingual-64M-int8"

# Only ship what model2vec needs to load (skip Hub extras).
INCLUDE_NAMES = {
    "model.safetensors",
    "tokenizer.json",
    "config.json",
    "modules.json",
    "README.md",
}


def package(out_dir: Path, model_dir: Path) -> tuple[Path, str]:
    tarball = out_dir / f"{ASSET_NAME}.tar.gz"
    if tarball.exists():
        tarball.unlink()
    with tarfile.open(tarball, "w:gz") as tar:
        for path in sorted(model_dir.iterdir()):
            if path.name in INCLUDE_NAMES and path.is_file():
                tar.add(path, arcname=path.name)
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    (out_dir / f"{ASSET_NAME}.sha256").write_text(f"{digest}  {tarball.name}\n")
    return tarball, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Hub id or local path")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Hub revision")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    model_dir = out_dir / ASSET_NAME
    if model_dir.exists():
        shutil.rmtree(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = Path(args.source)
    if src.exists():
        print(f"Copying local snapshot {src} …")
        shutil.copytree(src, model_dir, ignore=shutil.ignore_patterns(".*", "figures"))
    else:
        print(f"Downloading {args.source!r} @ {args.revision!r} …")
        snapshot_download(
            args.source,
            revision=args.revision,
            local_dir=str(model_dir),
            ignore_patterns=[".*", "figures/**"],
        )

    # Drop anything we do not want in the release asset.
    for path in list(model_dir.iterdir()):
        if path.name not in INCLUDE_NAMES:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()

    required = {"model.safetensors", "tokenizer.json", "config.json"}
    missing = required - {p.name for p in model_dir.iterdir()}
    if missing:
        raise SystemExit(f"missing required files: {sorted(missing)}")

    tarball, digest = package(out_dir, model_dir)
    print(f"Wrote {model_dir}")
    print(f"Wrote {tarball} ({tarball.stat().st_size / 1e6:.1f} MB)")
    print(f"SHA256={digest}")
    print(
        "\nRelease asset name: "
        f"{ASSET_NAME}.tar.gz\n"
        "Suggested release tag: model-assets-1 (both tarballs on one Release).\n"
        "Set CONTENT_FORMAT_ENCODER_URL / CONTENT_FORMAT_ENCODER_SHA256 "
        "(see docker/model-assets.env)."
    )


if __name__ == "__main__":
    main()
