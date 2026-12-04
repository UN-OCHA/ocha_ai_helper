#!/usr/bin/env python3
"""
Build a per-row int8 Model2Vec snapshot of minishlab/potion-multilingual-128M.

Each embedding row is scaled into int8; per-row scales are stored in `weights`
(the same scheme as community int8 potions). Output is a model2vec folder plus
a .tar.gz suitable for a GitHub Release asset / Docker COPY.

Usage (from repo root, with model2vec installed):

  python scripts/quantize_potion_int8.py
  python scripts/quantize_potion_int8.py --source /path/to/fp32 --out-dir artifacts
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

import numpy as np
from model2vec import StaticModel

# Pin the Hub revision we quantize from (reproducible releases).
DEFAULT_SOURCE = "minishlab/potion-multilingual-128M"
DEFAULT_REVISION = "73908c3438cf03b6a01bcb9611d62b23d0726f08"
ASSET_NAME = "potion-multilingual-128M-int8"


def quantize_per_row(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (int8 embeddings, float32 per-row scales) for model2vec weights."""
    if embeddings.ndim != 2:
        raise ValueError(f"expected 2-D embeddings, got shape {embeddings.shape}")
    absmax = np.max(np.abs(embeddings), axis=1)
    # Avoid divide-by-zero for all-zero rows.
    scales = np.where(absmax > 0, absmax / 127.0, 1.0).astype(np.float32)
    scaled = embeddings / scales[:, None]
    quantized = np.clip(np.rint(scaled), -127, 127).astype(np.int8)
    return quantized, scales


def package(out_dir: Path, model_dir: Path) -> tuple[Path, str]:
    """Write tar.gz next to the model dir; return (tarball path, sha256 hex)."""
    tarball = out_dir / f"{ASSET_NAME}.tar.gz"
    if tarball.exists():
        tarball.unlink()
    with tarfile.open(tarball, "w:gz") as tar:
        for path in sorted(model_dir.iterdir()):
            if path.name.startswith("."):
                continue
            tar.add(path, arcname=path.name)
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    (out_dir / f"{ASSET_NAME}.sha256").write_text(f"{digest}  {tarball.name}\n")
    return tarball, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default=DEFAULT_SOURCE,
        help="Hub id or local fp32 model path (default: %(default)s)",
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help="Hub revision when --source is a Hub id (default: %(default)s)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for the int8 folder and tarball (default: artifacts)",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip cosine check against the fp32 source",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    model_dir = out_dir / ASSET_NAME
    if model_dir.exists():
        shutil.rmtree(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading source {args.source!r} (revision={args.revision!r})…")
    source_kw: dict = {}
    if not Path(args.source).exists():
        source_kw["token"] = None
        # from_pretrained accepts revision via huggingface when path is a repo id;
        # model2vec passes force_download etc. Use snapshot locally if needed.
        from huggingface_hub import snapshot_download

        local_src = snapshot_download(
            args.source, revision=args.revision, local_dir=str(out_dir / "_fp32_src")
        )
        fp32 = StaticModel.from_pretrained(local_src)
    else:
        fp32 = StaticModel.from_pretrained(args.source)

    quantized, scales = quantize_per_row(np.asarray(fp32.embedding))
    int8_model = StaticModel(
        vectors=quantized,
        tokenizer=fp32.tokenizer,
        config=dict(fp32.config),
        normalize=fp32.normalize,
        weights=scales,
        token_mapping=fp32.token_mapping,
        base_model_name=fp32.base_model_name or DEFAULT_SOURCE,
        language=fp32.language,
        max_length=fp32.max_length,
    )
    int8_model.save_pretrained(model_dir)

    if not args.skip_verify:
        samples = [
            "Syria: Situation Report No. 12",
            "Earthquake response update — Haiti",
            "ログイン画面での障害について",
            "Informe de situación: sequía en el Corredor Seco",
        ]
        a = fp32.encode(samples, max_length=None)
        b = int8_model.encode(samples, max_length=None)
        # Row-wise cosine
        a_n = a / np.linalg.norm(a, axis=1, keepdims=True)
        b_n = b / np.linalg.norm(b, axis=1, keepdims=True)
        cos = np.sum(a_n * b_n, axis=1)
        print(f"Verify cosine vs fp32: min={cos.min():.6f} mean={cos.mean():.6f}")
        if cos.min() < 0.999:
            raise SystemExit("cosine below 0.999 — aborting")

    tarball, digest = package(out_dir, model_dir)
    # Drop the temporary fp32 snapshot if we created one.
    fp32_cache = out_dir / "_fp32_src"
    if fp32_cache.exists():
        shutil.rmtree(fp32_cache)

    print(f"Wrote {model_dir}")
    print(f"Wrote {tarball} ({tarball.stat().st_size / 1e6:.1f} MB)")
    print(f"SHA256={digest}")
    print(
        "\nRelease asset name: "
        f"{ASSET_NAME}.tar.gz\n"
        "Suggested release tag: model-assets-1 (both tarballs on one Release).\n"
        "Set DEDUP_MODEL_URL / DEDUP_MODEL_SHA256 (see docker/model-assets.env)."
    )


if __name__ == "__main__":
    main()
