# Releasing Model2Vec assets (potion + blink)

The Docker image downloads Model2Vec snapshots that are too large for git. Pins
live in [`docker/model-assets.env`](../docker/model-assets.env) (`*_URL` +
`*_SHA256`). The Dockerfile `curl`s those URLs and checks the SHA256 digests
during `docker build` (so ECR/git-context builds work without a local
`artifacts/` tree). Optionally run `make assets` /
`scripts/ensure_model_assets.sh` to mirror the tarballs under `artifacts/` for
local inspection.

Prefer **one GitHub Release** that holds both tarballs (tag `model-assets-N`).
The image always needs both models; one tag keeps publish and pins simple.

| Asset | How it is produced |
|---|---|
| `potion-multilingual-128M-int8.tar.gz` | `scripts/quantize_potion_int8.py` (per-row int8 from official fp32 potion) |
| `blink-multilingual-64M-int8.tar.gz` | `scripts/package_blink_int8.py` (repack of Minish Hub revision in `meta.json`) |

Do **not** replace files on an existing tag. When either model changes, create
a **new** release with the next tag (`model-assets-2`, then `model-assets-3`,
…), upload **both** tarballs again, update `docker/model-assets.env`, and
rebuild.

## 1. Generate

From the repo root (venv with `model2vec` / `huggingface_hub`):

```bash
python scripts/quantize_potion_int8.py
python scripts/package_blink_int8.py
```

This writes under `artifacts/`:

- `potion-multilingual-128M-int8.tar.gz` (+ `.sha256`)
- `blink-multilingual-64M-int8.tar.gz` (+ `.sha256`)

Copy the printed SHA256 values into `docker/model-assets.env`, and set both
URLs to the same tag, e.g.:

```text
https://github.com/UN-OCHA/ocha_ai_helper/releases/download/model-assets-1/potion-multilingual-128M-int8.tar.gz
https://github.com/UN-OCHA/ocha_ai_helper/releases/download/model-assets-1/blink-multilingual-64M-int8.tar.gz
```

## 2. Publish (GitHub website — preferred)

No CLI required:

1. Open https://github.com/UN-OCHA/ocha_ai_helper/releases/new
2. **Choose a tag:** create `model-assets-1` (or the next `model-assets-N`)
3. **Release title:** e.g. `Model2Vec assets (potion + blink) 1`
4. **Describe** briefly (base potion revision, blink Hub revision from `meta.json`,
   point at `docker/model-assets.env` for SHA256)
5. **Attach both** files from `artifacts/`:
   - `potion-multilingual-128M-int8.tar.gz`
   - `blink-multilingual-64M-int8.tar.gz`
6. Publish the release (public assets; builders need no token to download)

Confirm the download URLs match `docker/model-assets.env`.

### Optional: GitHub API with curl

If you prefer the API over the UI, use a PAT with permission to create releases
(`contents: write` or classic `repo`):

```bash
# Create the release (save the numeric "id" from the JSON response)
curl -fsSL -X POST \
  -H "Authorization: Bearer $GITHUB_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  https://api.github.com/repos/UN-OCHA/ocha_ai_helper/releases \
  -d '{
    "tag_name": "model-assets-1",
    "name": "Model2Vec assets (potion + blink) 1",
    "body": "Pinned SHA256 values are in docker/model-assets.env."
  }'

# Upload each asset (replace RELEASE_ID)
for f in potion-multilingual-128M-int8.tar.gz blink-multilingual-64M-int8.tar.gz; do
  curl -fsSL -X POST \
    -H "Authorization: Bearer $GITHUB_TOKEN" \
    -H "Content-Type: application/gzip" \
    "https://uploads.github.com/repos/UN-OCHA/ocha_ai_helper/releases/RELEASE_ID/assets?name=$f" \
    --data-binary @"artifacts/$f"
done
```

## 3. Build

```bash
make IMAGE_NAME=… IMAGE_TAG=…
```

`./local/install.sh -m` runs this via `make`. The image build downloads the
Release assets itself using `docker/model-assets.env`.

Optional local mirror of the tarballs:

```bash
make assets
# or force re-download:
MODEL_ASSETS_SOURCE=github make assets
```

## Local without a Release

```bash
python scripts/quantize_potion_int8.py
python scripts/package_blink_int8.py
# in local/.env — leave URLs empty so ensure uses artifacts/ only:
#   DEDUP_MODEL_URL=
#   CONTENT_FORMAT_ENCODER_URL=
#   DEDUP_MODEL_SHA256=<from script>
#   CONTENT_FORMAT_ENCODER_SHA256=<from script>
./local/install.sh -m
```

Runtime mounts (optional): uncomment volumes in `local/docker-compose.yml` and
set `DEDUP_MODEL_PATH` / `CONTENT_FORMAT_ENCODER_PATH`.
