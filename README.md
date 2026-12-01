# OCHA AI Helper

Small HTTP API that runs ML helpers for OCHA sites (notably ReliefWeb): text embeddings, content format classification, and similar CPU-friendly tasks. Callers own orchestration and scoring; this service exposes focused endpoints.

## Status

`GET /status` returns a simple health check.

Response:

```json
{ "status": "ok" }
```

## Text deduplicate embed

`POST /text/deduplicate/embed` returns embedding vectors for a list of texts (Model2Vec `potion-multilingual-128M`). Used for near-duplicate matching; cosine scoring is done by the caller (e.g. PHP/MariaDB on ReliefWeb).

Request:

```json
{
  "language": "en",
  "texts": ["First text to embed.", "Second text to embed."]
}
```

`language` is accepted for client compatibility but is not used by the multilingual model.

Response:

```json
{
  "embeddings": [[0.01, -0.02, "..."], [0.03, 0.04, "..."]],
  "took": 0.012
}
```

Embeddings are index-aligned with the request `texts`.

## Content format classify

`POST /content/format/classify` predicts one of the 11 ReliefWeb content formats for a report **that has a file**, from the title as received at submission, the page count (if known) and the file's preview image. It is backed by the `title-image-fusion` model (name and version are returned in every response). The helper does **not** fetch remote URLs: send image bytes as base64 (raw or data-URL). Reports without a file must not be sent here.

This endpoint replaces `POST /visual/classify` and `POST /text/title/classify`, which no longer exist.

Request:

```json
{
  "title": "Syria: Situation Report No. 12",
  "image_base64": "<raw or data-URL base64 of a JPEG/PNG/WebP preview>",
  "pagecount": 8,
  "language": "en"
}
```

- `title` (string, required): used as received (not lowercased or stripped); the model was trained on raw titles.
- `image_base64` (string, required): raw base64 or a `data:` URL.
- `pagecount` (integer, optional): `null` or absent means unknown.
- `language` (string, optional): accepted for client compatibility, ignored.

Response:

```json
{
  "label": "Situation Report",
  "probabilities": {
    "News and Press Release": 0.02,
    "Situation Report": 0.91,
    "...": 0.0
  },
  "model": { "name": "title-image-fusion", "version": "1.0.0" },
  "took": 0.08
}
```

`probabilities` has all 11 formats, in the order of the model's `class_names`, and sums to 1.

Errors (HTTP 400, with `detail`):

| Case | detail |
|---|---|
| `title` missing or blank | `Missing title` |
| `image_base64` missing or empty | `Missing image_base64` |
| `pagecount` negative | `Invalid pagecount` |
| undecodable base64 | `Invalid image_base64` |
| bytes are not an image | `Invalid image` |

### Model files

The bundle lives in `html/models/content_format/` (`backbone.onnx`, `head.npz`, `meta.json`, plus `golden.json` for tests only) and is copied to `/opt/content-format` in the image. The title encoder `minishlab/blink-multilingual-64M-int8` is downloaded at the revision pinned in `meta.json` to `/opt/model2vec/blink-multilingual-64M-int8`. Paths can be overridden with `CONTENT_FORMAT_MODEL_PATH` and `CONTENT_FORMAT_ENCODER_PATH`.

To adopt a retrained model, copy the four files from `rw-content-format-classifier/artifacts/infer/title-image-fusion/` into `html/models/content_format/` and rebuild. The golden test (`tests/test_content_format_golden.py`) checks the real models and runs when `API_BASE_URL` points to a running container.

## Run locally

See [local/README.md](local/README.md).
