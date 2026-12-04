"""
Tests for the ReliefWeb helper API (app.py).
"""
import base64
import io

from PIL import Image
import pytest


# -----------------------------------------------------------------------------
# Health
# -----------------------------------------------------------------------------


def test_health_status_returns_ok(client):
    """GET /status returns 200 and status ok."""
    response = client.get("/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


# -----------------------------------------------------------------------------
# Text deduplicate embed
# -----------------------------------------------------------------------------


def test_text_deduplicate_embed_success(client):
    """POST /text/deduplicate/embed returns index-aligned embedding vectors."""
    texts = [
        "Green tea may improve health.",
        "Basketball is a popular sport.",
    ]
    payload = {"language": "en", "texts": texts}
    response = client.post("/text/deduplicate/embed", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "embeddings" in data
    assert "took" in data
    assert isinstance(data["embeddings"], list)
    assert len(data["embeddings"]) == len(texts)
    assert all(isinstance(vec, list) for vec in data["embeddings"])
    assert all(isinstance(v, float) for vec in data["embeddings"] for v in vec)
    assert all(len(vec) > 0 for vec in data["embeddings"])


def test_text_deduplicate_embed_missing_texts(client):
    """POST /text/deduplicate/embed with empty texts returns 400."""
    payload = {"language": "en", "texts": []}
    response = client.post("/text/deduplicate/embed", json=payload)
    assert response.status_code == 400
    assert response.json()["detail"] == "Missing texts"


# -----------------------------------------------------------------------------
# Content format classify
# -----------------------------------------------------------------------------


_CLASSES = [
    "News and Press Release",
    "Situation Report",
    "Map",
    "Infographic",
    "Analysis",
    "Other",
    "Assessment",
    "Manual and Guideline",
    "Appeal",
    "UN Document",
    "Evaluation and Lessons Learned",
]


def _tiny_png_base64():
    """Return base64 for a 2x2 RGB PNG."""
    image = Image.new("RGB", (2, 2), (255, 0, 0))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _payload(**overrides):
    """A valid classify request, with optional overrides."""
    payload = {
        "title": "Syria: Situation Report No. 12",
        "image_base64": _tiny_png_base64(),
        "pagecount": 8,
        "language": "en",
    }
    payload.update(overrides)
    return payload


def _check_success(data):
    """Assert the shape of a successful classify response."""
    assert data["label"] in _CLASSES
    assert list(data["probabilities"].keys()) == _CLASSES
    assert sum(data["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert data["probabilities"][data["label"]] == max(data["probabilities"].values())
    assert data["model"]["name"] and data["model"]["version"]
    assert "took" in data


def test_content_format_classify_success(client):
    """POST /content/format/classify returns label, probs, model, took."""
    response = client.post("/content/format/classify", json=_payload())
    assert response.status_code == 200
    _check_success(response.json())


def test_content_format_classify_data_url_success(client):
    """POST /content/format/classify accepts a data-URL base64 image."""
    image = f"data:image/png;base64,{_tiny_png_base64()}"
    response = client.post("/content/format/classify", json=_payload(image_base64=image))
    assert response.status_code == 200
    _check_success(response.json())


def test_content_format_classify_pagecount_omitted(client):
    """pagecount and language can be omitted (unknown page count)."""
    payload = _payload()
    del payload["pagecount"]
    del payload["language"]
    response = client.post("/content/format/classify", json=payload)
    assert response.status_code == 200
    _check_success(response.json())


def test_content_format_classify_pagecount_null_and_zero(client):
    """pagecount null (unknown) and 0 are accepted."""
    for pagecount in (None, 0):
        response = client.post(
            "/content/format/classify", json=_payload(pagecount=pagecount)
        )
        assert response.status_code == 200
        _check_success(response.json())


def test_content_format_classify_missing_title(client):
    """Missing, empty and blank titles return 400 Missing title."""
    payload = _payload()
    del payload["title"]
    bodies = [payload, _payload(title=""), _payload(title="   "), _payload(title=None)]
    for body in bodies:
        response = client.post("/content/format/classify", json=body)
        assert response.status_code == 400
        assert response.json()["detail"] == "Missing title"


def test_content_format_classify_missing_image(client):
    """Missing and empty image_base64 return 400 Missing image_base64."""
    payload = _payload()
    del payload["image_base64"]
    for body in (payload, _payload(image_base64=""), _payload(image_base64=None)):
        response = client.post("/content/format/classify", json=body)
        assert response.status_code == 400
        assert response.json()["detail"] == "Missing image_base64"


def test_content_format_classify_invalid_base64(client):
    """Undecodable base64 returns 400 Invalid image_base64."""
    response = client.post(
        "/content/format/classify", json=_payload(image_base64="%%%not-base64%%%")
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image_base64"


def test_content_format_classify_invalid_image(client):
    """Valid base64 that is not an image returns 400 Invalid image."""
    image = base64.b64encode(b"not an image").decode("ascii")
    response = client.post("/content/format/classify", json=_payload(image_base64=image))
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image"


def test_content_format_classify_negative_pagecount(client):
    """A negative pagecount returns 400 Invalid pagecount."""
    response = client.post("/content/format/classify", json=_payload(pagecount=-1))
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid pagecount"
