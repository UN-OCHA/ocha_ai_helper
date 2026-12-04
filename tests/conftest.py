"""
Pytest configuration and fixtures. Mocks model2vec_rs and onnxruntime so tests
run without loading real embedding/image models. When API_BASE_URL is set,
tests run against that live API instead (e.g. a running container).
"""
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Prefer the app tree over the stdlib `html` package (same layout as the
# container WORKDIR /srv/www/html). Needed for unit tests even when the app
# itself is not loaded (API_BASE_URL set).
_HTML_DIR = Path(__file__).resolve().parents[1] / "html"
if str(_HTML_DIR) not in sys.path:
    sys.path.insert(0, str(_HTML_DIR))

# When API_BASE_URL is set we talk to a live server and skip loading the app.
if os.environ.get("API_BASE_URL"):
    _app = None
else:
    # Import Pillow before patch.dict snapshots sys.modules. patch.dict restores
    # that snapshot on exit and would otherwise drop PIL.Image imported during
    # app load, leaving the app bound to a stale module without image plugins.
    import PIL.Image  # noqa: F401

    def _make_mock_dedup_model():
        """
        Return a StaticModel mock whose encode() yields deterministic 256-d
        vectors (potion / blink layout).

          index 0 (query)     : e0 unit-ish -- reference direction
          index 1 (candidate) : near-query -- high similarity
          index 2 (candidate) : e1 unit-ish -- low similarity
        Any additional indices repeat the low-similarity vector.
        """
        def _encode(texts, **kwargs):
            dim = 256
            base = np.zeros((3, dim), dtype=np.float32)
            base[0, 0] = 1.0
            base[1, 0] = 0.9
            base[1, 1] = 0.1
            base[2, 1] = 1.0
            result = []
            for i, _ in enumerate(texts):
                result.append(base[min(i, 2)])
            return np.array(result, dtype=np.float32)

        model = MagicMock()
        model.encode = MagicMock(side_effect=_encode)
        return model

    def _make_mock_blink_model():
        """Return a StaticModel mock for the title encoder (256-d vectors)."""
        def _encode(texts, **kwargs):
            vectors = np.zeros((len(texts), 256), dtype=np.float32)
            vectors[:, 0] = 1.0
            return vectors

        model = MagicMock()
        model.encode = MagicMock(side_effect=_encode)
        return model

    def _mock_from_pretrained(path, *args, **kwargs):
        """Return the blink mock for the title encoder, else the dedup mock."""
        if "blink" in str(path):
            return _make_mock_blink_model()
        return _make_mock_dedup_model()

    def _make_mock_backbone_session():
        """ORT session mock returning zero image features."""
        session = MagicMock()
        input_meta = MagicMock()
        input_meta.name = "input"
        session.get_inputs.return_value = [input_meta]
        session.run.return_value = [np.zeros((1, 1280), dtype=np.float32)]
        return session

    _mock_model2vec_rs = MagicMock()
    _mock_model2vec_rs.StaticModel.from_pretrained = MagicMock(
        side_effect=_mock_from_pretrained
    )
    _mock_ort = MagicMock()
    _mock_ort.SessionOptions.return_value = MagicMock()
    _mock_ort.InferenceSession.return_value = _make_mock_backbone_session()

    # Point at the vendored bundle so the real head.npz and meta.json load and
    # the files exist; ORT itself is mocked.
    _repo_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault(
        "CONTENT_FORMAT_MODEL_PATH",
        str(_repo_root / "html" / "models" / "content_format"),
    )

    with patch.dict(
        sys.modules,
        {
            "model2vec_rs": _mock_model2vec_rs,
            "onnxruntime": _mock_ort,
        },
    ):
        from app import app as _app  # noqa: E402


@pytest.fixture(scope="session")
def app():
    """FastAPI app (loaded with mocked models), or None when using live API."""
    return _app


@pytest.fixture
def client(app):
    """HTTP client: live httpx client when API_BASE_URL is set, else TestClient(app)."""
    if os.environ.get("API_BASE_URL"):
        import httpx

        base_url = os.environ["API_BASE_URL"].rstrip("/")
        client_instance = httpx.Client(base_url=base_url, timeout=120.0)
        yield client_instance
        client_instance.close()
    else:
        from fastapi.testclient import TestClient

        yield TestClient(app)
