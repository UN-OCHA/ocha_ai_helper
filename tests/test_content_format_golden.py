"""
Golden-file test for the content format classifier. It needs the real title
encoder and the real ONNX backbone, so it only runs against a live API
(API_BASE_URL, e.g. a running container) and is skipped under the mocks.
"""
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("API_BASE_URL"),
    reason="needs the real models: set API_BASE_URL to a running container",
)

_GOLDEN_PATH = (
    Path(__file__).resolve().parents[1]
    / "html" / "models" / "content_format" / "golden.json"
)
GOLDEN = json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case", GOLDEN["cases"], ids=[f"case{i}" for i in range(len(GOLDEN["cases"]))]
)
def test_golden_case(client, case):
    """Each golden report returns the expected label and probabilities."""
    response = client.post(
        "/content/format/classify",
        json={
            "title": case["title"],
            "image_base64": case["image_base64"],
            "pagecount": case["pagecount"],
            "language": "en",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == GOLDEN["model"]
    assert list(data["probabilities"]) == list(case["probabilities"])
    tolerance = GOLDEN["tolerance"]
    for name, expected in case["probabilities"].items():
        assert data["probabilities"][name] == pytest.approx(expected, abs=tolerance), name
    assert data["label"] == case["label"]
