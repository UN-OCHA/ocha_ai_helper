"""
Unit tests for the pure functions of the content format classifier: page
features and letterbox. They need neither the real models nor a running API.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from content_format_classifier import (  # noqa: E402  # path set in conftest
    head_probabilities,
    letterbox,
    pages_features,
    preprocess_image,
)

_BUNDLE = Path(__file__).resolve().parents[1] / "html" / "models" / "content_format"
META = json.loads((_BUNDLE / "meta.json").read_text(encoding="utf-8"))
WHITE = tuple(META["image"]["letterbox_fill"])
SIZE = META["image"]["size"]


# -----------------------------------------------------------------------------
# Page features
# -----------------------------------------------------------------------------


def test_pages_layout_matches_meta():
    """The feature length matches the layout declared in meta.json."""
    assert len(pages_features(None, META)) == len(META["pages"]["layout"]) == 9


def test_pages_none_is_missing_with_zero_z():
    """Unknown page count sets only the missing flag; z stays 0."""
    out = pages_features(None, META)
    assert out[0] == 1.0
    assert out[1:].sum() == 0.0


@pytest.mark.parametrize(
    "pagecount, expected_index",
    [
        (0, 1),    # p1 (below 2 goes to the first bin)
        (1, 1),    # p1
        (2, 2),    # p2
        (4, 3),    # p3_4
        (9, 4),    # p5_9
        (19, 5),   # p10_19
        (49, 6),   # p20_49
        (300, 7),  # p50plus
    ],
)
def test_pages_bins(pagecount, expected_index):
    """A page count sets exactly one bin flag, per the bin rules."""
    out = pages_features(pagecount, META)
    assert out[0] == 0.0
    flags = out[1:-1]
    assert flags.sum() == 1.0
    assert out[expected_index] == 1.0
    spec = META["pages"]
    expected_z = (np.log1p(pagecount) - spec["log_pages_mean"]) / spec["log_pages_std"]
    assert out[-1] == pytest.approx(expected_z)


@pytest.mark.parametrize("pagecount, index", [(2, 2), (3, 3), (5, 4), (10, 5), (20, 6), (50, 7)])
def test_pages_bin_edges_are_inclusive_lower(pagecount, index):
    """Each bin edge belongs to the bin that starts at it."""
    assert pages_features(pagecount, META)[index] == 1.0


# -----------------------------------------------------------------------------
# Letterbox
# -----------------------------------------------------------------------------


def test_letterbox_white_image_stays_white():
    """An all-white image on a white canvas is entirely white."""
    for image_size in ((100, 100), (300, 100), (50, 400)):
        boxed = letterbox(Image.new("RGB", image_size, WHITE), SIZE, WHITE)
        assert boxed.size == (SIZE, SIZE)
        assert np.asarray(boxed).min() == 255


def test_letterbox_black_image_keeps_white_bars():
    """A wide black image keeps white bars above and below."""
    boxed = np.asarray(letterbox(Image.new("RGB", (400, 100), (0, 0, 0)), SIZE, WHITE))
    assert boxed.shape == (SIZE, SIZE, 3)
    assert (boxed[0] == 255).all()
    assert (boxed[-1] == 255).all()
    assert (boxed[SIZE // 2] == 0).all()
    # Tall image: white bars left and right.
    boxed = np.asarray(letterbox(Image.new("RGB", (100, 400), (0, 0, 0)), SIZE, WHITE))
    assert (boxed[:, 0] == 255).all()
    assert (boxed[:, -1] == 255).all()
    assert (boxed[:, SIZE // 2] == 0).all()


def test_letterbox_upscales_small_images_to_fit():
    """A small image is scaled up so its longest side fills the canvas."""
    boxed = np.asarray(letterbox(Image.new("RGB", (2, 2), (0, 0, 0)), SIZE, WHITE))
    assert (boxed == 0).all()


def test_preprocess_shape_and_dtype():
    """Preprocessing returns a float32 (1, 3, size, size) batch."""
    batch = preprocess_image(Image.new("RGBA", (30, 60), (10, 20, 30, 255)), META)
    assert batch.shape == (1, 3, SIZE, SIZE)
    assert batch.dtype == np.float32


def test_preprocess_white_is_imagenet_normalized():
    """A white image becomes (1 - mean) / std per channel."""
    batch = preprocess_image(Image.new("RGB", (10, 10), WHITE), META)
    expected = (1.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    assert batch[0, :, 0, 0] == pytest.approx(expected, abs=1e-5)


# -----------------------------------------------------------------------------
# Head
# -----------------------------------------------------------------------------


def test_head_probabilities_sum_to_one():
    """The head returns one probability per class, summing to 1."""
    with np.load(_BUNDLE / "head.npz") as npz:
        head = {key: npz[key] for key in npz.files}
    probs = head_probabilities(
        head,
        np.zeros(256, dtype=np.float32),
        pages_features(8, META),
        np.zeros(1280, dtype=np.float32),
    )
    assert probs.shape == (len(META["class_names"]),)
    assert probs.sum() == pytest.approx(1.0)
    assert (probs >= 0).all()
