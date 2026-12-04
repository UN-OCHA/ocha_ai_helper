"""
CPU-only content-format classifier (title-image-fusion bundle).

Reproduces the inference of the bundle exported by rw-content-format-classifier
with onnxruntime, model2vec, Pillow and numpy only (no torch, no scikit-learn).
Every constant (class order, page bins, image size, encoder settings) is read
from the bundle's meta.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32).reshape((3, 1, 1))
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32).reshape((3, 1, 1))


@dataclass
class Bundle:
    """
    A loaded content-format model.

    Attributes:
        meta (dict): the content of meta.json.
        head (dict): the numpy arrays of head.npz.
        session (Any): the ONNX Runtime session of the image backbone.
        encoder (Any): the Model2Vec encoder used for titles.
    """
    meta: Dict[str, Any]
    head: Dict[str, np.ndarray]
    session: Any
    encoder: Any

    @property
    def class_names(self) -> list:
        """The content formats, in the order of the model outputs."""
        return self.meta['class_names']

    @property
    def model(self) -> Dict[str, str]:
        """The name and version of the model."""
        return {'name': self.meta['name'], 'version': self.meta['version']}


def load_bundle(path: Union[str, Path], encoder: Any = None) -> Bundle:
    """
    Load the bundle (meta.json, head.npz and backbone.onnx) from a directory.

    Args:
        path (str|Path): the directory with the bundle files.
        encoder (Any): the title encoder (model2vec / model2vec-rs StaticModel).

    Returns:
        Bundle: the loaded bundle.

    Raises:
        FileNotFoundError: if a bundle file is missing.
    """
    # Imported here so the pure functions of this module work without ORT.
    import onnxruntime as ort  # pylint: disable=import-outside-toplevel

    path = Path(path)
    for name in ('meta.json', 'head.npz', 'backbone.onnx'):
        if not (path / name).exists():
            raise FileNotFoundError(f'Content format file not found: {path / name}')

    meta = json.loads((path / 'meta.json').read_text(encoding='utf-8'))
    with np.load(path / 'head.npz') as npz:
        head = {key: npz[key] for key in npz.files}

    # Product analytics only; not required for inference.
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(path / 'backbone.onnx'),
        sess_options=options,
        providers=['CPUExecutionProvider'],
    )
    return Bundle(meta=meta, head=head, session=session, encoder=encoder)


def pages_features(pagecount: Optional[int], meta: Dict[str, Any]) -> np.ndarray:
    """
    Page features: [missing, one flag per page bin..., standardized log1p pages].

    Args:
        pagecount (int|None): the page count, None when unknown.
        meta (dict): the bundle meta.

    Returns:
        np.ndarray: the page features (9 values for the current bundle).
    """
    spec = meta['pages']
    edges = spec['bin_edges']
    out = np.zeros(len(spec['bin_names']) + 2, dtype=np.float64)
    if pagecount is None:
        out[0] = 1.0  # File without a page count; z stays 0.
        return out
    # Bin i covers edges[i] <= pages < edges[i + 1]; below edges[1] is the first bin.
    out[1 + sum(1 for edge in edges[1:] if pagecount >= edge)] = 1.0
    out[-1] = (np.log1p(pagecount) - spec['log_pages_mean']) / spec['log_pages_std']
    return out


def letterbox(image: Image.Image, size: int, fill: tuple) -> Image.Image:
    """
    Resize preserving the aspect ratio and pad to a square canvas.

    Args:
        image (Image.Image): the image.
        size (int): the side of the square canvas.
        fill (tuple): the RGB padding colour (white for this model).

    Returns:
        Image.Image: the square canvas.
    """
    width, height = image.size
    scale = min(size / width, size / height)
    new_w = max(1, round(width * scale))
    new_h = max(1, round(height * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (size, size), fill)
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


def preprocess_image(image: Image.Image, meta: Dict[str, Any]) -> np.ndarray:
    """
    RGB, letterbox, ImageNet normalization; float32 NCHW batch of one.

    Args:
        image (Image.Image): the image.
        meta (dict): the bundle meta.

    Returns:
        np.ndarray: the batch, shape (1, 3, size, size).
    """
    spec = meta['image']
    boxed = letterbox(image.convert('RGB'), spec['size'], tuple(spec['letterbox_fill']))
    array = np.asarray(boxed, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return array[None].astype(np.float32)


def image_features(bundle: Bundle, image: Image.Image) -> np.ndarray:
    """
    Pooled backbone features of an image.

    Args:
        bundle (Bundle): the loaded bundle.
        image (Image.Image): the image.

    Returns:
        np.ndarray: the features, shape (feature_dim,).
    """
    batch = preprocess_image(image, bundle.meta)
    name = bundle.meta['image']['input_name']
    return np.asarray(bundle.session.run(None, {name: batch})[0])[0]


def title_embedding(bundle: Bundle, title: str) -> np.ndarray:
    """
    Embed a title as received (no lowercasing, stripping or truncation).

    Args:
        bundle (Bundle): the loaded bundle.
        title (str): the title.

    Returns:
        np.ndarray: the title vector.
    """
    spec = bundle.meta['title_encoder']
    vectors = bundle.encoder.encode([title], max_length=spec['max_length'])
    return np.asarray(vectors[0], dtype=np.float32)


def head_probabilities(
    head: Dict[str, np.ndarray],
    title: np.ndarray,
    pages: np.ndarray,
    features: np.ndarray,
) -> np.ndarray:
    """
    Prior-corrected class probabilities.

    Steps: PCA of the image features, concatenation of [title, pages, pca],
    standardization, softmax regression, then the prior ratio.

    Args:
        head (dict): the arrays of head.npz.
        title (np.ndarray): the title vector.
        pages (np.ndarray): the page features.
        features (np.ndarray): the raw backbone features.

    Returns:
        np.ndarray: the probabilities, one per class, summing to 1.
    """
    pca = (features - head['pca_mean']) @ head['pca_components'].T
    x = np.concatenate([title, pages, pca])
    x = (x - head['scaler_mean']) / head['scaler_scale']
    logits = x @ head['coef'].T + head['intercept']
    logits = logits - logits.max()
    probs = np.exp(logits)
    probs = probs / probs.sum()
    probs = probs * head['prior_ratio']
    return probs / probs.sum()


def classify(
    bundle: Bundle,
    title: str,
    image: Image.Image,
    pagecount: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Classify a report with a file into a ReliefWeb content format.

    Args:
        bundle (Bundle): the loaded bundle.
        title (str): the title as received at submission.
        image (Image.Image): the preview image of the file.
        pagecount (int|None): the page count, None when unknown.

    Returns:
        dict: the label, the probabilities per class and the model name/version.
    """
    probs = head_probabilities(
        bundle.head,
        title_embedding(bundle, title),
        pages_features(pagecount, bundle.meta),
        image_features(bundle, image),
    )
    names = bundle.class_names
    return {
        'label': names[int(probs.argmax())],
        'probabilities': {name: float(prob) for name, prob in zip(names, probs)},
        'model': bundle.model,
    }
