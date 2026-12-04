"""
OCHA AI Helper HTTP API: focused ML endpoints for OCHA sites.
"""
import base64
import os
import time
from io import BytesIO
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from model2vec_rs import StaticModel  # pylint: disable=no-name-in-module

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

try:
    from content_format_classifier import load_bundle, classify as content_format_classify
except ImportError:  # pragma: no cover - package import used by pytest
    from html.content_format_classifier import load_bundle, classify as content_format_classify

def _load_encoder(path: str) -> StaticModel:
    """Load a Model2Vec snapshot via model2vec-rs (lower RAM than Python StaticModel)."""
    return StaticModel.from_pretrained(
        path,
        None,  # HF token
        None,  # normalize (use model config)
        None,  # subfolder
    )

# Deduplication encoder: per-row int8 potion. Override DEDUP_MODEL_PATH for a
# local unpacked snapshot.
dedup_model = _load_encoder(
    os.environ.get(
        'DEDUP_MODEL_PATH',
        '/opt/model2vec/potion-multilingual-128M-int8',
    )
)

# Content format classifier: blink title encoder plus the image backbone and
# head bundle. Hard-fail if a file is missing.
content_format_bundle = load_bundle(
    os.environ.get('CONTENT_FORMAT_MODEL_PATH', '/opt/content-format'),
    _load_encoder(
        os.environ.get(
            'CONTENT_FORMAT_ENCODER_PATH',
            '/opt/model2vec/blink-multilingual-64M-int8',
        )
    ),
)

#------------------------------------------------------------------------------#

# Get the time difference between now and a previous timestamp in milliseconds.
def took(start: float) -> float:
    """
    Get the time difference between now and a previous timestamp in milliseconds.

    Args:
        start (float): the stating time.

    Returns:
        float: the elapsed time in seconds.
    """

    return round((time.perf_counter() - start), 3)

# Encode texts into embeddings for deduplication.
def encode_texts(texts: List[str]) -> np.ndarray:
    """
    Encode texts into embeddings using the deduplication model.

    Args:
        texts (List[str]): the texts to encode.

    Returns:
        np.ndarray: embedding matrix with one row per text.
    """
    # max_length=None disables truncation so full-length texts are embedded.
    return dedup_model.encode(texts, max_length=None)

#------------------------------------------------------------------------------#

# API.
app = FastAPI()

class Request(BaseModel):
    """
    A basic API request.

    Attributes:
        language (str): language of the content of the request as a ISO 639-2 code.
    """
    language: str

class Response(BaseModel):
    """
    A basic API response.

    Attributes:
        took (float): the elapsed time in seconds.
    """
    took: float

#------------------------------------------------------------------------------#

class HealthCheckResponse(BaseModel):
    """
    Health check response.

    Attributes:
        status (str): the health status of the app, defaults to "ok".
    """
    status: str

# Health check endpoint.
@app.get('/status', status_code=200)
def health_status() -> HealthCheckResponse:
    """
    A very simple health check endpoint.

    Returns:
        HealthCheckResponse: the health check response.
    """
    return HealthCheckResponse(status="ok")

#------------------------------------------------------------------------------#

class TextDeduplicateEmbedRequest(Request):
    """
    A request to embed texts with the deduplication model.

    Attributes:
        texts (List[str]): the texts to embed.
    """
    texts: List[str]

class TextDeduplicateEmbedResponse(Response):
    """
    A response containing embeddings for the requested texts.

    Attributes:
        embeddings (List[List[float]]): embedding vectors, index-aligned with
            the request texts.
    """
    embeddings: List[List[float]]

# Endpoint to embed texts for later deduplication.
@app.post('/text/deduplicate/embed')
def text_deduplicate_embed(request: TextDeduplicateEmbedRequest) -> TextDeduplicateEmbedResponse:
    """
    API endpoint callback to embed texts with the deduplication model.

    Args:
        request (TextDeduplicateEmbedRequest): the embed request.

    Returns:
        TextDeduplicateEmbedResponse: the embed response.
    """
    start_time = time.perf_counter()

    # Validate request.
    if not request.texts or len(request.texts) == 0:
        raise HTTPException(status_code=400, detail='Missing texts')

    embeddings = encode_texts(request.texts).tolist()

    return TextDeduplicateEmbedResponse(embeddings=embeddings, took=took(start_time))

#------------------------------------------------------------------------------#

class ContentFormatClassifyRequest(BaseModel):
    """
    A content format classification request for a report that has a file.

    Fields are optional at the schema level so that missing values return the
    documented HTTP 400 errors instead of a 422 validation error.

    Attributes:
        title (str): the report title as received at submission (used as is).
        image_base64 (str): raw or data-URL base64 of a JPEG/PNG/WebP preview.
        pagecount (Optional[int]): the page count of the file when known.
        language (Optional[str]): accepted for client compatibility, ignored.
    """
    title: Optional[str] = None
    image_base64: Optional[str] = None
    pagecount: Optional[int] = None
    language: Optional[str] = None


class ContentFormatModel(BaseModel):
    """
    The identity of the deployed content format model.

    Attributes:
        name (str): the model name.
        version (str): the model version.
    """
    name: str
    version: str


class ContentFormatClassifyResponse(Response):
    """
    A content format classification response.

    Attributes:
        label (str): the predicted ReliefWeb content format.
        probabilities (Dict[str, float]): the probability of each format.
        model (ContentFormatModel): the name and version of the model.
    """
    label: str
    probabilities: Dict[str, float]
    model: ContentFormatModel


# Endpoint to classify the content format of a report with a file.
@app.post('/content/format/classify')
def content_format_classify_endpoint(
    request: ContentFormatClassifyRequest,
) -> ContentFormatClassifyResponse:
    """
    Classify a report with a file into one of the ReliefWeb content formats.

    Args:
        request (ContentFormatClassifyRequest): title, image and page count.

    Returns:
        ContentFormatClassifyResponse: label, probabilities, model and took.
    """
    start_time = time.perf_counter()

    # Validate request.
    if not request.title or not request.title.strip():
        raise HTTPException(status_code=400, detail='Missing title')

    if not request.image_base64:
        raise HTTPException(status_code=400, detail='Missing image_base64')

    if request.pagecount is not None and request.pagecount < 0:
        raise HTTPException(status_code=400, detail='Invalid pagecount')

    payload = request.image_base64
    if ',' in payload and payload.lstrip().startswith('data:'):
        payload = payload.split(',', 1)[1]

    try:
        image_bytes = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail='Invalid image_base64') from exc

    try:
        image = Image.open(BytesIO(image_bytes)).convert('RGB')
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail='Invalid image') from exc

    # The title is passed as received: the model was trained on raw titles.
    result = content_format_classify(
        content_format_bundle,
        request.title,
        image,
        request.pagecount,
    )
    return ContentFormatClassifyResponse(
        label=result['label'],
        probabilities=result['probabilities'],
        model=result['model'],
        took=took(start_time),
    )
