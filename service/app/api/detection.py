from base64 import b64encode
import logging
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import cv2
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
import numpy as np
from PIL import Image, UnidentifiedImageError

from training.prepare_dataset import normalize_image

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
CHECKPOINT = Path(__file__).resolve().parents[3] / "runs/experiment-07-unet/best.pt"
logger = logging.getLogger(__name__)
inference_lock = Lock()
router = APIRouter()


@lru_cache(maxsize=1)
def load_model():
    from training.unet import predict

    model, checkpoint = predict.load_model(CHECKPOINT, device="cpu")
    return model, checkpoint["image_size"], checkpoint["threshold"]


def encode_mask(mask):
    height, width = mask.shape
    overlay = Image.frombytes("P", (width, height), mask.tobytes())
    overlay.putpalette([0, 0, 0, 98, 225, 198])
    output = BytesIO()
    overlay.save(output, format="PNG", bits=1, transparency=0)
    return b64encode(output.getvalue()).decode("ascii")


def detect(data: bytearray):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"} or getattr(image, "is_animated", False):
                raise HTTPException(415, "Choose a single JPG or PNG image.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds 16 megapixels.")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds 16 megapixels.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(415, "This file could not be read as a JPG or PNG image.") from exc

    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except cv2.error as exc:
        raise HTTPException(422, "The image could not be decoded.") from exc
    if image is None:
        raise HTTPException(422, "The image could not be decoded.")
    if not CHECKPOINT.is_file():
        raise HTTPException(503, "Model weights are missing. Check the Python service setup.")

    try:
        from training.unet import predict

        normalized = normalize_image(image)
        with inference_lock:
            model, image_size, threshold = load_model()
            mask, _ = predict.predict(model, normalized, image_size, threshold)
        pixels = int(np.count_nonzero(mask))
        mask_png = encode_mask(mask) if pixels else None
    except Exception as exc:
        logger.exception("MRI inference failed")
        raise HTTPException(500, "Analysis failed. Check the Python service log and try again.") from exc

    height, width = image.shape
    return {
        "width": width,
        "height": height,
        "mask_png": mask_png,
        "coverage": pixels / mask.size,
        "threshold": threshold,
    }


@router.post("/detect")
async def detect_image(request: Request):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Choose an image up to 10 MB.")
        data.extend(chunk)
    return await run_in_threadpool(detect, data)
