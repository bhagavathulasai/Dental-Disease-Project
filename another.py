"""Groq-based check that an uploaded image actually shows teeth / oral structures."""

import base64
import json
import logging
import os

import cv2
import numpy as np
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

logger = logging.getLogger("dentalvision.validation")

# Groq retires models from time to time (Llama 4 Maverick was removed in 2026).
# If validation starts failing with "model_not_found", set GROQ_VISION_MODEL to a
# current vision-capable model from https://console.groq.com/docs/models.
DEFAULT_GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
# Images sent to Groq are downscaled to this many pixels on the longest side.
MAX_VALIDATION_SIDE = 768


def is_groq_configured() -> bool:
    """Return True only when the Groq API key is present."""
    return bool(os.getenv("GROQ_API_KEY"))


def _get_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    return Groq(api_key=api_key, timeout=30.0, max_retries=1)


def sanitize_image_for_upload(image_bytes: bytes) -> bytes:
    """Re-encode the image as a small JPEG.

    Decoding and re-encoding drops all metadata (EXIF, GPS location, camera
    details) before anything leaves the server, and keeps the request small.
    """
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file could not be read as an image.")
    height, width = image.shape[:2]
    scale = MAX_VALIDATION_SIDE / max(height, width)
    if scale < 1:
        image = cv2.resize(
            image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
        )
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("The uploaded image could not be processed.")
    return encoded.tobytes()


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return False


def analyze_image_bytes(image_bytes: bytes) -> dict:
    """Ask the Groq vision model whether the image shows teeth or oral structures."""
    if not is_groq_configured():
        raise RuntimeError("GROQ_API_KEY is not configured.")

    base64_image = base64.b64encode(sanitize_image_for_upload(image_bytes)).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Does this photo show human teeth, gums, or the inside of a mouth? "
                        "Respond only with a JSON object containing an 'is_teeth' boolean field."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                },
            ],
        }
    ]

    try:
        response = _get_client().chat.completions.create(
            model=os.getenv("GROQ_VISION_MODEL") or DEFAULT_GROQ_VISION_MODEL,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=50,
        )
    except Exception as exc:  # network errors, invalid key, retired model, rate limits
        # Log the details on the server; give the visitor a short, safe message.
        logger.warning("Groq validation failed: %s", exc)
        if getattr(exc, "status_code", None) == 429:
            raise RuntimeError(
                "The demo is busy right now (image-check quota reached). "
                "Please wait a minute and try again."
            ) from exc
        hint = ""
        if "model_not_found" in str(exc) or "does not exist" in str(exc):
            hint = " (Server admin: the Groq model may have been retired; set GROQ_VISION_MODEL.)"
        raise RuntimeError(
            "The image check service is temporarily unavailable. Please try again later." + hint
        ) from exc

    payload = response.choices[0].message.content
    if not payload:
        return {"is_teeth": False}
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return {"is_teeth": False}
    if not isinstance(parsed, dict):
        return {"is_teeth": False}
    return {"is_teeth": _as_bool(parsed.get("is_teeth"))}
