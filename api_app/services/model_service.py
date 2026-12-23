from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from api_app.config import settings
from dentalvision.config import DATASET_CLASS_LABELS
from dentalvision.data_pipeline import decode_image_bytes, preprocess_image
from project_config import resolve_model_path

logger = logging.getLogger("dentalvision.api.model")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(url: str, destination: Path, expected_sha256: str | None = None) -> Path:
    """Download a model file to ``destination`` atomically, optionally checking SHA-256."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading model from %s to %s", url, destination)
    fd, tmp_name = tempfile.mkstemp(dir=destination.parent, suffix=".part")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "dentalvision-api"})
        with urllib.request.urlopen(request, timeout=120) as response, tmp_path.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if expected_sha256 and _sha256(tmp_path).lower() != expected_sha256.lower():
            raise RuntimeError("Downloaded model failed the SHA-256 check.")
        tmp_path.replace(destination)
    finally:
        tmp_path.unlink(missing_ok=True)
    return destination


def _metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(".meta.json")


class ModelService:
    def __init__(self):
        self.model: tf.keras.Model | None = None
        self.model_path: Path | None = None
        self.metadata: dict[str, Any] = {}
        self.class_names: list[str] = list(DATASET_CLASS_LABELS)
        self.image_size: tuple[int, int] = (128, 128)
        self._lock = threading.Lock()

    def _ensure_model_file(self) -> None:
        """Download the model when a URL is configured and the target file is missing."""
        if not settings.model_url:
            return
        target = Path(settings.default_model_path or settings.model_dir / "model.keras")
        if target.exists():
            return
        try:
            download_model(settings.model_url, target, settings.model_sha256)
            os.environ.setdefault("DENTALVISION_MODEL_PATH", str(target))
        except Exception:
            logger.exception("Model download failed")
            return
        meta_url = settings.model_url.rsplit(".", 1)[0] + ".meta.json"
        try:
            download_model(meta_url, _metadata_path(target))
        except Exception:
            logger.info("No metadata file found next to the model URL; using default labels.")

    def load(self) -> tf.keras.Model | None:
        self._ensure_model_file()
        candidate = resolve_model_path()
        if candidate is None:
            logger.warning(
                "No trained model artifact found. Set DENTALVISION_MODEL_PATH, "
                "DENTALVISION_MODEL_URL, or add a model under the project models directory."
            )
            self.model = None
            self.model_path = None
            return None

        try:
            self.model = tf.keras.models.load_model(str(candidate), compile=False)
            self.model_path = candidate
            self._load_metadata(candidate)
            logger.info("Loaded model from %s (labels: %s)", candidate, self.class_names)
            return self.model
        except Exception:
            logger.exception("Failed to load model from %s", candidate)
            self.model = None
            self.model_path = candidate
            return None

    def _load_metadata(self, model_path: Path) -> None:
        shape = self.model.input_shape if self.model is not None else None
        if shape and len(shape) == 4 and shape[1] and shape[2]:
            self.image_size = (int(shape[2]), int(shape[1]))

        meta_path = _metadata_path(model_path)
        self.metadata = {}
        if meta_path.exists():
            try:
                self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                logger.warning("Could not read model metadata at %s", meta_path)
        names = self.metadata.get("class_names")
        if isinstance(names, list) and names:
            self.class_names = [str(name) for name in names]

    def is_loaded(self) -> bool:
        return self.model is not None

    def predict_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Model is not available for inference.")

        image = decode_image_bytes(image_bytes)
        if image is None:
            raise ValueError("The uploaded file could not be read as an image.")

        batch = np.expand_dims(preprocess_image(image, self.image_size), axis=0)
        with self._lock:  # requests run in worker threads; serialise model calls
            probabilities = self.model(batch, training=False).numpy()[0]
        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index])
        label = (
            self.class_names[predicted_index]
            if predicted_index < len(self.class_names)
            else str(predicted_index)
        )

        return {
            "predicted_index": predicted_index,
            "label": label,
            "confidence_score": confidence,
            "probabilities": {
                (self.class_names[i] if i < len(self.class_names) else str(i)): float(p)
                for i, p in enumerate(probabilities.tolist())
            },
        }

    def predict(self, image_file: str | Path) -> dict[str, Any]:
        return self.predict_bytes(Path(image_file).read_bytes())

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.model_path.name if self.model_path else None,
            "path": str(self.model_path) if self.model_path else None,
            "status": "loaded" if self.model is not None else "missing",
            "architecture": self.metadata.get("model_name"),
            "class_names": self.class_names,
            "metrics": self.metadata.get("metrics"),
            "test_samples": self.metadata.get("test_samples"),
        }
