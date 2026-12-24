from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from api_app.config import settings
from dentalvision.data_pipeline import decode_image_bytes
from fastapi import UploadFile
from werkzeug.utils import secure_filename

MAX_STORED_PREDICTIONS = 500


class PredictionStore:
    """In-memory, size-bounded record of recent predictions (cleared on restart)."""

    def __init__(self, max_items: int = MAX_STORED_PREDICTIONS):
        self.records: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.max_items = max_items
        self._lock = threading.Lock()

    def add(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.records[record["prediction_id"]] = record
            while len(self.records) > self.max_items:
                self.records.popitem(last=False)
        return record

    def get(self, prediction_id: str) -> dict[str, Any] | None:
        return self.records.get(prediction_id)

    def list(self) -> list[dict[str, Any]]:
        return list(self.records.values())


class PredictionService:
    def __init__(self, model_service: Any, image_validation_service: Any):
        self.model_service = model_service
        self.image_validation_service = image_validation_service
        self.store = PredictionStore()

    def _read_upload(self, upload: UploadFile) -> bytes:
        if upload.filename is None or not upload.filename.strip():
            raise ValueError("No file uploaded.")
        self.image_validation_service.validate_file_extension(upload.filename)

        contents = upload.file.read(settings.max_upload_size_bytes + 1)
        if len(contents) > settings.max_upload_size_bytes:
            raise ValueError(f"Uploaded file exceeds the {settings.max_upload_size_mb} MB limit.")
        if not contents:
            raise ValueError("The uploaded file is empty.")
        return contents

    def _maybe_keep_upload(self, prediction_id: str, filename: str, contents: bytes) -> None:
        if not settings.keep_uploads:
            return
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = secure_filename(Path(filename).name) or "upload"
        (settings.upload_dir / f"{prediction_id}_{safe_name}").write_bytes(contents)

    def create_prediction(self, upload: UploadFile) -> dict[str, Any]:
        """Validate and classify an upload.

        Checks run cheapest-first so a request never reaches the paid Groq call
        when it would fail anyway: file type, size, model availability, local
        image decoding, then the Groq "is this a teeth photo?" check.
        """
        contents = self._read_upload(upload)

        if not self.model_service.is_loaded():
            raise RuntimeError(
                "The model is not available. Please configure a valid model "
                "artifact before inference."
            )

        if decode_image_bytes(contents) is None:
            raise ValueError("The uploaded file could not be read as an image.")

        if settings.validation_enabled:
            validation_result = self.image_validation_service.validate_image_bytes(contents)
            if not validation_result.get("is_teeth", False):
                raise ValueError(
                    "Non-dental image detected. Please upload an image containing visible "
                    "teeth or oral structures."
                )
        else:
            validation_result = {"skipped": True}

        prediction = self.model_service.predict_bytes(contents)
        confidence = float(prediction["confidence_score"])
        prediction_id = str(uuid.uuid4())
        self._maybe_keep_upload(prediction_id, upload.filename or "upload", contents)

        record = {
            "prediction_id": prediction_id,
            "label": prediction["label"],
            "confidence_score": confidence,
            "low_confidence": confidence < settings.low_confidence_threshold,
            "probabilities": prediction.get("probabilities", {}),
            "status": "completed",
            "created_at": datetime.now(UTC).isoformat(),
            "model_name": (
                self.model_service.model_path.name if self.model_service.model_path else "unknown"
            ),
            "validation_passed": settings.validation_enabled,
            "file_name": secure_filename(Path(upload.filename or "").name) or None,
            "file_size_bytes": len(contents),
            "metadata": {"validation": validation_result},
        }
        self.store.add(record)
        return record

    def get_prediction(self, prediction_id: str) -> dict[str, Any] | None:
        return self.store.get(prediction_id)

    def list_predictions(self) -> list[dict[str, Any]]:
        return self.store.list()
