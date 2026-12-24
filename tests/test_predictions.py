from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest
from api_app import main, security
from api_app.security import RateLimiter
from dentalvision.data_pipeline import load_image_dataset, preprocess_image
from fastapi import HTTPException
from fastapi.testclient import TestClient

client = TestClient(main.app)


def _jpeg_bytes(color=(10, 120, 200), size=(32, 32)) -> bytes:
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    image[:] = color
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


class FakeModelService:
    def __init__(self, loaded: bool = True, confidence: float = 0.9):
        self.loaded = loaded
        self.confidence = confidence
        self.model_path = Path("model.keras")
        self.calls = 0

    def is_loaded(self) -> bool:
        return self.loaded

    def predict_bytes(self, image_bytes: bytes) -> dict:
        self.calls += 1
        rest = (1 - self.confidence) / 4
        return {
            "label": "Gingivitis",
            "confidence_score": self.confidence,
            "probabilities": {
                "Calculus": rest,
                "Dental Caries": rest,
                "Gingivitis": self.confidence,
                "Hypodontia": rest,
                "Mouth Ulcer": rest,
            },
        }


class FakeValidator:
    allowed_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    def __init__(self, is_teeth: bool = True):
        self.is_teeth = is_teeth
        self.calls = 0

    def validate_file_extension(self, filename: str) -> None:
        if Path(filename).suffix.lower() not in self.allowed_extensions:
            raise ValueError("Unsupported file type.")

    def validate_image_bytes(self, image_bytes: bytes) -> dict:
        self.calls += 1
        return {"is_teeth": self.is_teeth}


@pytest.fixture
def fakes(monkeypatch):
    model, validator = FakeModelService(), FakeValidator()
    monkeypatch.setattr(main.prediction_service, "model_service", model)
    monkeypatch.setattr(main.prediction_service, "image_validation_service", validator)
    monkeypatch.setattr(security, "rate_limiter", RateLimiter(100, 1000, 1000))
    return model, validator


def _post(content: bytes | None = None, name: str = "mouth.jpg", headers=None):
    files = {"file": (name, content if content is not None else _jpeg_bytes(), "image/jpeg")}
    return client.post("/api/v1/predictions", files=files, headers=headers or {})


def test_index_serves_upload_page() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "DentalVision AI" in response.text
    assert "Not a diagnosis" in response.text


def test_successful_prediction_returns_probabilities(fakes) -> None:
    response = _post()
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["label"] == "Gingivitis"
    assert body["low_confidence"] is False
    assert set(body["probabilities"]) == {
        "Calculus", "Dental Caries", "Gingivitis", "Hypodontia", "Mouth Ulcer"
    }
    assert "not a medical diagnosis" in body["disclaimer"].lower()


def test_low_confidence_is_flagged(fakes) -> None:
    fakes[0].confidence = 0.4
    assert _post().json()["low_confidence"] is True


def test_non_teeth_image_is_rejected(fakes) -> None:
    model, validator = fakes
    validator.is_teeth = False
    response = _post()
    assert response.status_code == 400
    assert "Non-dental image detected" in response.json()["detail"]
    assert model.calls == 0


def test_missing_model_fails_before_calling_groq(fakes) -> None:
    model, validator = fakes
    model.loaded = False
    response = _post()
    assert response.status_code == 503
    assert validator.calls == 0


def test_bad_extension_and_undecodable_file_skip_groq(fakes) -> None:
    _, validator = fakes
    assert _post(name="notes.txt").status_code == 400
    assert _post(content=b"not an image").status_code == 400
    assert validator.calls == 0


def test_uploads_are_not_written_by_default(fakes, tmp_path, monkeypatch) -> None:
    from api_app.services import prediction_service as ps

    monkeypatch.setattr(ps, "settings", dataclasses.replace(ps.settings, upload_dir=tmp_path))
    assert _post().status_code == 200
    assert list(tmp_path.iterdir()) == []


def test_validation_can_be_turned_off(fakes, monkeypatch) -> None:
    from api_app.services import prediction_service as ps

    _, validator = fakes
    validator.is_teeth = False
    monkeypatch.setattr(ps, "settings", dataclasses.replace(ps.settings, image_validation="off"))
    assert _post().status_code == 200
    assert validator.calls == 0


def test_access_code_required_when_configured(fakes, monkeypatch) -> None:
    monkeypatch.setattr(
        security, "settings", dataclasses.replace(security.settings, access_codes=("letmein",))
    )
    assert _post().status_code == 401
    assert _post(headers={"X-Access-Code": "wrong"}).status_code == 401
    assert _post(headers={"X-Access-Code": "letmein"}).status_code == 200


def test_rate_limit_returns_429_with_retry_after(fakes, monkeypatch) -> None:
    monkeypatch.setattr(security, "rate_limiter", RateLimiter(2, 100, 100))
    assert _post().status_code == 200
    assert _post().status_code == 200
    response = _post()
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) >= 1


def test_rate_limiter_windows() -> None:
    limiter = RateLimiter(per_minute=2, per_day=3, global_per_day=100)
    limiter.check("a", now=0)
    limiter.check("a", now=1)
    with pytest.raises(HTTPException):
        limiter.check("a", now=2)  # per-minute limit
    limiter.check("b", now=2)  # other clients are unaffected
    limiter.check("a", now=61)  # minute window has passed
    with pytest.raises(HTTPException):
        limiter.check("a", now=200)  # per-day limit (3)
    limiter.check("a", now=86401)  # next day


def test_global_daily_limit() -> None:
    limiter = RateLimiter(per_minute=10, per_day=10, global_per_day=2)
    limiter.check("a", now=0)
    limiter.check("b", now=1)
    with pytest.raises(HTTPException):
        limiter.check("c", now=2)


def test_listing_predictions_needs_code_outside_development(monkeypatch) -> None:
    monkeypatch.setattr(main, "IS_DEVELOPMENT", False)
    assert client.get("/api/v1/predictions").status_code == 403


def test_preprocess_converts_bgr_to_rgb() -> None:
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # pure blue in OpenCV's BGR order
    rgb = preprocess_image(bgr, (4, 4))
    assert rgb.dtype == np.float32
    assert rgb[0, 0].tolist() == [0.0, 0.0, 1.0]


def test_dataset_loader_removes_duplicates_and_conflicts(tmp_path) -> None:
    a, b = tmp_path / "Calculus", tmp_path / "Gingivitis"
    a.mkdir()
    b.mkdir()
    shared, unique_a, unique_b = _jpeg_bytes((1, 2, 3)), _jpeg_bytes((50, 60, 70)), _jpeg_bytes(
        (200, 10, 10)
    )
    (a / "1.jpg").write_bytes(unique_a)
    (a / "2.jpg").write_bytes(unique_a)  # exact duplicate within a class
    (a / "3.jpg").write_bytes(shared)  # same image under two labels
    (b / "1.jpg").write_bytes(shared)
    (b / "2.jpg").write_bytes(unique_b)

    x, y, names, stats = load_image_dataset(tmp_path, image_size=(8, 8), return_stats=True)
    assert names == ["Calculus", "Gingivitis"]
    assert len(x) == 2
    assert y.tolist() == [0, 1]
    assert stats["conflicting_label_images_removed"] == 1
    assert stats["duplicate_copies_removed"] == 2
