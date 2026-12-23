from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value and value.strip() else default


def _env_list(name: str) -> tuple[str, ...]:
    value = os.getenv(name, "")
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "DentalVision API")
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    api_prefix: str = "/api/v1"
    environment: str = os.getenv("ENVIRONMENT", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
    # Optional. Empty means no database (predictions are kept in memory either way).
    database_url: str = os.getenv("DATABASE_URL", "")
    model_dir: Path = Path(os.getenv("DENTALVISION_MODEL_DIR", BASE_DIR / "models"))
    upload_dir: Path = Path(os.getenv("DENTALVISION_UPLOAD_DIR", BASE_DIR / "storage" / "uploads"))
    secure_storage_dir: Path = Path(
        os.getenv("DENTALVISION_STORAGE_DIR", BASE_DIR / "storage" / "secure")
    )
    max_upload_size_mb: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "8"))
    allowed_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    default_model_path: str | None = os.getenv("DENTALVISION_MODEL_PATH")
    secret_key: str = os.getenv("SECRET_KEY", "dentalvision-dev-secret")

    # Optional: download the model at startup when DENTALVISION_MODEL_PATH does not exist.
    model_url: str | None = os.getenv("DENTALVISION_MODEL_URL") or None
    model_sha256: str | None = os.getenv("DENTALVISION_MODEL_SHA256") or None

    # Access control and abuse limits. Empty access codes = open demo (rate limits still apply).
    access_codes: tuple[str, ...] = _env_list("DENTALVISION_ACCESS_CODES")
    # Defaults sit under Groq's free tier for the vision model (about 100 requests/day
    # and 8,000 input tokens/minute, i.e. ~4 images/minute). Raise them on a paid plan.
    rate_limit_per_minute: int = _env_int("RATE_LIMIT_PER_MINUTE", 3)
    rate_limit_per_day: int = _env_int("RATE_LIMIT_PER_DAY", 20)
    global_daily_limit: int = _env_int("GLOBAL_DAILY_PREDICTION_LIMIT", 90)

    # "groq" (default): reject non-dental photos using Groq. "off": skip that check, e.g.
    # when the Groq quota is exhausted. The model then classifies any image it is given.
    image_validation: str = os.getenv("IMAGE_VALIDATION", "groq").strip().lower() or "groq"

    # Privacy: uploads are processed in memory and not written to disk unless enabled.
    keep_uploads: bool = _env_bool("DENTALVISION_KEEP_UPLOADS", False)

    # Below this confidence the result is flagged as uncertain in the response and UI.
    low_confidence_threshold: float = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.6"))

    @property
    def auth_required(self) -> bool:
        return bool(self.access_codes)

    @property
    def validation_enabled(self) -> bool:
        return self.image_validation != "off"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def __post_init__(self):
        object.__setattr__(self, "model_dir", Path(self.model_dir))
        object.__setattr__(self, "upload_dir", Path(self.upload_dir))
        object.__setattr__(self, "secure_storage_dir", Path(self.secure_storage_dir))


settings = Settings()
