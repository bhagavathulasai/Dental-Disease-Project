from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from api_app.config import settings
from api_app.db.database import create_db_and_tables
from api_app.schemas import HealthResponse, ModelInfo, PredictionRecord, PredictionResponse
from api_app.security import enforce_rate_limit, is_valid_access_code, require_access_code
from api_app.services.image_validation_service import ImageValidationService
from api_app.services.model_service import ModelService
from api_app.services.prediction_service import PredictionService
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette import status

log_level = getattr(logging, settings.log_level.upper(), logging.INFO)
logging.basicConfig(level=log_level, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger("dentalvision.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"
IS_DEVELOPMENT = settings.environment.lower() in {"development", "dev", "local"}

model_service = ModelService()
image_validation_service = ImageValidationService()
prediction_service = PredictionService(
    model_service=model_service, image_validation_service=image_validation_service
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    create_db_and_tables()
    app.state.model_service = model_service
    app.state.image_validation_service = image_validation_service
    app.state.prediction_service = prediction_service
    app.state.model = model_service.load()
    logger.info("DentalVision API startup complete. Model loaded: %s", bool(app.state.model))
    if not settings.auth_required:
        logger.warning(
            "No DENTALVISION_ACCESS_CODES set: anyone who can reach this server can "
            "upload images (rate limits still apply)."
        )
    yield


app = FastAPI(
    lifespan=lifespan,
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "DentalVision AI: an educational prototype that classifies oral images into "
        "five conditions. Not a medical device and not a diagnosis."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code, content={"detail": exc.detail}, headers=exc.headers
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content={"detail": exc.errors()}
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API error for %s", request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred."},
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get(f"{settings.api_prefix}/health", response_model=HealthResponse, tags=["system"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": model_service.is_loaded(),
        "model_name": model_service.model_path.name if model_service.model_path else None,
        "groq_configured": image_validation_service.is_configured(),
        "upload_dir": str(settings.upload_dir) if IS_DEVELOPMENT else "",
        "api_version": settings.app_version,
        "auth_required": settings.auth_required,
        "image_validation": settings.validation_enabled,
        "keep_uploads": settings.keep_uploads,
        "max_upload_size_mb": settings.max_upload_size_mb,
    }


@app.post(
    f"{settings.api_prefix}/predictions",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["predictions"],
    # Access code first, so requests without a code don't use up the rate limit.
    dependencies=[Depends(require_access_code), Depends(enforce_rate_limit)],
)
def create_prediction(
    file: Annotated[UploadFile, File(description="Image file to classify.")],
) -> PredictionResponse:
    # A plain ``def`` endpoint runs in a worker thread, so slow model inference and
    # the Groq call do not block other requests.
    try:
        record = prediction_service.create_prediction(file)
        return PredictionResponse(
            prediction_id=record["prediction_id"],
            label=record["label"],
            confidence_score=float(record["confidence_score"]),
            low_confidence=bool(record["low_confidence"]),
            probabilities=record["probabilities"],
            status=record["status"],
            created_at=record["created_at"],
            model_name=record["model_name"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.warning("Prediction unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@app.get(
    f"{settings.api_prefix}/predictions/{{prediction_id}}",
    response_model=PredictionRecord,
    tags=["predictions"],
)
def get_prediction(prediction_id: str) -> PredictionRecord:
    result = prediction_service.get_prediction(prediction_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prediction not found.")
    return PredictionRecord(**result)


@app.get(f"{settings.api_prefix}/predictions", tags=["predictions"])
def list_predictions(
    x_access_code: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    # Listing shows every visitor's results, so outside development it needs a code.
    if not IS_DEVELOPMENT and not is_valid_access_code(x_access_code):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Listing predictions requires a valid access code.",
        )
    data = prediction_service.list_predictions()
    return {"count": len(data), "items": data}


@app.get(f"{settings.api_prefix}/models", response_model=list[ModelInfo], tags=["system"])
def list_models() -> list[ModelInfo]:
    model_info = model_service.describe()
    return [
        ModelInfo(
            name=model_info["name"] if model_info["name"] else "unavailable",
            path=model_info["path"] if IS_DEVELOPMENT else None,
            status=model_info["status"],
            architecture=model_info.get("architecture"),
            class_names=model_info.get("class_names") or [],
            metrics=model_info.get("metrics"),
            test_samples=model_info.get("test_samples"),
        )
    ]
