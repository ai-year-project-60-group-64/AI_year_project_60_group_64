from fastapi import APIRouter, Request, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.core.security import Config
from app.db.session import DB
from app.schemas import HealthResponse, InfoResponse, ModelInfo
from app.services.inference import Classifier

router = APIRouter(tags=["Service"])


def model_info(request: Request, config: Config) -> ModelInfo:
    """Build model metadata from settings and the currently loaded classifier.

    Args:
        request: HTTP request exposing the application classifier state.
        config: Application settings containing the model version.

    Returns:
        ModelInfo: Model version, supported token length and readiness flag.
    """
    classifier: Classifier | None = request.app.state.classifier
    return ModelInfo(version=config.model_version, max_length=classifier.max_length if classifier else 256,
                     ready=classifier is not None)


@router.get("/info", response_model=InfoResponse)
def info(request: Request, config: Config) -> InfoResponse:
    """Describe the service purpose, model and usage limitations.

    Args:
        request: HTTP request exposing the current model state.
        config: Application settings used to construct model metadata.

    Returns:
        InfoResponse: Service description, model information and classification limitations.
    """
    return InfoResponse(name="Mental Health Text Classifier",
                        description="Research prototype for classifying English mental-health texts.",
                        model=model_info(request, config),
                        limitation="Text labels are not diagnoses or clinical risk assessments.")


@router.get("/models", response_model=list[ModelInfo])
def models(request: Request, config: Config) -> list[ModelInfo]:
    """List models advertised by the service.

    Args:
        request: HTTP request exposing the loaded classifier.
        config: Application settings used to construct model metadata.

    Returns:
        list[ModelInfo]: A list containing the configured BERT model metadata.
    """
    return [model_info(request, config)]


@router.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health(request: Request, response: Response, db: DB) -> HealthResponse:
    """Check database tables and classifier readiness.

    Args:
        request: HTTP request exposing the application classifier state.
        response: Response whose status is set to 503 when a dependency is unavailable.
        db: Request-scoped SQLAlchemy session used for readiness queries.

    Returns:
        HealthResponse: Ready status and availability of the database and model.
    """
    try:
        db.execute(text("SELECT 1 FROM users LIMIT 1"))
        db.execute(text("SELECT 1 FROM predictions LIMIT 1"))
        database_ok = True
    except SQLAlchemyError:
        database_ok = False
    model_ok = request.app.state.classifier is not None
    ready = database_ok and model_ok
    if not ready:
        response.status_code = 503
    return HealthResponse(status="ready" if ready else "not_ready",
                          database="ok" if database_ok else "unavailable",
                          model="ok" if model_ok else "unavailable")
