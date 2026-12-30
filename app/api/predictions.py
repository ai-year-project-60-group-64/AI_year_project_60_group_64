from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.core.security import Config, CurrentUser
from app.db.session import DB
from app.schemas import ErrorResponse, PredictRequest, PredictResponse
from app.services.history import save_prediction
from app.services.inference import Classifier, get_classifier

router = APIRouter(tags=["Predictions"])


@router.post("/forward", response_model=PredictResponse,
             responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
def forward(request: Request, body: PredictRequest, user: CurrentUser, db: DB, config: Config,
            classifier: Annotated[Classifier, Depends(get_classifier)]) -> PredictResponse:
    """Classify an English text and persist its result, source and category scores.

    Args:
        request: Current HTTP request used to associate the prediction with latency measurement.
        body: Validated text to classify.
        user: Authenticated account owning the new prediction.
        db: Request-scoped SQLAlchemy session.
        config: Application settings containing the model version.
        classifier: Loaded classifier supplied by the inference dependency.

    Returns:
        PredictResponse: Prediction identifier, selected category, confidence, all scores and inference timing.
    """
    start = perf_counter()
    scores = classifier.predict(body.text)
    elapsed = (perf_counter() - start) * 1000
    top = max(scores, key=lambda score: score.score)
    record = save_prediction(db, user.id, top.label, top.score, elapsed, config.model_version,
                             scores=scores, text=body.text)
    request.state.prediction_id = record.id
    return PredictResponse(id=record.id, prediction=top.label, confidence=top.score,
                           scores=scores, inference_time_ms=round(elapsed, 3),
                           model_version=config.model_version)
