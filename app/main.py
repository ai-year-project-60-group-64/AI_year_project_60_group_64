import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request, Response
from sqlalchemy import update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import RequestResponseEndpoint

from app.api import auth, history, predictions, system
from app.core.config import Settings
from app.db.models import Prediction
from app.db.session import make_engine
from app.services.inference import BertClassifier, Classifier

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, classifier: Classifier | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or Settings()  # type: ignore[call-arg]
        engine = make_engine(config.database_url)
        app.state.settings = config
        app.state.session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        app.state.classifier = classifier
        if classifier is None:
            try:
                app.state.classifier = BertClassifier(config.model_dir)
            except Exception:
                logger.exception("BERT not available; /forward and /health will return 503")
        try:
            yield
        finally:
            engine.dispose()
            app.state.classifier = None

    app = FastAPI(title="Mental Health Text Classifier", version="0.1.0", lifespan=lifespan,
                  description="Educational text classification API; not a diagnostic tool.")
    @app.middleware("http")
    async def record_response_time(request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = perf_counter()
        response = await call_next(request)
        record_id: int | None = getattr(request.state, "prediction_id", None)
        if record_id is not None and response.status_code == 200:
            elapsed = (perf_counter() - start) * 1000

            def persist_latency() -> None:
                factory = request.app.state.session_factory
                with factory.begin() as db:
                    db.execute(update(Prediction).where(Prediction.id == record_id).values(latency_ms=elapsed))

            try:
                await run_in_threadpool(persist_latency)
            except SQLAlchemyError:
                logger.exception("Could not update response latency")
        return response

    for router in (system.router, auth.router, predictions.router, history.router):
        app.include_router(router)
    return app


app = create_app()
