from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .serving import RecommendationEngine

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("mind_recsys")


class RecommendRequest(BaseModel):
    history: list[str] = Field(min_length=1, max_length=100)
    k: int = Field(default=10, ge=1, le=50)


def create_app(engine: RecommendationEngine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine
        if app.state.engine is None:
            artifacts = Path(os.environ.get("MIND_ARTIFACTS", "artifacts"))
            if artifacts.exists():
                app.state.engine = RecommendationEngine(artifacts)
        yield
        if app.state.engine is not None and hasattr(app.state.engine, "index"):
            app.state.engine.index.close()

    app = FastAPI(title="MIND Two-Stage Recommender", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_ready": app.state.engine is not None}

    @app.post("/v1/recommend")
    def recommend(request: RecommendRequest) -> dict:
        if app.state.engine is None:
            raise HTTPException(status_code=503, detail="model artifacts are not loaded")
        try:
            response = app.state.engine.recommend(tuple(request.history), request.k)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        logger.info(
            "recommend total_ms=%.3f retrieval_ms=%.3f reranking_ms=%.3f cache_hit=%s candidates=%d",
            response["latency_ms"]["total"],
            response["latency_ms"]["ann_retrieval"],
            response["latency_ms"]["reranking"],
            response["cache_hit"],
            response["candidate_count"],
        )
        return response

    return app


app = create_app()
