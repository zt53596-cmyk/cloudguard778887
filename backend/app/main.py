"""FastAPI entry point. Start it with:  uvicorn app.main:app"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings
from app.routes import health, predict
from app.services.model_service import ModelService


def create_app():
    settings = Settings.from_env()
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app):
        # Runs once when the server starts: load the model into memory.
        service = ModelService(settings.model_path, settings.decision_threshold)
        service.load()
        app.state.model_service = service
        yield

    app = FastAPI(
        title="CloudGuard AI",
        description="Educational predictive maintenance demo. Not validated for industrial use.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(health.router)
    app.include_router(predict.router)
    return app


app = create_app()
