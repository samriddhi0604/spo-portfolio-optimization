"""FastAPI application entrypoint for SPO portfolio optimizer."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from routes.api import api_router
from utils.logger import configure_logging

configure_logging(logging.DEBUG if settings.DEBUG else logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Application lifespan handler for startup/shutdown hooks."""
    logging.getLogger(__name__).info("SPO Portfolio Optimizer API started")
    yield


app = FastAPI(title="SPO Portfolio Optimizer", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")


@app.get("/")
async def root() -> dict[str, str]:
    """Service root endpoint."""
    return {"service": "spo-portfolio-optimizer", "status": "running"}


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Fallback error handler for uncaught exceptions."""
    logging.getLogger(__name__).exception("Unhandled server exception", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
