from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = BASE_DIR.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

sys.path.insert(0, str(BASE_DIR))

from src.api.routes import router as api_router  # noqa: E402
from src.api.advanced_routes import router as advanced_router  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("legal-knowledge-graph-rag")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting Legal Case Law Analysis API")
    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.opencode.ai/v1")
    model = os.getenv("OPENAI_MODEL", "deepseek-v4-pro")

    if not api_key:
        logger.warning("OPENAI_API_KEY not set in .env")
    app.state.openai_client = OpenAI(api_key=api_key, base_url=base_url)
    app.state.model = model
    app.state.graph = None
    logger.info("OpenAI client initialized (base_url=%s, model=%s)", base_url, model)
    yield
    logger.info("Shutting down Legal Case Law Analysis API")


app = FastAPI(
    title="Legal Case Law Analysis API",
    description="Agentic RAG system that builds knowledge graphs from legal documents (case law, statutes, regulations) and answers legal research questions by traversing citation chains, precedent trees, and statutory relationships.",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_id(request: Request, call_next: callable) -> Response:
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()
    response: Response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Request-ID"] = request_id
    logger.info("%s %s — %d (%.3fs)", request.method, request.url.path, response.status_code, elapsed)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


@app.get("/health")
async def health_check() -> dict:
    return {"status": "healthy", "service": "legal-case-law-analysis"}


app.include_router(api_router)
app.include_router(advanced_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
