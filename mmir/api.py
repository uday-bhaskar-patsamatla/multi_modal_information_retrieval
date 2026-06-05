"""Async FastAPI HTTP API.

Endpoints:
- GET  /health     — index status + capability flags
- POST /search     — hybrid / text / dense / image / fused search
- POST /summarize  — multimodal RAG (requires MMIR_ANTHROPIC_API_KEY)
- GET  /image/{filename}  — serve a NIH X-ray inline
- GET  /metrics    — Prometheus exposition (disabled when MMIR_ENABLE_METRICS=false)

All compute-heavy work is run inside `asyncio.to_thread` so the event loop
never blocks under load.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import _runtime  # noqa: F401

from . import __version__
from .config import settings
from .exceptions import IndexNotBuiltError, MMIRError
from .logging_config import configure_logging, get_logger
from .retrieval.rag import RAGError, RAGUnavailable
from .schemas import HealthResponse, RAGRequest, RAGResponse, SearchRequest, SearchResult
from .service import MMIRService

log = get_logger(__name__)

_service: MMIRService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    global _service
    log.info("Initializing MMIR service…")
    _service = MMIRService.create(eager=True)
    _service.load_images()
    log.info("Ready — vector store=%s cache=%s rag=%s",
             settings.vector_store.value,
             "redis" if settings.redis_url else "lru",
             bool(settings.anthropic_api_key))
    yield
    log.info("Shutting down.")


app = FastAPI(
    title="MMIR",
    version=__version__,
    description=("Multimodal information retrieval over PubMed Central papers and "
                 "NIH chest X-ray images, with Prometheus telemetry and a "
                 "Claude-backed RAG synthesis endpoint."),
    lifespan=lifespan,
)


def _svc() -> MMIRService:
    if _service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return _service


# --------------------------------------------------------- exception handlers


@app.exception_handler(IndexNotBuiltError)
async def _index_not_built(_request: Request, exc: IndexNotBuiltError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"error": str(exc)})


@app.exception_handler(RAGUnavailable)
async def _rag_unavailable(_request: Request, exc: RAGUnavailable) -> JSONResponse:
    return JSONResponse(status_code=503, content={"error": str(exc)})


@app.exception_handler(RAGError)
async def _rag_error(_request: Request, exc: RAGError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"error": str(exc)})


@app.exception_handler(MMIRError)
async def _mmir_error(_request: Request, exc: MMIRError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"error": str(exc)})


# --------------------------------------------------------- routes


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return _svc().health()


@app.post("/search", response_model=SearchResult)
async def search(request: SearchRequest) -> SearchResult:
    return await _svc().asearch(request)


@app.post("/summarize", response_model=RAGResponse)
async def summarize(request: RAGRequest) -> RAGResponse:
    return await _svc().asummarize(request)


@app.get("/image/{filename}")
async def get_image(filename: str) -> FileResponse:
    svc = _svc()
    img = svc._image_lookup.get(filename) if hasattr(svc, "_image_lookup") else None
    if img is None or not Path(img.path).exists():
        raise HTTPException(status_code=404, detail=f"image not found: {filename}")
    return FileResponse(img.path, media_type="image/png")


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    """Prometheus exposition format. Scrape every 15s."""
    if not settings.enable_metrics:
        raise HTTPException(status_code=404, detail="metrics disabled")
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
