"""FastAPI app: health, metrics, API routes, static UI."""
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from prometheus_client import make_asgi_app

from config import get_settings
from storage.postgres import init_db
from storage.minio_store import ensure_bucket
from backend.routes import ingest, docs, retrieve, chat
from backend.middleware import request_id_middleware

_settings = get_settings()
logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    ensure_bucket()
    yield
    # shutdown


app = FastAPI(
    title="RAG Platform",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.middleware("http")(request_id_middleware)

# Mount Prometheus metrics at /metrics
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Routes
app.include_router(ingest.router, prefix="/api", tags=["ingest"])
app.include_router(docs.router, prefix="/api", tags=["docs"])
app.include_router(retrieve.router, prefix="/api", tags=["retrieve"])
app.include_router(chat.router, prefix="/api", tags=["chat"])

# Static UI (single-page app to test all APIs)
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def root():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/app")
    async def app_ui():
        return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    return {"status": "ready"}
