# Production-Grade Open-Source RAG Platform

100% open-source RAG optimized for **NVIDIA DGX Spark** (GPU when available). Uses FAISS (GPU/CPU), Postgres, MinIO, BM25Okapi, and self-hosted embeddings, reranker, and LLM (vLLM).

## Architecture

- **Ingestion**: Multipart upload → parse (PDF, DOCX, PPTX, HTML, CSV/XLSX, images, audio/video) → adaptive chunking → batch embed → FAISS + BM25 + Postgres + MinIO.
- **Retrieval**: Query understanding → hybrid FAISS + BM25 → RRF merge → metadata/time filter → rerank → diversity & dedupe.
- **Answer**: Context build (parent expansion, citations) → grounded LLM (vLLM) → structured JSON with citations.

## Requirements

- Python 3.11+
- Docker & Docker Compose
- (Optional) NVIDIA GPU for vLLM and FAISS-GPU on DGX Spark

## Quick Start (DGX Spark / single node)

### 1. Clone and env

```bash
cd /path/to/rag1
cp .env.example .env
# Edit .env if needed (defaults work with docker-compose)
```

### 2. Run the full environment (Docker Compose)

```bash
docker compose up -d
```

This starts:

- **postgres** (5432)
- **minio** (9000, 9001)
- **embeddings** (8001) – OpenAI-compatible `/v1/embeddings` (sentence-transformers, e.g. bge-m3)
- **reranker** (8002) – `/rerank` (e.g. bge-reranker-base)
- **vllm** (8003) – OpenAI-compatible chat (e.g. Qwen2.5-Instruct-7B); **uses GPU** by default
- **backend** (8000) – FastAPI RAG API + **single-page test UI**

**Open the test UI in your browser:**  
**[http://localhost:8000](http://localhost:8000)** or **http://localhost:8000/app**

The UI lets you exercise all backend APIs from one page:
- **Ingest** – upload a file, then check task status by `task_id`
- **Stream ingest** – send transcript-style JSON events (text + timestamp)
- **Docs** – list documents, get doc detail by `doc_id`
- **Retrieve** – run a query and see ranked chunks + scores
- **Chat** – create a chat, send messages (non-stream or SSE stream)
- **Time query** – retrieve with “last N minutes” filter

On a machine **without GPU**, either:

- Use a CPU-only vLLM image/smaller model, or
- Temporarily comment out the `vllm` service and set `LLM_BASE_URL` to another OpenAI-compatible endpoint.

### 3. Wait for services

- Backend: `curl http://localhost:8000/health`
- vLLM (and embeddings/reranker) may take a few minutes to load models.

### 4. Ingest a file

```bash
curl -X POST http://localhost:8000/api/ingest -F "file=@/path/to/your/doc.pdf"
# => {"task_id": "..."}
curl http://localhost:8000/api/ingest/<task_id>
# => status, progress, doc_id
```

### 5. Query (retrieve + chat)

```bash
# Debug retrieval
curl -X POST http://localhost:8000/api/retrieve -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic?"}'

# Chat (creates chat if no chat_id)
curl -X POST http://localhost:8000/api/chat -H "Content-Type: application/json" \
  -d '{"message": "What is the main topic?"}'
# With existing chat:
curl -X POST http://localhost:8000/api/chat -H "Content-Type: application/json" \
  -d '{"chat_id": "<id>", "message": "Summarize."}'
```

### 6. Streaming text ingestion (e.g. transcripts)

```bash
curl -X POST http://localhost:8000/api/stream/ingest -H "Content-Type: application/json" \
  -d '[{"text": "Speaker A: Hello.", "timestamp": 0}, {"text": "Speaker B: Hi.", "timestamp": 30}]'
```

### 7. Time-scoped query (e.g. “last 5 minutes”)

```bash
curl -X POST http://localhost:8000/api/retrieve -H "Content-Type: application/json" \
  -d '{"query": "Summarize the last 5 minutes", "time_range_minutes_ago": 5}'
```

## Run the app locally (without Docker)

To run the backend (and UI) on your machine with local Postgres/MinIO or mocks:

```bash
cp .env.example .env
# Set POSTGRES_HOST=localhost, MINIO_ENDPOINT=localhost:9000 if running Postgres/MinIO locally
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** for the test UI.

## Run tests

```bash
pip install -r requirements.txt
pip install pytest pytest-asyncio  # dev deps
pytest tests/ -v
```

## Smoke test (no GPU)

```bash
# Start only postgres + minio + backend (no embeddings/reranker/vllm)
docker compose up -d postgres minio
# Run backend locally with mock or skip embedding/LLM
python -c "
from backend.main import app
from fastapi.testclient import TestClient
c = TestClient(app)
r = c.get('/health')
assert r.json() == {'status': 'ok'}
print('Health OK')
"
```

## Repository layout

```
backend/          # FastAPI app, routes, static test UI (backend/static/)
rag/              # Chunking, retrieval, context, answer
adapters/         # Parsers, OCR, ASR, embedding/rerank/LLM clients
storage/          # Postgres, MinIO, FAISS, BM25
services/         # Ingestion, retrieval, chat
db/               # Alembic migrations
docker/           # Dockerfiles (embeddings, reranker, backend)
tests/            # Pytest (chunking, RRF, time decay, dedupe, citations, FAISS)
scripts/          # demo.sh
```

## Configuration (.env)

See `.env.example`. Important:

- **POSTGRES_*** – metadata and chat storage
- **MINIO_*** – object storage
- **EMBEDDING_BASE_URL** – local embeddings server (e.g. `http://embeddings:8000/v1`)
- **RERANKER_BASE_URL** – local reranker (e.g. `http://reranker:8000`)
- **LLM_BASE_URL** – vLLM OpenAI-compatible API (e.g. `http://vllm:8000/v1`)
- **FAISS_INDEX_PATH**, **BM25_INDEX_PATH** – index persistence
- **FAISS_USE_GPU** – set `true` on DGX Spark for FAISS GPU

## Push to GitHub

After creating a new repository on GitHub (do not add a README or .gitignore), run:

```bash
git remote add origin https://github.com/YOUR_USERNAME/rag1.git
git branch -M main
git push -u origin main
```

Or with SSH: `git remote add origin git@github.com:YOUR_USERNAME/rag1.git`

## License

Use and modify as needed; dependencies follow their respective licenses.
