FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional: faiss-gpu for DGX
# RUN pip install --no-cache-dir faiss-gpu

COPY config /app/config
COPY storage /app/storage
COPY rag /app/rag
COPY adapters /app/adapters
COPY services /app/services
COPY backend /app/backend
COPY db /app/db

ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
