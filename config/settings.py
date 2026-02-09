"""Pydantic Settings for the RAG platform."""
from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Postgres
    postgres_host: str = Field(default="postgres", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_user: str = Field(default="rag", alias="POSTGRES_USER")
    postgres_password: str = Field(default="rag_secret", alias="POSTGRES_PASSWORD")
    postgres_db: str = Field(default="rag", alias="POSTGRES_DB")

    @property
    def postgres_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_url_sync(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    # MinIO
    minio_endpoint: str = Field(default="minio:9000", alias="MINIO_ENDPOINT")
    minio_access_key: str = Field(default="minioadmin", alias="MINIO_ACCESS_KEY")
    minio_secret_key: str = Field(default="minioadmin", alias="MINIO_SECRET_KEY")
    minio_bucket: str = Field(default="rag-docs", alias="MINIO_BUCKET")
    minio_secure: bool = Field(default=False, alias="MINIO_SECURE")

    # Embeddings
    embedding_base_url: str = Field(default="http://embeddings:8000/v1", alias="EMBEDDING_BASE_URL")
    embedding_model: str = Field(default="bge-m3", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=1024, alias="EMBEDDING_DIM")

    # Reranker
    reranker_base_url: str = Field(default="http://reranker:8000", alias="RERANKER_BASE_URL")
    reranker_model: str = Field(default="bge-reranker-base", alias="RERANKER_MODEL")
    reranker_enabled: bool = Field(default=True, alias="RERANKER_ENABLED")

    # LLM
    llm_base_url: str = Field(default="http://vllm:8000/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="Qwen/Qwen2.5-Instruct-7B", alias="LLM_MODEL")

    # FAISS / BM25
    faiss_index_path: str = Field(default="/data/faiss_index", alias="FAISS_INDEX_PATH")
    faiss_use_gpu: bool = Field(default=False, alias="FAISS_USE_GPU")
    bm25_index_path: str = Field(default="/data/bm25_index", alias="BM25_INDEX_PATH")

    # Chunking
    chunk_parent_size_min: int = Field(default=2000, alias="CHUNK_PARENT_SIZE_MIN")
    chunk_parent_size_max: int = Field(default=4000, alias="CHUNK_PARENT_SIZE_MAX")
    chunk_child_size_min: int = Field(default=400, alias="CHUNK_CHILD_SIZE_MIN")
    chunk_child_size_max: int = Field(default=800, alias="CHUNK_CHILD_SIZE_MAX")

    # Retrieval
    rrf_k: int = Field(default=60, alias="RRF_K")
    rrf_dense_weight: float = Field(default=0.5, alias="RRF_DENSE_WEIGHT")
    rrf_sparse_weight: float = Field(default=0.5, alias="RRF_SPARSE_WEIGHT")
    retrieval_top_k: int = Field(default=200, alias="RETRIEVAL_TOP_K")
    rerank_top_n: int = Field(default=50, alias="RERANK_TOP_N")
    time_decay_halflife_hours: float = Field(default=24.0, alias="TIME_DECAY_HALFLIFE_HOURS")

    # App
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    request_id_header: str = Field(default="X-Request-ID", alias="REQUEST_ID_HEADER")

    # Optional: query rewrite from chat summary
    use_chat_summary_for_retrieval: bool = Field(default=True, alias="USE_CHAT_SUMMARY_FOR_RETRIEVAL")


@lru_cache
def get_settings() -> Settings:
    return Settings()
