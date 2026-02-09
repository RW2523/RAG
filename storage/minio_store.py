"""MinIO (S3-compatible) object storage for original files."""
import hashlib
from io import BytesIO
from typing import BinaryIO, Optional

from minio import Minio
from config import get_settings

_settings = get_settings()


def _client() -> Minio:
    host = _settings.minio_endpoint.replace("https://", "").replace("http://", "").split(":")[0]
    port = 9000
    if ":" in _settings.minio_endpoint.split("//")[-1]:
        port = int(_settings.minio_endpoint.split(":")[-1].split("/")[0])
    return Minio(
        f"{host}:{port}",
        access_key=_settings.minio_access_key,
        secret_key=_settings.minio_secret_key,
        secure=_settings.minio_secure,
    )


def ensure_bucket():
    client = _client()
    if not client.bucket_exists(_settings.minio_bucket):
        client.make_bucket(_settings.minio_bucket)


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def put_document(doc_id: str, content: bytes, content_hash_val: str, version: int = 1) -> str:
    """Store file; return object path."""
    ensure_bucket()
    path = f"docs/{doc_id}/v{version}_{content_hash_val[:16]}"
    client = _client()
    client.put_object(
        _settings.minio_bucket,
        path,
        BytesIO(content),
        length=len(content),
    )
    return path


def get_document(object_path: str) -> bytes:
    """Retrieve file by path."""
    client = _client()
    resp = client.get_object(_settings.minio_bucket, object_path)
    data = resp.read()
    resp.close()
    resp.release_conn()
    return data


def delete_document(object_path: str) -> None:
    client = _client()
    client.remove_object(_settings.minio_bucket, object_path)
