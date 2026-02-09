"""Request ID and structured logging middleware."""
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from config import get_settings

_settings = get_settings()


async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get(_settings.request_id_header) or str(uuid.uuid4())
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    response = await call_next(request)
    response.headers[_settings.request_id_header] = request_id
    return response
