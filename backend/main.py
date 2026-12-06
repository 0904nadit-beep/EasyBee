
import asyncio
import os
import logging
import time
from collections import deque
from urllib.parse import urlsplit

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
)

from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.document_reader import extract_text
from backend.similarity import compare_documents
from backend.external_plagiarism import check_external_sources


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

API_VERSION = "2.1.0"
IS_PRODUCTION = os.getenv("EASYBEE_ENVIRONMENT", "development").lower() == "production"
logger = logging.getLogger("easybee.api")

app = FastAPI(
    title="EasyBee API",
    description=(
        "EasyBee document similarity, external plagiarism "
        "discovery and analysis engine."
    ),
    version=API_VERSION,
    docs_url=None if IS_PRODUCTION else "/docs",
    redoc_url=None if IS_PRODUCTION else "/redoc",
    openapi_url=None if IS_PRODUCTION else "/openapi.json",
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

def configured_origins() -> list[str]:
    """Return exact browser origins allowed to call this API."""
    configured = os.getenv("EASYBEE_CORS_ORIGINS", "")
    production_origins = [
        origin.strip().rstrip("/")
        for origin in configured.split(",")
        if origin.strip()
    ]
    if any(origin == "*" for origin in production_origins):
        raise RuntimeError("EASYBEE_CORS_ORIGINS must not contain '*'.")

    for origin in production_origins:
        parsed = urlsplit(origin)
        if (
            not parsed.scheme
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise RuntimeError(
                "EASYBEE_CORS_ORIGINS entries must be plain origins "
                "such as https://example.com."
            )
        if IS_PRODUCTION and parsed.scheme != "https":
            raise RuntimeError(
                "Production CORS origins must use HTTPS."
            )

    if IS_PRODUCTION:
        if not production_origins:
            raise RuntimeError(
                "Set EASYBEE_CORS_ORIGINS to the exact deployed frontend origin(s)."
            )
        return list(dict.fromkeys(production_origins))

    return list(dict.fromkeys([
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        *production_origins,
    ]))


MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_REQUEST_BODY_SIZE = 21 * 1024 * 1024
MAX_CONCURRENT_UPLOADS = max(
    1,
    int(os.getenv("EASYBEE_MAX_CONCURRENT_UPLOADS", "4")),
)


class RequestBodyLimitMiddleware:
    """Reject oversized request bodies before multipart parsing."""

    def __init__(self, app, maximum_bytes: int):
        self.app = app
        self.maximum_bytes = maximum_bytes
        self.capacity = asyncio.Semaphore(MAX_CONCURRENT_UPLOADS)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        async with self.capacity:
            await self._process_post(scope, receive, send)

    async def _process_post(self, scope, receive, send):

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                declared_length = int(content_length)
            except ValueError:
                declared_length = None
            if declared_length is not None and declared_length > self.maximum_bytes:
                await self._too_large(send)
                return

        body_parts = []
        total_bytes = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue

            body = message.get("body", b"")
            total_bytes += len(body)
            if total_bytes > self.maximum_bytes:
                await self._too_large(send)
                return
            body_parts.append(body)
            if not message.get("more_body", False):
                break

        complete_body = b"".join(body_parts)
        body_sent = False

        async def replay_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": complete_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)

    @staticmethod
    async def _too_large(send):
        body = b'{"detail":"Request body exceeds the 21 MB limit."}'
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})

app.add_middleware(RequestBodyLimitMiddleware, maximum_bytes=MAX_REQUEST_BODY_SIZE)


class UploadRateLimitMiddleware:
    """Apply per-client rolling-window limits to upload endpoints."""

    WINDOW_SECONDS = 60.0

    def __init__(self, app):
        self.app = app
        self.limits = {
            "/api/similarity": max(
                1, int(os.getenv("EASYBEE_SIMILARITY_REQUESTS_PER_MINUTE", "10"))
            ),
            "/api/plagiarism-check": max(
                1, int(os.getenv("EASYBEE_EXTERNAL_REQUESTS_PER_MINUTE", "3"))
            ),
        }
        self.requests = {}
        self.request_count = 0

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        limit = self.limits.get(path)
        if scope.get("type") != "http" or scope.get("method") != "POST" or not limit:
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        client_ip = client[0] if client else "unknown"
        key = (client_ip, path)
        now = time.monotonic()
        timestamps = self.requests.setdefault(key, deque())

        while timestamps and now - timestamps[0] >= self.WINDOW_SECONDS:
            timestamps.popleft()

        self.request_count += 1
        if self.request_count % 128 == 0:
            self.requests = {
                existing_key: recent
                for existing_key, recent in self.requests.items()
                if recent and now - recent[-1] < self.WINDOW_SECONDS
            }

        if len(timestamps) >= limit:
            retry_after = max(
                1,
                int(self.WINDOW_SECONDS - (now - timestamps[0]) + 0.999),
            )
            body = b'{"detail":"Too many requests. Please wait before trying again."}'
            await send({
                "type": "http.response.start",
                "status": 429,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"retry-after", str(retry_after).encode("ascii")),
                ],
            })
            await send({"type": "http.response.body", "body": body})
            return

        timestamps.append(now)
        await self.app(scope, receive, send)


app.add_middleware(UploadRateLimitMiddleware)

# CORS must be outermost so browser clients can read rate and size errors.
app.add_middleware(
    CORSMiddleware,
    allow_origins=configured_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ============================================================
# BASIC ENDPOINTS
# ============================================================

@app.get("/")
def home():
    return {
        "name": "EasyBee",
        "version": API_VERSION,
        "status": "online",
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "service": "EasyBee API",
        "version": API_VERSION,
    }


# ============================================================
# DOCUMENT UPLOAD AND EXTRACTION
# ============================================================

async def read_uploaded_document(
    file: UploadFile,
    label: str,
) -> str:
    """
    Read and extract text from an uploaded document.

    Enforces the 10 MB upload limit before extraction.
    """

    if not file.filename:
        raise ValueError(
            f"{label} needs a filename."
        )

    if (
        file.size is not None
        and file.size > MAX_FILE_SIZE
    ):
        raise ValueError(
            f"{label} exceeds the 10 MB limit."
        )

    content = await file.read(
        MAX_FILE_SIZE + 1
    )

    if len(content) > MAX_FILE_SIZE:
        raise ValueError(
            f"{label} exceeds the 10 MB limit."
        )

    return extract_text(
        file.filename,
        content,
    )


# ============================================================
# DOCUMENT-TO-DOCUMENT SIMILARITY
# ============================================================

@app.post("/api/similarity")
async def document_similarity(
    document_a: UploadFile = File(...),
    document_b: UploadFile = File(...),
):
    """
    Compare two uploaded documents.

    This endpoint does not send document content
    to external search providers.
    """

    try:

        text_a = await read_uploaded_document(
            document_a,
            "Document A",
        )

        text_b = await read_uploaded_document(
            document_b,
            "Document B",
        )

        result = await run_in_threadpool(
            compare_documents,
            text_a,
            text_b,
        )

        return {
            "success": True,

            "documents": {
                "document_a": document_a.filename,
                "document_b": document_b.filename,
            },

            "result": result,
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:
        logger.exception("Unexpected error during document comparison")
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred "
                "while comparing documents."
            ),
        )

    finally:
        await document_a.close()
        await document_b.close()


# ============================================================
# EXTERNAL-SOURCE PLAGIARISM CHECK
# ============================================================

@app.post("/api/plagiarism-check")
async def external_plagiarism_check(
    document: UploadFile = File(...),

    # Users must explicitly agree before external searches.
    external_search_consent: bool = Form(False),

    # Search configuration.
    max_queries: int = Form(2),

    limit_per_provider: int = Form(3),

    max_source_comparisons: int = Form(4),
):
    """
    Search external sources and compare retrieved text
    against an uploaded document.

    Important:
        Document excerpts are sent to external search
        providers when the user gives consent.

    Returns:
        - Search queries.
        - Discovered external sources.
        - Source-by-source comparison results.
        - Matching passages and phrases.
        - Metadata-only references.
        - Provider errors.
    """

    try:

        # ----------------------------------------------------
        # 1. REQUIRE EXPLICIT CONSENT
        # ----------------------------------------------------

        if external_search_consent is not True:

            raise HTTPException(
                status_code=400,
                detail=(
                    "External search requires your consent. "
                    "Selected document excerpts will be sent "
                    "to external search providers."
                ),
            )

        # ----------------------------------------------------
        # 2. EXTRACT DOCUMENT TEXT
        # ----------------------------------------------------

        document_text = await read_uploaded_document(
            document,
            "Document",
        )

        # ----------------------------------------------------
        # 3. RUN EXTERNAL PLAGIARISM WORKFLOW
        # ----------------------------------------------------

        result = await check_external_sources(
            document_text=document_text,
            max_queries=max_queries,
            limit_per_provider=limit_per_provider,
            max_source_comparisons=max_source_comparisons,
        )

        # ----------------------------------------------------
        # 4. RETURN RESULTS
        # ----------------------------------------------------

        return {
            "success": True,

            "document": {
                "filename": document.filename,
                "extracted_characters": len(document_text),
            },

            "result": result,
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:
        logger.exception("Unexpected error during external source search")
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred "
                "during the external plagiarism check."
            ),
        )

    finally:
        await document.close()
