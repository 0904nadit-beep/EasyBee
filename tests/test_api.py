from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health_reports_service_status():
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_similarity_endpoint_accepts_supported_text_files():
    first = (
        b"Artificial intelligence is changing how students learn. "
        b"Teachers use digital tools to explain difficult ideas."
    )
    second = (
        b"Artificial intelligence is changing how students learn. "
        b"Schools use new technology in modern classrooms."
    )

    response = client.post(
        "/api/similarity",
        files={
            "document_a": ("first.txt", first, "text/plain"),
            "document_b": ("second.txt", second, "text/plain"),
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["result"]["similarity_percentage"] > 0


def test_external_search_requires_explicit_consent():
    response = client.post(
        "/api/plagiarism-check",
        files={
            "document": (
                "document.txt",
                b"A sufficiently long document used to confirm that "
                b"external searching requires consent before work starts.",
                "text/plain",
            )
        },
        data={"external_search_consent": "false"},
    )

    assert response.status_code == 400
    assert "requires your consent" in response.json()["detail"]


def test_similarity_endpoint_rejects_unsupported_file_type():
    response = client.post(
        "/api/similarity",
        files={
            "document_a": ("first.exe", b"content", "application/octet-stream"),
            "document_b": ("second.txt", b"another document", "text/plain"),
        },
    )

    assert response.status_code == 400
    assert "Unsupported format" in response.json()["detail"]


def test_request_body_limit_rejects_oversized_uploads():
    from backend.main import MAX_REQUEST_BODY_SIZE

    response = client.post(
        "/api/similarity",
        content=b"x" * (MAX_REQUEST_BODY_SIZE + 1),
        headers={
            "content-type": "application/octet-stream",
            "origin": "http://localhost:5500",
        },
    )

    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == "http://localhost:5500"


def test_production_cors_requires_exact_origins(monkeypatch):
    from backend import main

    monkeypatch.setattr(main, "IS_PRODUCTION", True)
    monkeypatch.delenv("EASYBEE_CORS_ORIGINS", raising=False)

    try:
        main.configured_origins()
        assert False, "Expected production CORS configuration to be required"
    except RuntimeError as error:
        assert "EASYBEE_CORS_ORIGINS" in str(error)

    monkeypatch.setenv(
        "EASYBEE_CORS_ORIGINS",
        "https://easybee.example,https://www.easybee.example",
    )
    assert main.configured_origins() == [
        "https://easybee.example",
        "https://www.easybee.example",
    ]

    monkeypatch.setenv("EASYBEE_CORS_ORIGINS", "http://easybee.example")
    try:
        main.configured_origins()
        assert False, "Expected production CORS to require HTTPS"
    except RuntimeError as error:
        assert "HTTPS" in str(error)

    monkeypatch.setenv("EASYBEE_CORS_ORIGINS", "*")
    try:
        main.configured_origins()
        assert False, "Expected wildcard CORS to be rejected"
    except RuntimeError as error:
        assert "'*'" in str(error)


def test_upload_rate_limit_returns_retry_after():
    import asyncio

    from backend.main import UploadRateLimitMiddleware

    async def ok_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = UploadRateLimitMiddleware(ok_app)
    middleware.limits["/api/similarity"] = 1
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/similarity",
        "client": ("192.0.2.10", 1234),
    }

    async def call_once():
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        await middleware(scope, receive, send)
        return sent

    first = asyncio.run(call_once())
    second = asyncio.run(call_once())

    assert first[0]["status"] == 200
    assert second[0]["status"] == 429
    assert dict(second[0]["headers"])[b"retry-after"]
