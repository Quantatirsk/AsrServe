"""Only same-origin browsers and non-browser clients; never accept keys in the URL."""

from secrets import compare_digest

from fastapi import HTTPException, Request, WebSocket
from starlette.requests import HTTPConnection


def _check(conn: HTTPConnection, key: str | None) -> None:
    origin = conn.headers.get("origin")
    if origin is not None:
        scheme = "https" if conn.scope["scheme"] in ("https", "wss") else "http"
        host = conn.headers.get("host", "")
        if origin.lower() != f"{scheme}://{host}".lower():
            raise ValueError("Cross-origin access denied")
        if not conn.app.state.settings.api_key and conn.url.hostname not in (
            "127.0.0.1",
            "localhost",
            "::1",
        ):
            raise ValueError("Configure API_KEY for non-local browser access")
    expected = conn.app.state.settings.api_key
    if expected:
        scheme, _, token = conn.headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer":
            key = token.strip()
        if not isinstance(key, str) or not compare_digest(key.encode(), expected.encode()):
            raise ValueError("Invalid or missing API key")


def check_socket(ws: WebSocket, api_key: str | None = None) -> None:
    _check(ws, api_key)


def authorize(request: Request) -> None:
    try:
        _check(request, None)
    except ValueError as exc:
        raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc
