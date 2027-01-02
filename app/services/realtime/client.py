"""A bounded client for the private R2T2 service."""

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

import numpy as np
import requests
from requests.adapters import HTTPAdapter
import websockets
from websockets.exceptions import ConnectionClosed

from app.core.config import OFFLINE_MAX_SECONDS, settings

from .protocol import (
    MAX_CONTEXT_CHARACTERS,
    MODEL_ID,
    OFFLINE_MAX_SAMPLES,
    PROTOCOL_VERSION,
    SAMPLE_RATE,
    StreamError,
    get_offline_concurrency,
)

_SESSION_LOCK = threading.Lock()
_HTTP_SESSION: requests.Session | None = None
_HTTP_SESSION_POOL_SIZE = 0
_OFFLINE_SEMAPHORE: threading.BoundedSemaphore | None = None
_OFFLINE_SEMAPHORE_LIMIT = 0


def _get_offline_semaphore() -> threading.BoundedSemaphore:
    global _OFFLINE_SEMAPHORE, _OFFLINE_SEMAPHORE_LIMIT
    limit = get_offline_concurrency()
    with _SESSION_LOCK:
        if _OFFLINE_SEMAPHORE is None or _OFFLINE_SEMAPHORE_LIMIT != limit:
            _OFFLINE_SEMAPHORE = threading.BoundedSemaphore(limit)
            _OFFLINE_SEMAPHORE_LIMIT = limit
        return _OFFLINE_SEMAPHORE


def _get_http_session() -> requests.Session:
    global _HTTP_SESSION, _HTTP_SESSION_POOL_SIZE
    desired = max(32, get_offline_concurrency() * 2)
    with _SESSION_LOCK:
        if _HTTP_SESSION is None or _HTTP_SESSION_POOL_SIZE < desired:
            session = requests.Session()
            session.trust_env = False
            adapter = HTTPAdapter(
                pool_connections=desired,
                pool_maxsize=desired,
                max_retries=0,
            )
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            _HTTP_SESSION = session
            _HTTP_SESSION_POOL_SIZE = desired
        return _HTTP_SESSION


def endpoint(path, *, websocket=False):
    if not settings.R2T2_URL:
        raise StreamError(
            "realtime_unavailable", "Realtime service is not configured", 503
        )
    parts = urlsplit(settings.R2T2_URL)
    if (
        parts.scheme not in ("http", "https")
        or not parts.netloc
        or parts.query
        or parts.fragment
    ):
        raise StreamError(
            "realtime_unavailable", "Invalid realtime service configuration", 503
        )
    scheme = {"http": "ws", "https": "wss"}[parts.scheme] if websocket else parts.scheme
    return urlunsplit((scheme, parts.netloc, parts.path.rstrip("/") + path, "", ""))


def internal_headers():
    return (
        {"Authorization": f"Bearer {settings.R2T2_INTERNAL_TOKEN}"}
        if settings.R2T2_INTERNAL_TOKEN
        else {}
    )


def get_engine_capabilities() -> dict[str, object]:
    try:
        with urlopen(
            Request(endpoint("/v1/config"), headers=internal_headers()), timeout=5
        ) as response:
            data = response.read(65537)
        if len(data) > 65536:
            raise ValueError("Backend configuration exceeds response limit")
        result = json.loads(data)
        if (
            not isinstance(result, dict)
            or result.get("model") != MODEL_ID
            or result.get("sample_rate") != SAMPLE_RATE
            or result.get("protocol_version") != PROTOCOL_VERSION
            or result.get("offline_transcription") is not True
        ):
            raise ValueError("Backend protocol/model mismatch")
        return result
    except StreamError:
        raise
    except Exception as error:
        raise StreamError(
            "realtime_unavailable",
            "Shared R2T2 backend is unavailable or incompatible",
            503,
        ) from error


async def get_capabilities() -> dict[str, object]:
    return await asyncio.to_thread(get_engine_capabilities)


def transcribe_segment(audio: np.ndarray, context: str = "") -> str:
    if (
        audio.ndim != 1
        or not 0 < len(audio) <= OFFLINE_MAX_SAMPLES
        or not np.isfinite(audio).all()
    ):
        raise ValueError(
            f"Expected 1 sample to {OFFLINE_MAX_SECONDS} seconds of finite mono 16 kHz audio"
        )
    if len(context) > MAX_CONTEXT_CHARACTERS:
        raise ValueError(
            f"Transcription context exceeds {MAX_CONTEXT_CHARACTERS} characters"
        )
    url = endpoint("/v1/transcribe") + "?" + urlencode({"context": context})
    body = np.ascontiguousarray(audio, dtype="<f4").tobytes()
    headers = {**internal_headers(), "Content-Type": "application/octet-stream"}
    try:
        with _get_offline_semaphore():
            with _get_http_session().post(
                url,
                data=body,
                headers=headers,
                timeout=180,
                stream=True,
            ) as response:
                if response.status_code >= 400:
                    raise StreamError(
                        "upstream_error",
                        "Shared R2T2 transcription request failed",
                        response.status_code,
                    )
                chunks = bytearray()
                for chunk in response.iter_content(chunk_size=65536):
                    chunks.extend(chunk)
                    if len(chunks) > 1024 * 1024:
                        raise ValueError("Offline response exceeds response limit")
                payload = bytes(chunks)
        result = json.loads(payload)
        if (
            not isinstance(result, dict)
            or result.get("error")
            or not isinstance(result.get("text"), str)
        ):
            raise ValueError("Invalid offline response")
        return result["text"]
    except StreamError:
        raise
    except Exception as error:
        raise StreamError(
            "upstream_error", "Shared R2T2 transcription failed", 502
        ) from error


@asynccontextmanager
async def open_stream(config):
    connection = None
    try:
        connection = await websockets.connect(
            endpoint("/v1/stream", websocket=True),
            additional_headers=internal_headers(),
            open_timeout=5,
            close_timeout=3,
            ping_interval=10,
            ping_timeout=20,
            max_size=1024 * 1024,
            max_queue=8,
        )
        try:
            await connection.send(config.model_dump_json())
        except ConnectionClosed:
            # Admission can reject before our config write; recv still drains
            # the buffered error frame before surfacing the close handshake.
            pass
        ready = json.loads(await asyncio.wait_for(connection.recv(), 10))
        if ready.get("error"):
            raise StreamError(ready.get("code", "upstream_error"), ready["error"], 503)
        if (
            not ready.get("ready")
            or ready.get("model") != MODEL_ID
            or ready.get("protocol_version") != PROTOCOL_VERSION
        ):
            raise StreamError(
                "realtime_unavailable", "Realtime backend protocol mismatch", 503
            )
    except StreamError:
        if connection:
            await connection.close()
        raise
    except asyncio.CancelledError:
        if connection is not None:
            await connection.close()
        raise
    except Exception as error:
        if connection:
            await connection.close()
        raise StreamError(
            "realtime_unavailable", "Could not establish realtime session", 503
        ) from error
    try:
        yield connection, ready
    finally:
        await connection.close()


async def receive_event(connection, timeout=30):
    try:
        result = json.loads(await asyncio.wait_for(connection.recv(), timeout))
    except Exception as error:
        raise StreamError(
            "upstream_disconnected", "Realtime backend stopped responding", 502
        ) from error
    if result.get("error"):
        raise StreamError(result.get("code", "upstream_error"), result["error"], 502)
    return result
