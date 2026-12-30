"""Exercise an already running v2 gateway with a user-selected recording, without printing speech."""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np
import websockets

from app.backends.protocol import RATE, parse_language
from app.core.audio import decode_audio
from app.realtime.events import join_delta


async def smoke(url: str, path: Path, language: str, realtime: bool):
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.query
        or parsed.fragment
        or parsed.username
    ):
        raise ValueError("Specify an HTTP(S) base URL without credentials or query")
    if parsed.hostname not in ("127.0.0.1", "localhost", "::1") and parsed.scheme != "https":
        raise ValueError("Use HTTPS for a non-local server")
    key = os.getenv("API_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    parse_language(language)
    async with httpx.AsyncClient(
        base_url=url, headers=headers, trust_env=False, timeout=300
    ) as client:
        info = (await client.get("/health")).raise_for_status().json()
        print("Backend:", info["backend"], info["version"])
        start = time.monotonic()
        with path.open("rb") as f:
            response = await client.post(
                "/v1/audio/transcriptions",
                files={"file": (path.name, f)},
                data={"language": language, "response_format": "verbose_json"},
            )
        result = response.raise_for_status().json()
        elapsed = time.monotonic() - start
        cursor = 0
        for seg in result["segments"]:
            if seg["start"] != cursor or not 0 < seg["end"] - cursor <= 30.000001:
                raise ValueError("Gap, overlap or invalid segment")
            cursor = seg["end"]
        if not cursor or cursor != result["duration"] or not result["text"].strip():
            raise ValueError("Expected a complete, non-empty transcript of speech")
        print(
            f"File: {cursor:.3f}s, {len(result['segments'])} segments, {len(result['text'])} characters, {cursor / elapsed:.1f}x"
        )
    if not realtime:
        return
    with path.open("rb") as f:
        pcm = decode_audio(f, path.name)
    raw = np.clip(np.rint(pcm * 32768), -32768, 32767).astype("<i2").tobytes()
    endpoint = parsed._replace(
        scheme="wss" if parsed.scheme == "https" else "ws",
        path=parsed.path.rstrip("/") + "/v1/stream",
    ).geturl()
    async with websockets.connect(endpoint, additional_headers=headers, proxy=None) as ws:
        await ws.send(json.dumps({"language": language}))
        if json.loads(await asyncio.wait_for(ws.recv(), 10))["type"] != "ready":
            raise RuntimeError("WebSocket rejected")
        start = time.monotonic()

        async def send():
            for pos in range(0, len(raw), 3200):
                await asyncio.sleep(
                    max(0, start + min(pos + 3200, len(raw)) / (2 * RATE) - time.monotonic())
                )
                await ws.send(raw[pos : pos + 3200])
            await ws.send("end")

        sender = asyncio.create_task(send())
        seen = set()
        speakers = 0
        text = ""
        first = None
        try:
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), max(60, cursor + 30)))
                kind = event["type"]
                if kind == "error":
                    raise RuntimeError(event["code"])
                if kind == "done":
                    if not seen or text != event["text"]:
                        raise ValueError("Missing or inconsistent finals")
                    await sender
                    summary = (
                        f"1x replay: {len(seen)} finals, first preview after {first}s from file start"
                        if first
                        else f"1x replay: {len(seen)} finals, no preview"
                    )
                    if speakers:
                        summary += f", {speakers} speaker events"
                    print(summary)
                    return
                if kind == "speaker":
                    if event["id"] not in seen:
                        raise ValueError("Speaker arrived before final")
                    speakers += 1
                    continue
                if event["id"] in seen:
                    raise ValueError("Event arrived after final")
                if kind == "partial" and first is None and event["text"]:
                    first = round(time.monotonic() - start, 3)
                if kind == "final":
                    seen.add(event["id"])
                    text += join_delta(text, event["text"])
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18003")
    parser.add_argument("--language", default="auto")
    parser.add_argument(
        "--realtime", action="store_true", help="Also replay at original speed over /v1/stream"
    )
    args = parser.parse_args()
    asyncio.run(smoke(args.url, args.file, args.language, args.realtime))
