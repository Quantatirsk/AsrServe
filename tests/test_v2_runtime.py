import asyncio
import hashlib
import plistlib
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from app.backends import assets, mlx
from app.backends.protocol import RATE, BackendError, BusyError, Clip, Hypothesis
from app.core.scheduler import Scheduler
from scripts import prepare_models


def clip(i=0, language=None):
    return Clip(i, 0, RATE, np.ones(RATE, dtype=np.float32), language)


def test_scheduler_priority_cancellation_and_fairness():
    async def scenario():
        calls = []
        arrived, release = asyncio.Event(), asyncio.Event()

        async def batch(clips):
            item = clips[0].id
            calls.append(item)
            if item == 0:
                arrived.set()
                await release.wait()
            return [Hypothesis(item, "ok")]

        scheduler = Scheduler(SimpleNamespace(decode_batch=batch), capacity=10)
        scheduler.start()
        try:
            first = asyncio.create_task(scheduler.decode([clip()]))
            await arrived.wait()
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            queued = [
                asyncio.create_task(scheduler.decode([clip(i)], priority=p))
                for i, p in enumerate(["offline", "preview"] + ["final"] * 8, 1)
            ]
            await asyncio.sleep(0)
            assert scheduler.pending == 10 and scheduler.active == 1 and calls == [0]
            with pytest.raises(BusyError):
                await scheduler.decode([clip(100)])
            queued[-1].cancel()
            await asyncio.sleep(0)
            assert scheduler.pending == 9
            release.set()
            await asyncio.wait_for(asyncio.gather(*queued[:-1]), 2)
            assert calls == [0, 3, 4, 5, 6, 7, 8, 1, 9, 2]
        finally:
            await scheduler.close()

    asyncio.run(scenario())


def test_cancel_http_preview_frees_worker_for_final():
    async def scenario():
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def batch(clips):
            if clips[0].id == 0:
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            return [Hypothesis(clips[0].id, "done")]

        scheduler = Scheduler(SimpleNamespace(decode_batch=batch), interruptible=True)
        scheduler.start()
        try:
            preview = asyncio.create_task(scheduler.decode([clip()], priority="preview"))
            await asyncio.wait_for(started.wait(), 2)
            preview.cancel()
            with pytest.raises(asyncio.CancelledError):
                await preview
            await asyncio.wait_for(cancelled.wait(), 2)
            result = await asyncio.wait_for(scheduler.decode([clip(1)], priority="final"), 2)
            assert result[0].text == "done"
            assert scheduler.active == 0
        finally:
            await scheduler.close()

    asyncio.run(scenario())


def test_malformed_result_does_not_break_next_request():
    async def scenario():
        results = iter(
            [
                [Hypothesis(3, "wrong id")],
                [Hypothesis(0, "\ufffd")],
                [],
                [Hypothesis(0, "bad", "length")],
                [Hypothesis(0, "ok")],
            ]
        )

        async def batch(clips):
            return next(results)

        scheduler = Scheduler(SimpleNamespace(decode_batch=batch))
        scheduler.start()
        try:
            for _ in range(4):
                with pytest.raises(BackendError):
                    await scheduler.decode([clip()], priority="final")
            assert (await scheduler.decode([clip()]))[0].text == "ok"
        finally:
            await scheduler.close()

    asyncio.run(scenario())


def test_worker_owns_model_even_after_disconnection(monkeypatch, tmp_path):
    seen = []

    class Engine:
        def __init__(self, root):
            seen.append(threading.get_ident())

        def transcribe_batch(self, clips):
            seen.append(threading.get_ident())
            return [Hypothesis(c.id, "a", "eos") for c in clips]

    monkeypatch.setattr(mlx, "Engine", Engine)
    monkeypatch.setattr(mlx, "verify", lambda root: None)

    async def run():
        backend = mlx.MlxBackend(tmp_path)
        await backend.start()
        try:
            assert await backend.healthy()
            await asyncio.gather(*(backend.decode_batch([clip(i)]) for i in range(4)))
        finally:
            await backend.close()
        assert not await backend.healthy()

    asyncio.run(run())
    assert len(seen) == 6 and len(set(seen)) == 1 and seen[0] != threading.get_ident()


def test_mlx_batch_token_semantics():
    engine = mlx.Engine.__new__(mlx.Engine)
    engine.mx = SimpleNamespace(async_eval=lambda *args: None)
    engine.template = ["<|{transcript_mode}|>", "<|{language}|>"]
    engine.auto = "unklang"
    engine.tokenizer = SimpleNamespace(
        token_to_id={"<|verbatim|>": 221, "<|unklang|>": 21}.get,
        decode=lambda tokens: "x" if tokens[0] != 3 else "",
    )
    engine.features = SimpleNamespace(extract=lambda pcm: (None, 100))

    def decode(prefix, encoded, max_new_tokens):
        assert prefix == [221, 21] and len(encoded) == 2 and max_new_tokens == 256
        return [prefix + [3], prefix + [4] * 256]

    engine.model = SimpleNamespace(
        encode=lambda mel, valid_len: [], batch_greedy_decode=decode, eos_token_id=3
    )
    assert engine.transcribe_batch([clip(3), clip(8)]) == [
        Hypothesis(3, "", "eos"),
        Hypothesis(8, "x", "length"),
    ]
    with pytest.raises(ValueError):
        engine.transcribe_batch([clip(0, "zh"), clip(1, "en")])


def test_missing_weights_no_network(tmp_path):
    with pytest.raises(RuntimeError, match="config.json"):
        assets.verify(tmp_path)
    with assets.model_lock(tmp_path), pytest.raises(RuntimeError, match="Another process"):
        with assets.model_lock(tmp_path):
            pytest.fail("lock reentered")


def test_resumable_download_and_digest(tmp_path, monkeypatch):
    name = "model.safetensors"
    value = b"abcd1234"
    for module in (assets, prepare_models):
        monkeypatch.setattr(module, "FILES", {name: (8, hashlib.sha256(value).hexdigest())})
    monkeypatch.setattr(prepare_models, "BLOCK", 4)
    (tmp_path / (name + ".partial")).write_bytes(value[:4])
    (tmp_path / f".{name}.4.ranges").write_text("0\n")
    from io import BytesIO

    def fetch(request, timeout):
        assert request.get_header("Range") == "bytes=4-7"
        out = BytesIO(value[4:])
        out.headers = {"Content-Range": "bytes 4-7/8"}
        return out

    monkeypatch.setattr(prepare_models, "urlopen", fetch)
    prepare_models.download(tmp_path, name)
    assets.verify(tmp_path)
    (tmp_path / name).write_bytes(b"wrongval")
    with pytest.raises(RuntimeError):
        assets.verify(tmp_path)


def test_launchagent_isolation():
    data = plistlib.loads(
        subprocess.check_output([sys.executable, "scripts/macos-service.py", "show"])
    )
    assert data["Label"] == "com.asrserve.cohere.dev"
    assert data["WorkingDirectory"].endswith("/AsrServe-v2-dev")
    assert data["EnvironmentVariables"] == {
        "ASR_BACKEND": "mlx",
        "HOST": "127.0.0.1",
        "PORT": "18003",
    }
