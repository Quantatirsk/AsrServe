"""Decode once, on a worker. File and stream offsets use the same 16 kHz clock."""

import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

from app.backends.protocol import RATE

MAX_SECONDS = 3600
MAX_UPLOAD = 256 << 20


class AudioError(Exception):
    pass


class TooLong(AudioError):
    pass


def _read_pcm(source: BinaryIO) -> np.ndarray | None:
    try:
        with wave.open(source, "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                return None
            n = wav.getnframes()
            if n > MAX_SECONDS * RATE:
                raise TooLong("Decoded audio exceeds one hour")
            raw = wav.readframes(n)
            if not n or len(raw) != 2 * n:
                raise AudioError("Empty or truncated PCM audio")
            return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    except (wave.Error, EOFError):
        return None


def _convert(source: Path, output: Path):
    if sys.platform == "darwin":
        cmd = [
            "/usr/bin/afconvert",
            "-f",
            "WAVE",
            "-d",
            f"LEI16@{RATE}",
            "-c",
            "1",
            str(source),
            str(output),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "wav,mp3,flac,aac,mov,matroska,webm,ogg,aiff,asf,mp4,m4a,3gp,3g2,mj2,amr",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-t",
            str(MAX_SECONDS + 1),
            "-vn",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output),
        ]
    deadline = time.monotonic() + 120
    try:
        with subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ) as proc:
            try:
                while proc.poll() is None:
                    if time.monotonic() > deadline:
                        raise AudioError("Audio conversion timed out")
                    if output.exists() and output.stat().st_size > MAX_SECONDS * RATE * 2 + 65536:
                        raise TooLong("Decoded audio exceeds one hour")
                    try:
                        proc.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        continue
                if proc.returncode or not output.is_file():
                    raise AudioError("Unsupported or corrupt audio; try a PCM WAV file")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    except FileNotFoundError as exc:
        raise AudioError("Required audio converter unavailable") from exc


def decode_audio(source: BinaryIO, filename: str) -> np.ndarray:
    source.seek(0)
    pcm = _read_pcm(source)
    if pcm is not None:
        return pcm
    suffix = Path(filename).suffix.lower()
    if not (1 < len(suffix) <= 8 and suffix[1:].isascii() and suffix[1:].isalnum()):
        suffix = ".bin"
    with tempfile.TemporaryDirectory(prefix="asr-v2-") as directory:
        path = Path(directory) / ("input" + suffix)
        source.seek(0)
        with path.open("wb") as dst:
            shutil.copyfileobj(source, dst, length=1 << 20)
        output = Path(directory) / "audio.wav"
        _convert(path, output)
        with output.open("rb") as f:
            pcm = _read_pcm(f)
        if pcm is None:
            raise AudioError("Could not normalize to mono PCM16")
        return pcm
