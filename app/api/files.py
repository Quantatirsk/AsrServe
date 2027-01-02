"""File-only transcription. Parse multipart explicitly so removed fields cannot be ignored."""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from app.api.security import authorize
from app.backends.protocol import MODEL, BusyError, parse_language
from app.core.audio import MAX_UPLOAD, AudioError, TooLong, decode_audio
from app.core.transcript import payload, subtitles, transcribe, transcribe_with_diarization

router = APIRouter()
FORMATS = ("json", "verbose_json", "text", "srt", "vtt")
FIELDS = {"file", "language", "response_format", "model", "enable_speaker_diarization"}
SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "additionalProperties": False,
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "language": {"type": "string", "default": "auto"},
                        "response_format": {
                            "type": "string",
                            "enum": list(FORMATS),
                            "default": "json",
                        },
                        "model": {"type": "string", "enum": [MODEL]},
                        "enable_speaker_diarization": {"type": "boolean", "default": False},
                    },
                }
            }
        },
    }
}


class _UploadLimit(MultiPartException):
    pass


class _UploadParser(MultiPartParser):
    # python-multipart's finalize() can return even if the closing boundary
    # never arrived. Do not accept a completed file and ignore a cut-off field.
    complete = False

    def on_end(self):
        self.complete = True

    async def parse(self) -> FormData:
        try:
            form = await super().parse()
            if not self.complete:
                raise MultiPartException("Incomplete multipart form")
            return form
        except BaseException:
            # Starlette handles MultiPartException, but an upload may also end
            # in a client disconnect, parser error, timeout or cancellation.
            for spool in self._files_to_close_on_error:
                spool.close()
            raise


async def _multipart(request: Request) -> FormData:
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower()
        != "multipart/form-data"
    ):
        raise HTTPException(400, "Send multipart/form-data with a file")

    async def limited():
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > MAX_UPLOAD + (64 << 10):
                raise _UploadLimit("Upload too large")
            yield chunk

    parser = _UploadParser(
        request.headers, limited(), max_files=1, max_fields=8, max_part_size=4096
    )
    try:
        async with asyncio.timeout(120):
            return await parser.parse()
    except _UploadLimit as exc:
        raise HTTPException(413, "Upload exceeds 256 MiB") from exc
    except (MultipartParseError, MultiPartException, ValueError) as exc:
        raise HTTPException(400, "Invalid multipart upload, expected one file") from exc
    except TimeoutError as exc:
        raise HTTPException(408, "Upload timed out") from exc


def _parse_bool_field(raw: object, *, name: str) -> bool:
    if raw is None:
        return False
    if not isinstance(raw, str):
        raise HTTPException(400, f"{name} must be true or false")
    cleaned = raw.strip().lower()
    if cleaned in ("", "false", "0", "no", "off"):
        return False
    if cleaned in ("true", "1", "yes", "on"):
        return True
    raise HTTPException(400, f"{name} must be true or false")


def _options(form: FormData):
    unknown = set(form) - FIELDS
    if unknown:
        raise HTTPException(
            400,
            f"Unsupported field(s): {', '.join(sorted(unknown))[:128]}. "
            "Send only file, language, response_format, enable_speaker_diarization and optional model.",
        )
    if len(form) != len(form.multi_items()):
        raise HTTPException(400, "Duplicate form field")
    file = form.get("file")
    if not isinstance(file, UploadFile) or not file.size:
        raise HTTPException(400, "One non-empty file is required")
    if file.size > MAX_UPLOAD:
        raise HTTPException(413, "Upload exceeds 256 MiB")
    if form.get("model", MODEL) != MODEL:
        raise HTTPException(400, f"Only model={MODEL} is supported")
    fmt = form.get("response_format", "json")
    if fmt not in FORMATS:
        raise HTTPException(400, "Unsupported response_format")
    try:
        language = parse_language(form.get("language"))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    diarize = _parse_bool_field(
        form.get("enable_speaker_diarization"), name="enable_speaker_diarization"
    )
    return file, language, fmt, diarize


async def _process(
    request: Request, file: UploadFile, language: str | None, fmt: str, diarize: bool
):
    diarizer = getattr(request.app.state, "diarizer", None)
    if diarize and diarizer is None:
        raise HTTPException(503, "Speaker diarization is not configured on this server")

    decoding = asyncio.create_task(asyncio.to_thread(decode_audio, file.file, file.filename or ""))
    try:
        pcm = await asyncio.shield(decoding)
    except asyncio.CancelledError:
        # The converter may still be reading the spool. Keep its owner alive.
        await asyncio.gather(decoding, return_exceptions=True)
        raise
    except TooLong as exc:
        raise HTTPException(413, str(exc)) from exc
    except AudioError as exc:
        raise HTTPException(400, str(exc)) from exc

    short = fmt in ("srt", "vtt")
    file_clip_concurrency = request.app.state.settings.file_clip_concurrency
    speaker_spans = None
    if diarize:
        assert diarizer is not None
        segments, speaker_spans = await transcribe_with_diarization(
            request.app.state.scheduler,
            diarizer,
            pcm,
            language,
            short=short,
            max_concurrency=file_clip_concurrency,
        )
    else:
        segments = await transcribe(
            request.app.state.scheduler,
            pcm,
            language,
            short=short,
            max_concurrency=file_clip_concurrency,
        )

    if short:
        return PlainTextResponse(
            subtitles(segments, vtt=fmt == "vtt"),
            media_type="text/vtt" if fmt == "vtt" else "application/x-subrip",
        )
    result = payload(
        segments,
        len(pcm),
        language,
        fmt == "verbose_json",
        speaker_spans=speaker_spans,
        include_speakers=diarize,
    )
    return PlainTextResponse(result["text"]) if fmt == "text" else result


@router.post("/v1/audio/transcriptions", dependencies=[Depends(authorize)], openapi_extra=SCHEMA)
async def transcriptions(request: Request):
    if request.query_params:
        raise HTTPException(400, "Only multipart fields are supported")
    slots = request.app.state.file_slots
    if slots.locked():
        raise BusyError("File slots exhausted")
    async with slots:
        form = await _multipart(request)
        try:
            file, language, fmt, diarize = _options(form)
            job = asyncio.create_task(_process(request, file, language, fmt, diarize))
            # request.stream() has been drained, so the next ASGI event is disconnect.
            disconnect = asyncio.create_task(request.receive())
            try:
                done, _ = await asyncio.wait([job, disconnect], return_when=asyncio.FIRST_COMPLETED)
                if job in done:
                    return job.result()
                raise ClientDisconnect()
            finally:
                job.cancel()
                disconnect.cancel()
                await asyncio.gather(job, disconnect, return_exceptions=True)
        finally:
            await form.close()
