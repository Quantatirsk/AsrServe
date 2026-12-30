"""Gateway diarization port, adapters, and speaker-aware segmentation."""

from .http_client import HttpDiarizer
from .protocol import Diarizer, DiarizerError, DiarizerStream, SpeakerSpan
from .segmentation import SpeakerCut, build_speaker_cuts

__all__ = [
    "Diarizer",
    "DiarizerError",
    "DiarizerStream",
    "HttpDiarizer",
    "SpeakerCut",
    "SpeakerSpan",
    "build_speaker_cuts",
]
