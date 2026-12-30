"""Gateway diarization port, in-process adapter, and speaker-aware segmentation."""

from .local import LocalDiarizer
from .protocol import Diarizer, DiarizerError, DiarizerStream, SpeakerSpan
from .segmentation import SpeakerCut, build_speaker_cuts

__all__ = [
    "Diarizer",
    "DiarizerError",
    "DiarizerStream",
    "LocalDiarizer",
    "SpeakerCut",
    "SpeakerSpan",
    "build_speaker_cuts",
]
