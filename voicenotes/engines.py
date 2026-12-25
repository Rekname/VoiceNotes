import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from voicenotes.audio import Chunk
from voicenotes.config import tr
from voicenotes.hub import (
    GIGAAM,
    PYANNOTE,
    SHERPA_SEGMENTATION,
    SPEAKER_EMBEDDING,
    WHISPER_SMALL,
    WHISPER_TURBO,
    Model,
)
from voicenotes.models import Segment, Turn

Progress = Callable[[float], None]


class Cancelled(Exception):
    pass


class CancelToken:
    def __init__(self, event: threading.Event | None = None):
        self._event = event if event is not None else threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise Cancelled


class Diarizer(Protocol):
    def diarize(
        self,
        audio: np.ndarray,
        num_speakers: int | None,
        max_speakers: int | None,
        progress: Progress,
        cancel: CancelToken,
    ) -> list[Turn]: ...


class Transcriber(Protocol):
    def detect_language(self, audio: np.ndarray, chunks: list[Chunk]) -> str: ...

    def transcribe(
        self,
        audio: np.ndarray,
        chunks: list[Chunk],
        language: str | None,
        progress: Progress,
        cancel: CancelToken,
    ) -> list[Segment]: ...


def cpu_threads() -> int:
    count = os.cpu_count() or 4
    return max(1, min(8, count // 2 if count > 4 else count))


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


LANGUAGES = ("auto", "ru", "en", "uk", "be", "kk", "de", "fr", "es", "it", "pt", "pl", "tr", "zh",
             "ja")


def language_name(code: str) -> str:
    return tr(f"languages.{code}") if code in LANGUAGES else code


@dataclass(frozen=True)
class EngineInfo:
    title: str
    models: tuple[Model, ...]
    factory: Callable[[Path, str], object]


def _gigaam(root: Path, device: str) -> Transcriber:
    from voicenotes.asr import GigaAMTranscriber

    return GigaAMTranscriber(GIGAAM.path(root), device)


def _whisper(model: Model):
    def factory(root: Path, device: str) -> Transcriber:
        from voicenotes.asr import WhisperTranscriber

        return WhisperTranscriber(model.path(root), device)

    return factory


def _pyannote(root: Path, device: str) -> Diarizer:
    from voicenotes.diar import PyannoteDiarizer

    return PyannoteDiarizer(PYANNOTE.path(root), device)


def _sherpa(root: Path, device: str) -> Diarizer:
    from voicenotes.diar import SherpaDiarizer

    return SherpaDiarizer(
        root / SHERPA_SEGMENTATION.assets[0].path, root / SPEAKER_EMBEDDING.assets[0].path
    )


TRANSCRIBERS = {
    "gigaam": EngineInfo("GigaAM-v3", (GIGAAM,), _gigaam),
    "whisper-small": EngineInfo("Whisper small", (WHISPER_SMALL,), _whisper(WHISPER_SMALL)),
    "whisper-large-v3-turbo": EngineInfo("Whisper large-v3-turbo", (WHISPER_TURBO,),
                                         _whisper(WHISPER_TURBO)),
}

DIARIZERS = {
    "pyannote": EngineInfo("pyannote community-1", (PYANNOTE,), _pyannote),
    "sherpa": EngineInfo("sherpa-onnx", (SHERPA_SEGMENTATION, SPEAKER_EMBEDDING), _sherpa),
}


def transcriber_key(language: str, whisper_size: str) -> str:
    if language == "ru":
        return "gigaam"
    key = f"whisper-{whisper_size}"
    return key if key in TRANSCRIBERS else "whisper-small"


def required_models(options: dict) -> list[Model]:
    asr = TRANSCRIBERS[transcriber_key(options["language"], options["whisper_model"])]
    diar = DIARIZERS[options["diarizer"]]
    return list(dict.fromkeys((*diar.models, *asr.models, SPEAKER_EMBEDDING)))
