import importlib
import logging
import multiprocessing as mp
import os
import queue
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from voicenotes.audio import SAMPLE_RATE, build_paragraphs, frame_energy, load_audio, plan_chunks
from voicenotes.config import MAX_SPEAKERS, models_dir, setup_logging, tr
from voicenotes.diar import SPEECH_BUDGET, SherpaEmbedder, identify_speakers, speaker_intervals
from voicenotes.engines import DIARIZERS, TRANSCRIBERS, Cancelled, CancelToken, transcriber_key
from voicenotes.hub import SPEAKER_EMBEDDING
from voicenotes.models import Speaker, Transcript, Turn, default_speaker_name

log = logging.getLogger(__name__)

OFFLINE_ENV = {
    "PYANNOTE_METRICS_ENABLED": "false",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "TQDM_DISABLE": "1",
}


def _entry(target: str, payload: Any, events: mp.Queue, cancel_event) -> None:
    os.environ.update(OFFLINE_ENV)
    setup_logging("worker")
    module_name, func_name = target.split(":")
    try:
        func = getattr(importlib.import_module(module_name), func_name)
        result = func(payload, events.put, CancelToken(cancel_event))
        events.put({"type": "done", "result": result})
    except Cancelled:
        events.put({"type": "cancelled"})
    except Exception as e:
        log.exception("Ошибка в фоновой задаче %s", target)
        events.put({"type": "error", "message": str(e) or type(e).__name__,
                    "traceback": traceback.format_exc()})


class TaskProcess:
    def __init__(self, target: str, payload: Any):
        ctx = mp.get_context("spawn")
        self._events = ctx.Queue()
        self._cancel = ctx.Event()
        self._process = ctx.Process(
            target=_entry, args=(target, payload, self._events, self._cancel), daemon=True
        )
        self._finished = False
        self._cancel_at: float | None = None

    def start(self) -> None:
        self._process.start()

    def cancel(self) -> None:
        if self._finished or self._cancel_at is not None:
            return
        self._cancel_at = time.monotonic()
        self._cancel.set()

    def poll(self) -> list[dict]:
        if self._finished:
            return []
        alive = self._process.is_alive()
        if self._cancel_at is not None:
            if not alive:
                self._finished = True
                self._events.close()
                return [{"type": "cancelled"}]
            elapsed = time.monotonic() - self._cancel_at
            if elapsed >= 0.6:
                self._process.kill()
            elif elapsed >= 0.1:
                self._process.terminate()
            return []

        events: list[dict] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except (queue.Empty, EOFError, OSError):
                break
        if any(e["type"] in ("done", "error", "cancelled") for e in events):
            self._finished = True
            return events

        if not alive:
            self._finished = True
            code = self._process.exitcode
            hint = tr("errors.out_of_memory") if code and code < 0 else ""
            events.append({"type": "error", "message": tr("errors.crashed", code=code) + hint})
        return events

    def kill(self) -> None:
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=0.5)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=1)
        self._finished = True
        self._events.close()


Emit = Callable[[dict], None]

STAGES = [("decode", 0.02), ("diarize", 0.33), ("asr", 0.55), ("identify", 0.10)]


@dataclass
class JobSpec:
    audio_path: str
    language: str = "ru"
    whisper_model: str = "small"
    diarizer: str = "pyannote"
    num_speakers: int = 0
    max_speakers: int = MAX_SPEAKERS
    device: str = "auto"
    identify: bool = True
    profiles: dict[int, list[float]] = field(default_factory=dict)
    profile_names: dict[int, str] = field(default_factory=dict)


class StageReporter:
    def __init__(self, emit: Emit):
        self.emit = emit
        self.timings: dict[str, float] = {}
        self._stage = ""
        self._started = 0.0
        self._last = 0.0

    def start(self, key: str, detail: str = "") -> Callable[[float], None]:
        self.stop()
        self._stage, self._started = key, time.monotonic()
        index = [k for k, _ in STAGES].index(key)
        weight = STAGES[index][1]
        offset = sum(w for _, w in STAGES[:index])
        self.emit({"type": "stage", "stage": key, "title": tr(f"stages.{key}"), "detail": detail})
        self.emit({"type": "progress", "stage": key, "value": 0.0, "overall": offset})

        def progress(value: float) -> None:
            now = time.monotonic()
            if value < 1.0 and now - self._last < 0.2:
                return
            self._last = now
            value = max(0.0, min(1.0, value))
            self.emit({"type": "progress", "stage": key, "value": value,
                       "overall": offset + weight * value})

        return progress

    def stop(self) -> None:
        if self._stage:
            self.timings[self._stage] = time.monotonic() - self._started
            self._stage = ""


def _relabel(turns: list[Turn]) -> list[Turn]:
    mapping: dict[str, str] = {}
    for t in sorted(turns, key=lambda t: t.start):
        if t.speaker not in mapping:
            mapping[t.speaker] = f"S{len(mapping)}"
    return [Turn(t.start, t.end, mapping[t.speaker]) for t in turns]


def run(spec: JobSpec, emit: Emit, cancel: CancelToken) -> dict:
    root = models_dir()
    stages = StageReporter(emit)

    progress = stages.start("decode")
    audio = load_audio(spec.audio_path)
    duration = len(audio) / SAMPLE_RATE
    progress(1.0)
    cancel.check()

    diar_info = DIARIZERS[spec.diarizer]
    progress = stages.start("diarize", diar_info.title)
    diarizer = diar_info.factory(root, spec.device)
    turns = diarizer.diarize(audio, spec.num_speakers or None,
                             None if spec.num_speakers else spec.max_speakers, progress, cancel)
    del diarizer
    turns = _relabel(turns or [Turn(0.0, duration, "S0")])
    progress(1.0)
    cancel.check()

    asr_info = TRANSCRIBERS[transcriber_key(spec.language, spec.whisper_model)]
    progress = stages.start("asr", asr_info.title)
    transcriber = asr_info.factory(root, spec.device)
    chunks = plan_chunks(turns, frame_energy(audio), duration)
    language = spec.language
    if language == "auto":
        language = transcriber.detect_language(audio, chunks)
        emit({"type": "language", "language": language})
    pieces = transcriber.transcribe(audio, chunks, language, progress, cancel)
    del transcriber
    cancel.check()

    progress = stages.start("identify")
    keys = sorted({t.speaker for t in turns}, key=lambda k: int(k[1:]))
    speakers = {k: Speaker(k, default_speaker_name(i), i) for i, k in enumerate(keys)}
    embedder = SherpaEmbedder(root / SPEAKER_EMBEDDING.assets[0].path)
    for i, key in enumerate(keys):
        cancel.check()
        vector = embedder.speaker_embedding(audio, speaker_intervals(key, pieces)
                                            or speaker_intervals(key, turns))
        if vector is not None:
            speakers[key].embedding = vector.tolist()
        progress((i + 1) / len(keys))

    if spec.identify and spec.profiles:
        profiles = {int(pid): v for pid, v in spec.profiles.items()}
        identify_speakers(speakers, profiles, spec.profile_names)
    stages.stop()

    transcript = Transcript(
        language=language,
        duration=duration,
        segments=build_paragraphs(pieces),
        speakers=speakers,
        turns=turns,
        asr=asr_info.title,
        diarizer=diar_info.title,
        timings=stages.timings.copy(),
    )
    log.info("Обработка завершена за %s", {k: round(v, 1) for k, v in stages.timings.items()})
    return {"transcript": transcript.to_dict(), "timings": stages.timings}


def run_job(payload: dict, emit: Emit, cancel: CancelToken) -> dict:
    return run(JobSpec(**payload), emit, cancel)


def speaker_embedding(payload: dict, emit, cancel: CancelToken) -> dict:
    intervals = [(float(a), float(b)) for a, b in payload["intervals"]]
    audio = load_audio(payload["audio_path"])
    cancel.check()
    embedder = SherpaEmbedder(models_dir() / SPEAKER_EMBEDDING.assets[0].path)
    vector = embedder.speaker_embedding(audio, intervals)
    if vector is None:
        raise ValueError(tr("errors.short_speech"))
    seconds = min(SPEECH_BUDGET, sum(b - a for a, b in intervals))
    return {"embedding": vector.tolist(), "seconds": seconds}
