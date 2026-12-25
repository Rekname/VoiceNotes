from difflib import SequenceMatcher
from itertools import chain
from pathlib import Path
from typing import BinaryIO

import av
import numpy as np

from voicenotes.config import tr
from voicenotes.models import Segment, Turn, Word, estimate_words

SAMPLE_RATE = 16000
SUPPORTED_EXTENSIONS = (
    ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".wma", ".webm", ".mp4", ".mkv",
)


class AudioError(RuntimeError):
    pass


def load_audio(source: str | Path | BinaryIO, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    if not hasattr(source, "read") and not Path(source).is_file():
        raise AudioError(tr("errors.audio_missing"))
    try:
        container = av.open(source if hasattr(source, "read") else str(source))
    except (av.FFmpegError, OSError) as e:
        raise AudioError(tr("errors.open_audio")) from e

    with container:
        if not container.streams.audio:
            raise AudioError(tr("errors.no_audio_stream"))
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
        chunks: list[np.ndarray] = []
        try:
            for frame in chain(container.decode(stream), [None]):
                chunks.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(frame))
        except av.FFmpegError as e:
            if not chunks:
                raise AudioError(tr("errors.decode")) from e

    if not chunks:
        raise AudioError(tr("errors.empty_audio"))
    audio = np.concatenate(chunks).astype(np.float32, copy=False)
    np.clip(audio, -1.0, 1.0, out=audio)
    return audio


def probe_duration(path: str | Path) -> float:
    try:
        with av.open(str(path)) as container:
            if container.duration:
                return container.duration / av.time_base
            stream = container.streams.audio[0]
            if stream.duration and stream.time_base:
                return float(stream.duration * stream.time_base)
    except (av.FFmpegError, OSError, IndexError):
        pass
    return 0.0


def frame_energy(audio: np.ndarray, frame: int = 320) -> np.ndarray:
    n = len(audio) // frame
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = audio[: n * frame].reshape(n, frame)
    return np.sqrt(np.mean(frames * frames, axis=1))


GRID = 0.01


Chunk = Turn


def exclusive_turns(turns: list[Turn], duration: float) -> list[Turn]:
    if not turns:
        return []
    n = int(np.ceil(duration / GRID)) + 1
    owner = np.full(n, -1, dtype=np.int32)
    ordered = sorted(turns, key=lambda t: t.start)
    labels = sorted({t.speaker for t in ordered})
    index = {s: i for i, s in enumerate(labels)}
    for t in ordered:
        a = max(0, int(round(t.start / GRID)))
        b = min(n, int(round(t.end / GRID)))
        owner[a:b] = index[t.speaker]

    result: list[Turn] = []
    change = np.flatnonzero(np.diff(owner)) + 1
    bounds = np.concatenate(([0], change, [n]))
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        label = owner[a]
        if label >= 0:
            result.append(Turn(a * GRID, min(b * GRID, duration), labels[label]))
    return result


def _split_point(energy: np.ndarray, frame: float, start: float, lo: float, hi: float) -> float:
    a = int((lo - start) / frame)
    b = int((hi - start) / frame)
    window = energy[a:b]
    if len(window) == 0:
        return hi
    kernel = np.ones(10) / 10
    smooth = np.convolve(window, kernel, mode="same") if len(window) >= 10 else window
    return start + (a + int(np.argmin(smooth))) * frame


def _split_long(chunk: Chunk, energy: np.ndarray, frame: float, max_len: float) -> list[Chunk]:
    parts: list[Chunk] = []
    start = chunk.start
    while chunk.end - start > max_len:
        a = int(start / frame)
        b = int((start + max_len) / frame)
        cut = _split_point(energy[a:b], frame, start, start + max_len * 0.5, start + max_len)
        parts.append(Chunk(start, cut, chunk.speaker))
        start = cut
    parts.append(Chunk(start, chunk.end, chunk.speaker))
    return parts


def plan_chunks(
    turns: list[Turn],
    energy: np.ndarray,
    duration: float,
    frame: float = 0.02,
    max_len: float = 22.0,
    merge_gap: float = 0.8,
    min_len: float = 0.25,
    pad: float = 0.15,
) -> list[Chunk]:
    merged: list[Chunk] = []
    for t in exclusive_turns(turns, duration):
        last = merged[-1] if merged else None
        if (
            last is not None
            and last.speaker == t.speaker
            and t.start - last.end <= merge_gap
            and t.end - last.start <= max_len
        ):
            last.end = t.end
        else:
            merged.append(Chunk(t.start, t.end, t.speaker))

    chunks: list[Chunk] = []
    for c in merged:
        chunks.extend(_split_long(c, energy, frame, max_len))
    chunks = [c for c in chunks if c.duration >= min_len]

    for i, c in enumerate(chunks):
        prev_end = chunks[i - 1].end if i else 0.0
        next_start = chunks[i + 1].start if i + 1 < len(chunks) else duration
        c.start = max(prev_end, c.start - pad, 0.0)
        c.end = min(next_start, c.end + pad, duration)
    return chunks


def build_paragraphs(
    segments: list[Segment],
    max_gap: float = 1.5,
    max_duration: float = 60.0,
    max_chars: int = 700,
) -> list[Segment]:
    result: list[Segment] = []
    for seg in sorted(segments, key=lambda s: s.start):
        last = result[-1] if result else None
        if (
            last is not None
            and last.speaker == seg.speaker
            and seg.start - last.end <= max_gap
            and seg.end - last.start <= max_duration
            and len(last.text) + len(seg.text) <= max_chars
        ):
            last.end = max(last.end, seg.end)
            last.text = f"{last.text} {seg.text}".strip()
            last.words.extend(seg.words)
        else:
            result.append(
                Segment(seg.start, seg.end, seg.speaker, seg.text.strip(), list(seg.words))
            )
    return result


def _key(token: str) -> str:
    return token.lower().strip(".,!?;:…«»\"'()—-")


def retime_words(old: list[Word], text: str, start: float, end: float) -> list[Word]:
    tokens = text.split()
    if not tokens:
        return []
    if not old:
        return estimate_words(text, start, end)
    if [w.text for w in old] == tokens:
        return list(old)

    matcher = SequenceMatcher(a=[_key(w.text) for w in old], b=[_key(t) for t in tokens],
                              autojunk=False)
    result: list[Word] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            result.extend(Word(old[i1 + k].start, old[i1 + k].end, tokens[j1 + k])
                          for k in range(i2 - i1))
        elif tag in ("replace", "insert"):
            if i2 > i1:
                span = (old[i1].start, old[i2 - 1].end)
            else:
                left = old[i1 - 1].end if i1 > 0 else start
                right = old[i1].start if i1 < len(old) else end
                span = (left, max(left, right))
            result.extend(estimate_words(" ".join(tokens[j1:j2]), *span))
    return result
