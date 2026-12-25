from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from html import escape

import numpy as np

from voicenotes.config import tr


_REPLY_REF = r"R\d+(?:\s*[-‐‑‒–—−]\s*R?\d+)?"
_REPLY_LIST = rf"\[\s*{_REPLY_REF}(?:\s*[,;]\s*{_REPLY_REF})*\s*\]"
_REPLY_GROUP = re.compile(rf"(?:{_REPLY_LIST})+")
_CLOCK = r"\[(?:\d+:)?\d\d:\d\d\]"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def default_speaker_name(index: int) -> str:
    return tr("speaker.default", number=index + 1)


@dataclass
class Word:
    start: float
    end: float
    text: str

    def to_list(self) -> list:
        return [round(self.start, 3), round(self.end, 3), self.text]

    @classmethod
    def from_list(cls, data: list) -> Word:
        return cls(float(data[0]), float(data[1]), str(data[2]))


def estimate_words(text: str, start: float, end: float) -> list[Word]:
    tokens = text.split()
    if not tokens:
        return []
    weights = np.array([len(t) + 1 for t in tokens], dtype=np.float64)
    edges = start + (end - start) * np.concatenate(([0.0], np.cumsum(weights))) / weights.sum()
    bounds = zip(tokens, edges[:-1], edges[1:], strict=True)
    return [Word(float(a), float(b), t) for t, a, b in bounds]


@dataclass
class Turn:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Segment(Turn):
    text: str
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "speaker": self.speaker,
            "text": self.text,
            "words": [w.to_list() for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Segment:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            speaker=str(data["speaker"]),
            text=str(data.get("text", "")),
            words=[Word.from_list(w) for w in data.get("words", [])],
        )


@dataclass
class Speaker:
    key: str
    name: str
    color: int = 0
    profile_id: int | None = None
    similarity: float | None = None
    embedding: list[float] | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.embedding is not None:
            data["embedding"] = [round(x, 6) for x in self.embedding]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Speaker:
        embedding = data.get("embedding")
        if embedding is not None and (
            not isinstance(embedding, list) or not all(math.isfinite(x) for x in embedding)
        ):
            raise ValueError("embedding")
        return cls(
            key=str(data["key"]),
            name=str(data["name"]),
            color=int(data.get("color", 0)),
            profile_id=data.get("profile_id"),
            similarity=data.get("similarity"),
            embedding=embedding,
        )


SUMMARY_LEVELS = ("short", "detailed")


@dataclass
class Summary:
    level: str
    text: str
    model: str = ""
    created_at: str = field(default_factory=now_iso)
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Summary:
        if not isinstance(data.get("text"), str):
            raise ValueError("summary text")
        fields = ("level", "text", "model", "created_at", "source")
        return cls(**{k: data[k] for k in fields if k in data})


@dataclass
class Transcript:
    language: str
    duration: float
    segments: list[Segment] = field(default_factory=list)
    speakers: dict[str, Speaker] = field(default_factory=dict)
    turns: list[Turn] = field(default_factory=list)
    summaries: dict[str, Summary] = field(default_factory=dict)
    asr: str = ""
    diarizer: str = ""
    created_at: str = field(default_factory=now_iso)
    timings: dict[str, float] = field(default_factory=dict)

    def speaker_name(self, key: str) -> str:
        speaker = self.speakers.get(key)
        return speaker.name if speaker else key

    def ordered_speakers(self) -> list[Speaker]:
        order = dict.fromkeys(seg.speaker for seg in self.segments)
        order.update(dict.fromkeys(self.speakers))
        return [self.speakers[key] for key in order if key in self.speakers]

    def new_speaker(self) -> Speaker:
        index = 0
        while f"S{index}" in self.speakers:
            index += 1
        used = {s.color for s in self.speakers.values()}
        color = next(c for c in range(len(self.speakers) + 1) if c not in used)
        speaker = Speaker(f"S{index}", default_speaker_name(len(self.speakers)), color)
        self.speakers[speaker.key] = speaker
        return speaker

    def unlink_profile(self, profile_id: int) -> bool:
        linked = [s for s in self.speakers.values() if s.profile_id == profile_id]
        for speaker in linked:
            speaker.profile_id = speaker.similarity = None
        return bool(linked)

    def text(self) -> str:
        return "\n".join(s.text for s in self.segments)

    def summary_source(self) -> str:
        rows = [(s.speaker, self.speaker_name(s.speaker), round(float(s.start), 3), s.text)
                for s in self.segments]
        data = json.dumps([self.language, rows], ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(data).hexdigest()

    def current_summaries(self) -> dict[str, Summary]:
        if not self.summaries:
            return {}
        source = self.summary_source()
        return {k: v for k, v in self.summaries.items() if not v.source or v.source == source}

    def resolve_summary_refs(
        self, text: str, link: Callable[[int, str], str] | None = None, *, streaming=False
    ) -> str:
        if streaming:
            text = re.sub(r"\[\s*(?:R[\dR\s,;‐‑‒–—−-]*)?\Z", "", text)

        def replace(match: re.Match) -> str:
            def render(number):
                if len(number) <= 8:
                    i = int(number) - 1
                    if 0 <= i < len(self.segments) and self.segments[i].text.strip():
                        clock = format_clock(self.segments[i].start)
                        return link(i, clock) if link else f"[{clock}]"
                return ""

            items = []
            for ref in re.findall(_REPLY_REF, match[0]):
                ends = [render(n) for n in re.findall(r"\d+", ref)]
                item = "–".join(dict.fromkeys(filter(None, ends)))
                if item:
                    items.append(item)
            return ", ".join(items)

        text = _REPLY_GROUP.sub(replace, text)
        return re.sub(rf"({_CLOCK})(?={_CLOCK})", r"\1, ", text)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "language": self.language,
            "duration": round(self.duration, 3),
            "asr": self.asr,
            "diarizer": self.diarizer,
            "timings": self.timings,
            "created_at": self.created_at,
            "speakers": [s.to_dict() for s in self.speakers.values()],
            "segments": [s.to_dict() for s in self.segments],
            "turns": [[round(t.start, 3), round(t.end, 3), t.speaker] for t in self.turns],
            "summaries": {k: {**s.to_dict(), "source": s.source or self.summary_source()}
                          for k, s in self.summaries.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> Transcript:
        speakers = [Speaker.from_dict(s) for s in data.get("speakers", [])]
        transcript = cls(
            language=data.get("language", ""),
            duration=float(data.get("duration", 0.0)),
            segments=[Segment.from_dict(s) for s in data.get("segments", [])],
            speakers={s.key: s for s in speakers},
            turns=[Turn(float(a), float(b), str(c)) for a, b, c in data.get("turns", [])],
            summaries={k: Summary.from_dict(v) for k, v in data.get("summaries", {}).items()},
            asr=data.get("asr", ""),
            diarizer=data.get("diarizer", ""),
            created_at=data.get("created_at", now_iso()),
        )
        if not math.isfinite(transcript.duration) or transcript.duration < 0:
            raise ValueError("duration")
        timings = data.get("timings")
        if isinstance(timings, dict):
            for key in ("decode", "diarize", "asr", "identify"):
                value = timings.get(key)
                if type(value) in (float, int) and 0 < value < 1e12:
                    transcript.timings[key] = float(value)
        for intervals in (transcript.segments, transcript.turns,
                          (w for seg in transcript.segments for w in seg.words)):
            if any(not math.isfinite(item.start) or not math.isfinite(item.end)
                   for item in intervals):
                raise ValueError("timestamp")
        for summary in transcript.current_summaries().values():
            summary.text = transcript.resolve_summary_refs(summary.text)
            if not summary.source:
                summary.source = transcript.summary_source()
        return transcript


@dataclass
class SpeakerStats:
    key: str
    name: str
    color: int
    seconds: float
    share: float
    words: int
    turns: int


@dataclass
class TranscriptStats:
    duration: float
    speech: float
    words: int
    turns: int
    speakers: list[SpeakerStats]


def count_words(text: str) -> int:
    return sum(any(ch.isalnum() for ch in token) for token in text.split())


def compute_stats(transcript: Transcript) -> TranscriptStats:
    seconds: dict[str, float] = {}
    words: dict[str, int] = {}
    turns: dict[str, int] = {}
    previous = None
    for seg in transcript.segments:
        seconds[seg.speaker] = seconds.get(seg.speaker, 0.0) + seg.duration
        words[seg.speaker] = words.get(seg.speaker, 0) + count_words(seg.text)
        if seg.speaker != previous:
            turns[seg.speaker] = turns.get(seg.speaker, 0) + 1
            previous = seg.speaker

    speech = sum(seconds.values())
    result = []
    for speaker in transcript.ordered_speakers():
        if speaker.key not in seconds:
            continue
        result.append(
            SpeakerStats(
                key=speaker.key,
                name=speaker.name,
                color=speaker.color,
                seconds=seconds[speaker.key],
                share=seconds[speaker.key] / speech if speech else 0.0,
                words=words.get(speaker.key, 0),
                turns=turns.get(speaker.key, 0),
            )
        )
    return TranscriptStats(
        duration=transcript.duration,
        speech=speech,
        words=sum(words.values()),
        turns=sum(turns.values()),
        speakers=result,
    )


def format_clock(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


_BREAK_AFTER = (".", "!", "?", "…", ";", ":", ",")


@dataclass
class Cue:
    start: float
    end: float
    text: str
    speaker: str
    first_of_turn: bool = False


def _wrap(text: str, width: int, max_lines: int) -> str:
    if len(text) <= width or max_lines < 2:
        return text
    middle = (len(text) - 1) / 2
    spaces = (i for i, ch in enumerate(text) if ch == " ")
    split = min(spaces, key=lambda i: abs(i - middle), default=None)
    return text if split is None else text[:split] + "\n" + text[split + 1:]


def build_cues(
    transcript: Transcript,
    line_chars: int = 42,
    max_lines: int = 2,
    max_duration: float = 6.0,
    min_duration: float = 0.8,
) -> list[Cue]:
    limit = line_chars * max_lines
    cues: list[Cue] = []
    previous_speaker = None

    for seg in transcript.segments:
        words = seg.words or estimate_words(seg.text, seg.start, seg.end)
        current: list[Word] = []
        first = seg.speaker != previous_speaker
        previous_speaker = seg.speaker

        def flush(speaker: str = seg.speaker) -> None:
            nonlocal current, first
            if current:
                text = " ".join(w.text for w in current)
                cues.append(Cue(current[0].start, current[-1].end, text, speaker, first))
                first = False
            current = []

        for word in words:
            if current:
                length = sum(len(w.text) + 1 for w in current) + len(word.text)
                too_long = length > limit or word.end - current[0].start > max_duration
                soft = (
                    current[-1].text.endswith(_BREAK_AFTER)
                    and length > limit * 0.6
                )
                if too_long or soft:
                    flush()
            current.append(word)
        flush()

    for i, cue in enumerate(cues):
        limit = cues[i + 1].start if i + 1 < len(cues) else float("inf")
        if cue.end - cue.start < min_duration:
            cue.end = max(cue.end, min(cue.start + min_duration, limit))
        if cue.end > limit > cue.start:
            cue.end = limit
        cue.text = _wrap(cue.text, line_chars, max_lines)
    return cues


def _timestamp(seconds: float, separator: str) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{separator}{ms:03d}"


def to_srt(cues: list[Cue], transcript: Transcript, speakers: bool = True) -> str:
    blocks = []
    for i, cue in enumerate(cues, 1):
        text = cue.text
        if speakers and cue.first_of_turn:
            text = f"{transcript.speaker_name(cue.speaker)}: {text}"
        blocks.append(
            f"{i}\n{_timestamp(cue.start, ',')} --> {_timestamp(cue.end, ',')}\n{text}\n"
        )
    return "\n".join(blocks)


def to_vtt(cues: list[Cue], transcript: Transcript, speakers: bool = True) -> str:
    blocks = ["WEBVTT\n"]
    for cue in cues:
        text = escape(cue.text, quote=False)
        if speakers:
            name = escape(transcript.speaker_name(cue.speaker).replace(">", ""), quote=False)
            text = f"<v {name}>{text}"
        blocks.append(f"{_timestamp(cue.start, '.')} --> {_timestamp(cue.end, '.')}\n{text}\n")
    return "\n".join(blocks)


def render_subtitles(transcript: Transcript, fmt: str, line_chars: int = 42,
                     speakers: bool = True) -> str:
    cues = build_cues(transcript, line_chars=line_chars)
    if fmt == "vtt":
        return to_vtt(cues, transcript, speakers)
    return to_srt(cues, transcript, speakers)


def _transcript(transcript: Transcript, head: str) -> str:
    lines = []
    previous = None
    for seg in transcript.segments:
        if seg.speaker != previous:
            name = transcript.speaker_name(seg.speaker)
            lines.append(head.format(name=name, time=format_clock(seg.start)))
            previous = seg.speaker
        lines.append(f"{seg.text}\n")
    return "\n".join(lines).strip() + "\n"


def transcript_markdown(transcript: Transcript) -> str:
    return _transcript(transcript, "**{name}** · {time}")


def transcript_text(transcript: Transcript) -> str:
    return _transcript(transcript, "{name} ({time}):")


def summary_text(transcript: Transcript, level: str | None = None) -> str:
    summaries = transcript.current_summaries()
    summary = summaries.get(level) or summaries.get("detailed") or summaries.get("short")
    return summary.text.strip() if summary else ""


def document_markdown(title: str, transcript: Transcript, created: str = "",
                      summary_level: str | None = None) -> str:
    speakers = {seg.speaker for seg in transcript.segments}
    participants = ", ".join(s.name for s in transcript.ordered_speakers() if s.key in speakers)
    meta = [tr("export.date", date=created[:10]) if created else "",
            tr("export.duration", duration=format_clock(transcript.duration)),
            tr("export.participants", names=participants) if participants else ""]
    parts = [f"# {title}", " · ".join(m for m in meta if m)]
    summary = summary_text(transcript, summary_level)
    if summary:
        shown = summary_level in SUMMARY_LEVELS and summary_level in transcript.current_summaries()
        heading = tr(f"summary.{summary_level}" if shown else "summary.default")
        demoted = "\n".join("#" + line if line.startswith("#") else line
                             for line in summary.splitlines())
        parts.append(f"## {heading}\n\n{demoted}")
    if transcript.segments:
        parts.append(f"## {tr('export.transcript')}\n\n{transcript_markdown(transcript)}")
    return "\n\n".join(parts).strip() + "\n"
