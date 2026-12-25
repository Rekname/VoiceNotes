import warnings
from collections import defaultdict
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from voicenotes.audio import SAMPLE_RATE
from voicenotes.config import tr
from voicenotes.engines import Cancelled, CancelToken, Progress, cpu_threads, resolve_device
from voicenotes.models import Speaker, Turn

MEAN_PATH = Path(__file__).with_name("speaker_mean.npy")
MATCH_THRESHOLD = 0.7
MERGE_THRESHOLD = 0.90
MERGE_MIN_SPEECH = 20.0
ABSORB_THRESHOLD = 0.85
ABSORB_MARGIN = 0.05
SPEECH_BUDGET = 60.0
WINDOW = 8.0
MIN_PIECE = 1.0


def normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


@cache
def _mean() -> np.ndarray:
    return np.load(MEAN_PATH).astype(np.float32)


Vector = np.ndarray | list[float]


def center(v: Vector) -> np.ndarray:
    v = normalize(np.asarray(v, dtype=np.float32))
    return normalize(v - _mean()) if _mean().shape == v.shape else v


class SherpaEmbedder:
    def __init__(self, model: Path):
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model), num_threads=cpu_threads()
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def embed(self, audio: np.ndarray) -> np.ndarray:
        stream = self._extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio)
        stream.input_finished()
        return np.asarray(self._extractor.compute(stream), dtype=np.float32)

    def speaker_embedding(
        self, audio: np.ndarray, intervals: list[tuple[float, float]]
    ) -> np.ndarray | None:
        pieces: list[tuple[float, float]] = []
        budget = SPEECH_BUDGET
        for start, end in sorted(intervals, key=lambda iv: iv[0] - iv[1]):
            if budget <= 0:
                break
            if end - start < MIN_PIECE and pieces:
                break
            t = start
            while t < end and budget > 0:
                stop = min(end, t + WINDOW, t + max(budget, MIN_PIECE))
                if stop - t >= MIN_PIECE or not pieces:
                    pieces.append((t, stop))
                    budget -= stop - t
                t = stop

        vectors = []
        for start, end in pieces:
            clip = audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
            if len(clip) >= SAMPLE_RATE // 2:
                vectors.append(normalize(self.embed(clip)))
        if not vectors:
            return None
        return normalize(np.mean(vectors, axis=0))


def speaker_intervals(speaker: str, items: Sequence[Turn]) -> list[tuple[float, float]]:
    return [(s.start, s.end) for s in items if s.speaker == speaker]


def match_profiles(
    speakers: dict[str, Vector],
    profiles: dict[int, Vector],
    threshold: float = MATCH_THRESHOLD,
) -> dict[str, tuple[int, float]]:
    def grouped(vectors):
        groups = defaultdict(dict)
        for key, vector in vectors.items():
            if len(vector):
                groups[len(vector)][key] = vector
        return groups

    voices, stored = grouped(speakers), grouped(profiles)
    matches = {}
    for size in voices.keys() & stored.keys():
        matches.update(_match_vectors(voices[size], stored[size], threshold))
    return matches


def _match_vectors(speakers, profiles, threshold):
    keys = list(speakers)
    ids = list(profiles)
    a = np.stack([center(speakers[k]) for k in keys])
    b = np.stack([center(profiles[i]) for i in ids])
    similarity = np.clip(a @ b.T, -1.0, 1.0)
    scores = np.zeros((len(keys), len(ids) + len(keys)), dtype=np.float64)
    scores[:, :len(ids)] = np.where(similarity >= threshold, similarity, -np.inf)
    rows, cols = linear_sum_assignment(scores, maximize=True)
    return {
        keys[r]: (ids[c], float(similarity[r, c]))
        for r, c in zip(rows, cols, strict=True)
        if c < len(ids)
    }


def identify_speakers(speakers: dict[str, Speaker], profiles: dict, names: dict[int, str]) -> int:
    vectors = {k: s.embedding for k, s in speakers.items() if s.embedding}
    matches = match_profiles(vectors, profiles)
    for key, (pid, score) in matches.items():
        speaker = speakers[key]
        speaker.name = names.get(pid, speaker.name)
        speaker.profile_id = pid
        speaker.similarity = round(score, 3)
    return len(matches)


def merge_clusters(
    audio: np.ndarray,
    turns: list[Turn],
    embedder: "SherpaEmbedder",
    threshold: float = MERGE_THRESHOLD,
    min_speech: float = MERGE_MIN_SPEECH,
    absorb: float = ABSORB_THRESHOLD,
) -> list[Turn]:
    speech: dict[str, float] = defaultdict(float)
    for t in turns:
        speech[t.speaker] += t.duration
    vectors: dict[str, np.ndarray] = {}
    for key in speech:
        if speech[key] >= min_speech:
            v = embedder.speaker_embedding(audio, speaker_intervals(key, turns))
            if v is not None:
                vectors[key] = center(v)

    parent = {k: k for k in speech}
    while len(vectors) > 1:
        keys = list(vectors)
        best, pair = threshold, None
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                score = float(np.dot(vectors[a], vectors[b]))
                if score >= best:
                    best, pair = score, (a, b)
        if pair is None:
            break
        a, b = pair
        merged = vectors[a] * speech[a] + vectors[b] * speech[b]
        vectors[a] = normalize(merged)
        speech[a] += speech[b]
        del vectors[b]
        for k, p in parent.items():
            if p == b:
                parent[k] = a

    if vectors:
        for key in [k for k in speech if k not in vectors and parent[k] == k]:
            v = embedder.speaker_embedding(audio, speaker_intervals(key, turns))
            if v is None:
                continue
            v = center(v)
            # A brief reply can resemble several voices. Keep ambiguous labels separate.
            scores = sorted(((float(np.dot(voice, v)), label)
                             for label, voice in vectors.items()), reverse=True)
            score, target = scores[0]
            if score < absorb or (len(scores) > 1 and score - scores[1][0] < ABSORB_MARGIN):
                continue
            parent[key] = target
    return [Turn(t.start, t.end, parent[t.speaker]) for t in turns]


_STEPS = {"segmentation": (0.0, 0.25), "embeddings": (0.25, 0.95)}

SEGMENTATION_STEP = 0.2


class PyannoteDiarizer:
    def __init__(self, model_dir: Path, device: str = "auto"):
        import torch

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pyannote.audio import Pipeline

            self.device = resolve_device(device)
            if self.device == "cpu":
                torch.set_num_threads(cpu_threads())
            self.pipeline = Pipeline.from_pretrained(str(model_dir))
            if self.pipeline is None:
                raise RuntimeError(tr("errors.pyannote_load", path=model_dir))
            self.pipeline.to(torch.device(self.device))
            segmentation = self.pipeline._segmentation
            segmentation.step = SEGMENTATION_STEP * segmentation.duration
        self._torch = torch

    def diarize(
        self,
        audio: np.ndarray,
        num_speakers: int | None,
        max_speakers: int | None,
        progress: Progress,
        cancel: CancelToken,
    ) -> list[Turn]:
        def hook(step_name, step_artifact, file=None, total=None, completed=None):
            if cancel.cancelled:
                raise Cancelled
            lo, hi = _STEPS.get(step_name, (None, None))
            if lo is not None and total:
                progress(lo + (hi - lo) * (completed or 0) / total)

        waveform = self._torch.from_numpy(audio).unsqueeze(0)
        kwargs = {"num_speakers": num_speakers} if num_speakers else {"max_speakers": max_speakers}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output = self.pipeline(
                {"waveform": waveform, "sample_rate": SAMPLE_RATE}, hook=hook, **kwargs
            )
        progress(1.0)

        annotation = getattr(output, "speaker_diarization", output)
        labels = {label: f"S{i}" for i, label in enumerate(sorted(annotation.labels()))}
        turns = [
            Turn(float(seg.start), float(seg.end), labels[label])
            for seg, _, label in annotation.itertracks(yield_label=True)
        ]
        return sorted(turns, key=lambda t: t.start)


CLUSTER_THRESHOLD = 0.5


class SherpaDiarizer:
    def __init__(self, segmentation: Path, embedding: Path):
        self._segmentation = str(segmentation)
        self._embedding = str(embedding)
        self._embedder = SherpaEmbedder(embedding)

    def _build(self, num_speakers: int | None):
        import sherpa_onnx as so

        threads = cpu_threads()
        config = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=self._segmentation),
                num_threads=threads,
            ),
            embedding=so.SpeakerEmbeddingExtractorConfig(
                model=self._embedding, num_threads=threads
            ),
            clustering=so.FastClusteringConfig(
                num_clusters=num_speakers or -1, threshold=CLUSTER_THRESHOLD
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not config.validate():
            raise RuntimeError(tr("errors.sherpa_config"))
        return so.OfflineSpeakerDiarization(config)

    def diarize(
        self,
        audio: np.ndarray,
        num_speakers: int | None,
        max_speakers: int | None,
        progress: Progress,
        cancel: CancelToken,
    ) -> list[Turn]:
        diarizer = self._build(num_speakers)

        def callback(done: int, total: int) -> int:
            progress(done / total if total else 0.0)
            return 1 if cancel.cancelled else 0

        result = diarizer.process(audio, callback=callback).sort_by_start_time()
        cancel.check()
        turns = [Turn(float(s.start), float(s.end), f"S{int(s.speaker)}") for s in result]
        if not num_speakers:
            turns = merge_clusters(audio, turns, self._embedder)
            if max_speakers:
                turns = limit_speakers(turns, max_speakers)
        return turns


def limit_speakers(turns: list[Turn], limit: int) -> list[Turn]:
    talk: dict[str, float] = defaultdict(float)
    for t in turns:
        talk[t.speaker] += t.duration
    if len(talk) <= limit:
        return turns
    keep = set(sorted(talk, key=lambda s: -talk[s])[:limit])
    result: list[Turn] = []
    for i, t in enumerate(turns):
        if t.speaker in keep:
            result.append(t)
            continue
        neighbours = ([x for x in turns[max(0, i - 3) : i + 4] if x.speaker in keep]
                      or [x for x in turns if x.speaker in keep])
        mid = (t.start + t.end) / 2
        nearest = min(neighbours, key=lambda x: abs((x.start + x.end) / 2 - mid))
        result.append(Turn(t.start, t.end, nearest.speaker))
    return result
