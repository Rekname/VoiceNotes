import warnings
from pathlib import Path

import numpy as np

from voicenotes.audio import SAMPLE_RATE, Chunk
from voicenotes.engines import CancelToken, Progress, cpu_threads, resolve_device
from voicenotes.models import Segment, Word, estimate_words

MODEL_NAME = "v3_e2e_rnnt"
MAX_SECONDS = 24.0
BATCH_SECONDS = 120.0


class GigaAMTranscriber:
    def __init__(self, model_dir: Path, device: str = "auto"):
        import gigaam
        import torch

        self._torch = torch
        self.device = resolve_device(device)
        if self.device == "cpu":
            torch.set_num_threads(cpu_threads())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = gigaam.load_model(
                MODEL_NAME,
                fp16_encoder=self.device != "cpu",
                device=self.device,
                download_root=str(model_dir),
            )

    def detect_language(self, audio: np.ndarray, chunks: list[Chunk]) -> str:
        return "ru"

    def _batches(self, chunks: list[Chunk]) -> list[list[int]]:
        order = sorted(range(len(chunks)), key=lambda i: chunks[i].duration)
        batches: list[list[int]] = []
        current: list[int] = []
        for i in order:
            longest = chunks[i].duration
            if current and longest * (len(current) + 1) > BATCH_SECONDS:
                batches.append(current)
                current = []
            current.append(i)
        if current:
            batches.append(current)
        return batches

    def transcribe(
        self,
        audio: np.ndarray,
        chunks: list[Chunk],
        language: str | None,
        progress: Progress,
        cancel: CancelToken,
    ) -> list[Segment]:
        torch = self._torch
        results: dict[int, Segment] = {}
        total = sum(c.duration for c in chunks) or 1.0
        done = 0.0

        for batch in self._batches(chunks):
            cancel.check()
            wavs = []
            for i in batch:
                c = chunks[i]
                a = int(c.start * SAMPLE_RATE)
                b = int(min(c.end, c.start + MAX_SECONDS) * SAMPLE_RATE)
                wavs.append(torch.from_numpy(audio[a:b].copy()))
            lengths = torch.tensor([len(w) for w in wavs], dtype=torch.long)
            padded = torch.zeros(len(wavs), int(lengths.max()), dtype=torch.float32)
            for j, w in enumerate(wavs):
                padded[j, : len(w)] = w

            dtype = next(self.model.parameters()).dtype
            with torch.inference_mode():
                padded = padded.to(self.device).to(dtype)
                lengths = lengths.to(self.device)
                encoded, encoded_len = self.model.forward(padded, lengths)
                decoded = self.model._decode(encoded, encoded_len, lengths, word_timestamps=True)

            for i, (text, words) in zip(batch, decoded, strict=True):
                c = chunks[i]
                text = text.strip()
                if text:
                    results[i] = Segment(c.start, c.end, c.speaker, text, _words(text, words, c))
                done += c.duration
            progress(min(1.0, done / total))

        return [results[i] for i in sorted(results)]


def _words(text: str, words, chunk: Chunk) -> list[Word]:
    out = [Word(chunk.start + w.start, chunk.start + w.end, w.text.strip())
           for w in words or [] if w.text.strip()]
    return out or estimate_words(text, chunk.start, chunk.end)


DETECT_SECONDS = 90.0


class WhisperTranscriber:
    def __init__(self, model_dir: Path, device: str = "auto"):
        from faster_whisper import WhisperModel

        self.device = resolve_device(device)
        self.model = WhisperModel(
            str(model_dir),
            device=self.device,
            compute_type="float16" if self.device == "cuda" else "int8",
            cpu_threads=cpu_threads(),
        )

    def detect_language(self, audio: np.ndarray, chunks: list[Chunk]) -> str:
        if not chunks:
            return "en"
        picked: list[Chunk] = []
        thirds = [chunks[: len(chunks) // 3 or 1], chunks[len(chunks) // 3 : 2 * len(chunks) // 3],
                  chunks[2 * len(chunks) // 3 :]]
        for part in thirds:
            budget = DETECT_SECONDS / 3
            for c in sorted(part, key=lambda c: -c.duration):
                if budget <= 0:
                    break
                picked.append(c)
                budget -= c.duration
        pieces = [audio[int(c.start * SAMPLE_RATE) : int(c.end * SAMPLE_RATE)] for c in picked]
        sample = np.concatenate(pieces) if pieces else audio[: 30 * SAMPLE_RATE]
        segments = max(1, min(3, int(len(sample) / SAMPLE_RATE // 30)))
        language, _, _ = self.model.detect_language(
            audio=sample, language_detection_segments=segments
        )
        return language

    def transcribe(
        self,
        audio: np.ndarray,
        chunks: list[Chunk],
        language: str | None,
        progress: Progress,
        cancel: CancelToken,
    ) -> list[Segment]:
        if language is None:
            language = self.detect_language(audio, chunks)
        total = sum(c.duration for c in chunks) or 1.0
        done = 0.0
        result: list[Segment] = []
        previous = ""

        for c in chunks:
            cancel.check()
            piece = audio[int(c.start * SAMPLE_RATE) : int(c.end * SAMPLE_RATE)]
            segments, _ = self.model.transcribe(
                piece,
                language=language,
                beam_size=5,
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=False,
                initial_prompt=previous[-200:] or None,
            )
            texts: list[str] = []
            words: list[Word] = []
            for s in segments:
                if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
                    continue
                texts.append(s.text.strip())
                for w in s.words or []:
                    token = w.word.strip()
                    if token:
                        words.append(Word(c.start + w.start, c.start + w.end, token))
            text = " ".join(t for t in texts if t)
            if text:
                result.append(
                    Segment(c.start, c.end, c.speaker, text,
                            words or estimate_words(text, c.start, c.end))
                )
                previous = text
            done += c.duration
            progress(min(1.0, done / total))
        return result
