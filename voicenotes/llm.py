import os
from collections.abc import Callable
from pathlib import Path

from voicenotes.config import models_dir, tr
from voicenotes.engines import CancelToken, language_name
from voicenotes.hub import LLM
from voicenotes.models import Transcript

N_CTX = 8192
PART_TOKENS = 4500
NOTES_TOKENS = 700
OUTPUT_TOKENS = {"short": 700, "detailed": 2400}


def llm_threads() -> int:
    return max(2, min(8, (os.cpu_count() or 4) // 3))


def _language_rule(language: str) -> str:
    if language in ("", "ru", "auto"):
        return tr("llm.language_ru")
    return tr("llm.language_other", name=language_name(language))


class Summarizer:
    def __init__(self, model_path: Path, threads: int | None = None):
        from llama_cpp import Llama

        self.model_name = model_path.stem
        self.llm = Llama(
            str(model_path),
            n_ctx=N_CTX,
            n_threads=threads or llm_threads(),
            n_batch=512,
            verbose=False,
        )

    def count(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))

    def _chat(
        self,
        prompt: str,
        max_tokens: int,
        cancel: CancelToken,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        parts: list[str] = []
        finish = None
        stream = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": tr("llm.system")},
                {"role": "user", "content": prompt},
            ],
            stream=True,
            max_tokens=max_tokens,
            temperature=0.3,
            top_p=0.8,
            top_k=20,
            repeat_penalty=1.05,
        )
        for chunk in stream:
            cancel.check()
            choice = chunk["choices"][0]
            finish = choice.get("finish_reason") or finish
            if delta := choice["delta"].get("content"):
                parts.append(delta)
                if on_token:
                    on_token(delta)
        text = "".join(parts).strip()
        if finish == "length" and "\n" in text:
            text = text[:text.rfind("\n")].rstrip()
        return text

    def _split(self, lines: list[str], budget: int) -> list[str]:
        parts: list[str] = []
        current: list[str] = []
        size = 0
        for line in lines:
            n = self.count(line) + 1
            if current and size + n > budget:
                parts.append("\n".join(current))
                current, size = [], 0
            current.append(line)
            size += n
        if current:
            parts.append("\n".join(current))
        return parts

    def summarize(
        self,
        lines: list[str],
        level: str,
        language: str,
        cancel: CancelToken,
        on_token: Callable[[str], None] | None = None,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> str:
        instruction = f"{tr(f'llm.{level}')}\n{_language_rule(language)}"
        output = OUTPUT_TOKENS[level]
        budget = N_CTX - output - self.count(tr("llm.system") + instruction) - 200
        text = "\n".join(lines)
        header = ""

        for _ in range(3):
            if self.count(text) <= budget:
                break
            parts = self._split(text.split("\n"), PART_TOKENS)
            notes = []
            for i, part in enumerate(parts):
                cancel.check()
                if on_progress:
                    on_progress(i / len(parts), tr("summary.part", index=i + 1, total=len(parts)))
                prompt = tr("llm.map", index=i + 1, total=len(parts), text=part)
                notes.append(self._chat(prompt, NOTES_TOKENS, cancel))
            text = "\n".join(notes)
            header = tr("llm.reduce")

        tokens = self.llm.tokenize(text.encode("utf-8"), add_bos=False)
        if len(tokens) > budget:
            text = self.llm.detokenize(tokens[:budget]).decode("utf-8", errors="ignore")

        if on_progress:
            on_progress(1.0, tr("summary.final"))
        prompt = "\n\n".join(p for p in (instruction, header, tr("llm.transcript", text=text)) if p)
        return self._chat(prompt, output, cancel, on_token)


def transcript_lines(transcript) -> list[str]:
    lines: list[str] = []
    for i, seg in enumerate(transcript.segments, 1):
        text = seg.text.strip()
        if text:
            lines.append(f"[R{i}] {transcript.speaker_name(seg.speaker)}: {text}")
    return lines


def run_summary(payload: dict, emit, cancel: CancelToken) -> dict:
    transcript = Transcript.from_dict(payload["transcript"])
    level = payload.get("level", "short")
    emit({"type": "stage", "stage": "load", "title": tr("summary.loading")})
    summarizer = Summarizer(models_dir() / LLM.assets[0].path)

    def progress(value: float, title: str) -> None:
        emit({"type": "progress", "value": value, "title": title})

    def token(text: str) -> None:
        emit({"type": "token", "text": text})

    text = summarizer.summarize(
        transcript_lines(transcript), level, transcript.language, cancel, token, progress
    )
    text = transcript.resolve_summary_refs(text)
    return {"level": level, "text": text, "model": summarizer.model_name}
