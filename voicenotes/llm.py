import os
import re
import time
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
        *,
        system: str | None = None,
    ) -> str:
        parts: list[str] = []
        finish = None
        stream = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system or tr("llm.system")},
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
        text = "\n".join(lines)
        brief = level == "short" and len(lines) <= 2 and len(text) <= 600
        template = "llm.brief" if brief else f"llm.{level}"
        instruction = f"{tr(template)}\n{_language_rule(language)}"
        output = OUTPUT_TOKENS[level]
        budget = N_CTX - output - self.count(tr("llm.system") + instruction) - 200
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


class TokenStream:
    def __init__(self, model: Summarizer, emit):
        self.model = model
        self.emit = emit
        self.first = self.window = self.latest = None

    def __call__(self, delta: str):
        now = time.monotonic()
        self.latest = (now, self.model.llm.n_tokens)
        self.emit({"type": "token", "text": delta})
        if self.first is None:
            self.first = self.window = self.latest
        elif now - self.window[0] >= 1.0:
            self._report(self.window, False)
            self.window = self.latest

    def _report(self, baseline, average: bool):
        elapsed = self.latest[0] - baseline[0]
        tokens = self.latest[1] - baseline[1]
        if elapsed > 0 and tokens > 0:
            self.emit({"type": "speed", "rate": tokens / elapsed, "average": average})

    def finish(self):
        if self.first is not None:
            self._report(self.first, True)


def run_summary(payload: dict, emit, cancel: CancelToken) -> dict:
    transcript = Transcript.from_dict(payload["transcript"])
    level = payload.get("level", "short")
    emit({"type": "stage", "stage": "load", "title": tr("summary.loading")})
    summarizer = Summarizer(models_dir() / LLM.assets[0].path)

    def progress(value: float, title: str) -> None:
        emit({"type": "progress", "value": value, "title": title})

    token = TokenStream(summarizer, emit)

    text = summarizer.summarize(
        transcript_lines(transcript), level, transcript.language, cancel, token, progress
    )
    token.finish()
    text = transcript.resolve_summary_refs(text)
    return {"level": level, "text": text, "model": summarizer.model_name}


def run_chat(payload: dict, emit, cancel: CancelToken) -> dict:
    transcript = Transcript.from_dict(payload["transcript"])
    question = payload["question"].strip()
    model = Summarizer(models_dir() / LLM.assets[0].path)
    system = tr("chat.system")
    history = ""
    for q, a in reversed(payload["history"][-6:]):
        pair = f"Вопрос: {q}\nОтвет: {a}\n"
        if model.count(pair + history) > 1400:
            break
        history = pair + history

    def prompt(text):
        return tr("chat.prompt", history=history, text=text, question=question)

    budget = N_CTX - 900 - model.count(system + prompt(""))
    lines = transcript_lines(transcript)
    text = "\n".join(lines)
    partial = model.count(text) > budget
    if partial:
        def terms(value):
            return {w[:5] for w in re.findall(r"\w+", value.casefold()) if len(w) > 2}

        excerpts = []
        for line in lines:
            ref, body = line.split(" ", 1)
            excerpts.extend(f"{ref} {body[i:i + 1200]}" for i in range(0, len(body), 1200))
        lines = excerpts
        query = terms(question)
        previous = terms(history)
        scores = []
        for line in lines:
            cancel.check()
            words = terms(line)
            scores.append(5 * len(query & words) + len(previous & words))
        scores = [max(score, 0.8 * scores[i - 1] if i else 0,
                      0.6 * scores[i + 1] if i + 1 < len(lines) else 0)
                  for i, score in enumerate(scores)]
        selected = []
        for i in sorted(range(len(lines)), key=lambda i: -scores[i]):
            cancel.check()
            size = model.count(lines[i]) + 1
            if size <= budget:
                selected.append(i)
                budget -= size
            if budget < 20:
                break
        text = "\n".join(lines[i] for i in sorted(selected))
        emit({"type": "scope"})
    if not text:
        raise ValueError(tr("chat.empty"))

    token = TokenStream(model, emit)
    answer = model._chat(prompt(text), 700, cancel, token, system=system)
    token.finish()
    if not answer:
        raise ValueError(tr("chat.empty"))
    return {"answer": answer, "partial": partial}
