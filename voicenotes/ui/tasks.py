import logging
import time
from collections import OrderedDict
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from voicenotes.config import models_dir, tr
from voicenotes.engines import language_name, required_models
from voicenotes.library import Library
from voicenotes.models import Transcript
from voicenotes.pipeline import TaskProcess


class Task(QObject):
    event = Signal(dict)
    finished = Signal(object)
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(self, target: str, payload: Any, parent: QObject | None = None):
        super().__init__(parent)
        self._process = TaskProcess(target, payload)
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._poll)
        self.running = False

    def start(self) -> None:
        self._process.start()
        self.running = True
        self._timer.start()

    def cancel(self) -> None:
        if self.running:
            self._process.cancel()

    def kill(self) -> None:
        self._stop()
        self._process.kill()

    def _poll(self) -> None:
        for e in self._process.poll():
            kind = e.get("type")
            if kind == "done":
                self._stop()
                self.finished.emit(e.get("result"))
            elif kind == "error":
                self._stop()
                self.failed.emit(e.get("message") or tr("errors.unknown"), e.get("traceback", ""))
            elif kind == "cancelled":
                self._stop()
                self.cancelled.emit()
            else:
                self.event.emit(e)

    def _stop(self) -> None:
        self._timer.stop()
        self.running = False


log = logging.getLogger(__name__)


class ProcessingQueue(QObject):
    changed = Signal(str)
    finished = Signal(str)
    failed = Signal(str, str, str)
    cancelled = Signal(str)

    def __init__(self, library: Library, parent: QObject | None = None):
        super().__init__(parent)
        self.library = library
        self.states: dict[str, dict] = {}
        self._queue: OrderedDict[str, dict] = OrderedDict()
        self._task: Task | None = None
        self._current: str | None = None

    def busy(self, rec_id: str) -> bool:
        return rec_id in self.states

    @property
    def active(self) -> bool:
        return bool(self.states)

    def enqueue(self, rec_id: str, options: dict) -> None:
        if rec_id in self.states:
            return
        self.states[rec_id] = {"queued": True, "overall": 0.0, "value": 0.0, "details": {}}
        self._queue[rec_id] = options
        self.library.set_options(rec_id, options)
        self.library.set_status(rec_id, "queued")
        self.changed.emit(rec_id)
        self._next()

    def cancel(self, rec_id: str) -> None:
        if rec_id == self._current and self._task is not None:
            self.states[rec_id]["stopping"] = True
            self._task.cancel()
            self.changed.emit(rec_id)
            return
        self._queue.pop(rec_id, None)
        if self.states.pop(rec_id, None) is not None:
            self.library.restore_status(rec_id)
            self.cancelled.emit(rec_id)

    def shutdown(self) -> None:
        self._queue.clear()
        if self._task is not None:
            self._task.kill()
            self._task = None
        for rec_id in list(self.states):
            self.library.restore_status(rec_id)
        self.states.clear()

    def _next(self) -> None:
        while self._task is None and self._queue:
            rec_id, options = self._queue.popitem(last=False)
            rec = self.library.get(rec_id)
            if rec is None:
                self.states.pop(rec_id, None)
                continue
            missing = [m.title for m in required_models(options) if not m.installed(models_dir())]
            if not missing:
                break
            self._fail(rec_id, tr("errors.missing_models", names=", ".join(missing)), "")
        else:
            return

        profiles = self.library.profiles() if options["identify"] else []
        payload = {**options, "audio_path": str(rec.audio_path), "identify": bool(profiles),
                   "profiles": {p.id: p.embedding.tolist() for p in profiles},
                   "profile_names": {p.id: p.name for p in profiles}}
        state = self.states[rec_id]
        state.update(queued=False, started=time.monotonic(), stage="decode")
        self.library.set_status(rec_id, "processing")
        self._current = rec_id
        self._task = Task("voicenotes.pipeline:run_job", payload, self)
        self._task.event.connect(lambda e, r=rec_id: self._on_event(r, e))
        self._task.finished.connect(lambda res, r=rec_id: self._on_done(r, res))
        self._task.failed.connect(lambda msg, tb, r=rec_id: self._fail(r, msg, tb))
        self._task.cancelled.connect(lambda r=rec_id: self._on_cancelled(r))
        self._task.start()
        self.changed.emit(rec_id)

    def _on_event(self, rec_id: str, event: dict) -> None:
        state = self.states.get(rec_id)
        if state is None:
            return
        kind = event.get("type")
        if kind == "stage":
            state["stage"] = event["stage"]
            state["value"] = 0.0
            if event.get("detail"):
                state["details"][event["stage"]] = event["detail"]
        elif kind == "progress":
            state["value"] = event.get("value", 0.0)
            state["overall"] = event.get("overall", state["overall"])
        elif kind == "language":
            name = language_name(event["language"])
            state["details"]["asr"] = f"{state['details'].get('asr', '')} · {name}".strip(" ·")
        self.changed.emit(rec_id)

    def _finish(self) -> None:
        if self._task is not None:
            self._task.deleteLater()
        self._task = None
        self._current = None
        self._next()

    def _on_done(self, rec_id: str, result: dict) -> None:
        self.states.pop(rec_id, None)
        try:
            transcript = Transcript.from_dict(result["transcript"])
            self.library.save_transcript(rec_id, transcript)
            log.info("Запись %s обработана: %s", rec_id, result.get("timings"))
            self.finished.emit(rec_id)
        except Exception as e:
            self._fail(rec_id, str(e), "")
            return
        self._finish()

    def _fail(self, rec_id: str, message: str, details: str) -> None:
        self.states.pop(rec_id, None)
        self.library.set_status(rec_id, "error", message)
        log.error("Ошибка обработки %s: %s\n%s", rec_id, message, details)
        self.failed.emit(rec_id, message, details)
        if rec_id == self._current:
            self._finish()

    def _on_cancelled(self, rec_id: str) -> None:
        self.states.pop(rec_id, None)
        self.library.restore_status(rec_id)
        self.cancelled.emit(rec_id)
        self._finish()
