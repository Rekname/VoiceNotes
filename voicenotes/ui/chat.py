from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QTextBrowser, QVBoxLayout, QWidget

from voicenotes.config import tr
from voicenotes.models import Transcript
from voicenotes.ui import theme
from voicenotes.ui.tasks import Task


class ChatTab(QWidget):
    requested = Signal(str)
    speed = Signal(float, bool)
    seek_requested = Signal(float)

    def __init__(self):
        super().__init__()
        self.task: Task | None = None
        self.transcript: Transcript | None = None
        self.source = None
        self.history = []
        self.pending = ""
        self.stream = ""
        self.status = QLabel(tr("chat.hint"))
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setProperty("role", "muted")
        self.clear = theme.button(tr("chat.clear"))
        self.clear.clicked.connect(self.reset)
        bar = QHBoxLayout()
        bar.addWidget(self.status, 1)
        bar.addWidget(self.clear)
        self.view = QTextBrowser()
        self.view.setOpenLinks(False)
        self.view.anchorClicked.connect(self._seek)
        self.input = QLineEdit()
        self.input.setPlaceholderText(tr("chat.placeholder"))
        self.input.setMaxLength(800)
        self.send = theme.button(tr("chat.send"), kind="primary")
        self.send.clicked.connect(self.submit)
        self.input.returnPressed.connect(self.submit)
        row = QHBoxLayout()
        row.addWidget(self.input, 1)
        row.addWidget(self.send)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.view, 1)
        layout.addLayout(row)

    def set_recording(self, rec_id, transcript):
        self.transcript = transcript
        source = (rec_id, transcript.summary_source() if transcript else None)
        if source != self.source:
            self.source = source
            self.reset()

    def reset(self):
        if self.task:
            self.task.kill()
        self.speed.emit(0.0, False)
        self.history.clear()
        self.pending = ""
        self.input.clear()
        self._end()

    def submit(self):
        if self.task:
            self.send.setEnabled(False)
            self.status.setText(tr("common.stopping"))
            self.task.cancel()
        elif question := self.input.text().strip():
            self.requested.emit(question)

    def ask(self, question):
        if not self.transcript or self.task:
            return
        payload = {"question": question, "transcript": self.transcript.to_dict(),
                   "history": self.history[-6:]}
        self.pending = question
        self.stream = ""
        self.speed.emit(0.0, False)
        self.input.clear()
        self.input.setEnabled(False)
        self.clear.setEnabled(False)
        self.send.setText(tr("summary.stop"))
        self.status.setText(tr("summary.loading"))
        self._render()
        self.task = Task("voicenotes.llm:run_chat", payload, self)
        self.task.event.connect(self._event)
        self.task.finished.connect(self._done)
        self.task.cancelled.connect(self._end)
        self.task.failed.connect(lambda message, _: self._end(message))
        self.task.start()

    def _event(self, event):
        if event["type"] == "speed":
            self.speed.emit(event["rate"], event["average"])
        elif event["type"] == "scope":
            self.status.setText(tr("chat.scope"))
        elif event["type"] == "token":
            if not self.stream and self.status.text() == tr("summary.loading"):
                self.status.setText(tr("chat.writing"))
            self.stream += event["text"]
            self._render()

    def _done(self, result):
        self.history.append((self.pending, result["answer"]))
        self.pending = ""
        self._end(tr("chat.scope") if result["partial"] else "")

    def _end(self, message=""):
        if self.task:
            self.task.deleteLater()
            self.task = None
        if self.pending:
            self.speed.emit(0.0, False)
            self.input.setText(self.pending)
            self.pending = ""
        self.send.setEnabled(True)
        self.input.setEnabled(True)
        self.clear.setEnabled(True)
        self.status.setText(message or tr("chat.hint"))
        self.send.setText(tr("chat.send"))
        self._render()
        if self.isVisible():
            self.input.setFocus()

    def _seek(self, url):
        index = url.path()
        if (url.scheme() == "segment" and self.transcript and index.isdecimal()
                and len(index) <= 8 and int(index) < len(self.transcript.segments)):
            self.seek_requested.emit(self.transcript.segments[int(index)].start)

    def _render(self):
        def link(i, clock):
            return f'<a href="segment:{i}">{clock}</a>'

        pairs = self.history + ([(self.pending, self.stream)] if self.pending else [])
        blocks = []
        for question, answer in pairs:
            body = self.transcript.resolve_summary_refs(escape(answer), link, streaming=True)
            body = body.replace("\n", "<br>")
            blocks.append(f"<p><b>{escape(question)}</b></p><p>{body}</p>")
        self.view.setHtml("".join(blocks))
        bar = self.view.verticalScrollBar()
        bar.setValue(bar.maximum())
