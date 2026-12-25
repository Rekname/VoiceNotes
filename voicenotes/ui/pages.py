import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from voicenotes.config import MAX_SPEAKERS, Settings, log_dir, models_dir, tr
from voicenotes.engines import LANGUAGES, language_name
from voicenotes.hub import ALL_MODELS, PYANNOTE, Cancelled, Model, install_models, missing_models
from voicenotes.library import Library
from voicenotes.pipeline import STAGES
from voicenotes.ui import theme


def hint(text: str) -> QLabel:
    return theme.label(text, "muted", wrap=True)


def form() -> QFormLayout:
    layout = QFormLayout()
    layout.setHorizontalSpacing(16)
    layout.setVerticalSpacing(12)
    return layout


def size_text(size: int) -> str:
    if size >= 1024**3:
        return tr("units.gb", value=size / 1024**3)
    return tr("units.mb", value=size / 1024**2)


def export_folder(settings: Settings) -> Path:
    if settings.export_dir:
        return Path(settings.export_dir)
    docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    return Path(docs or Path.home()) / "VoiceNotes"


def open_folder(path: Path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class Page(QWidget):
    closed = Signal()

    def __init__(self, title: str):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)
        head = QHBoxLayout()
        head.addWidget(theme.label(title, "title"), 1)
        close = QToolButton()
        close.setIcon(theme.icon("x"))
        close.setToolTip(tr("common.close"))
        close.clicked.connect(self.closed)
        head.addWidget(close, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(head)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setMaximumWidth(640)
        scroll.setWidget(content)
        scroll.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.body = QVBoxLayout(content)
        self.body.setContentsMargins(0, 0, 12, 12)
        self.body.setSpacing(12)
        outer.addWidget(scroll, 1)

    def section(self, title: str) -> None:
        if self.body.count():
            self.body.addSpacing(8)
        self.body.addWidget(theme.label(title.upper(), "section"))

    def reload(self) -> None:
        pass


class ProfilesPage(Page):
    changed = Signal()
    delete_requested = Signal(int, str)

    def __init__(self, library: Library):
        super().__init__(tr("profiles.title"))
        self.library = library
        self.hidden: set[int] = set()
        self.body.addWidget(hint(tr("profiles.hint")))
        self.rows = QVBoxLayout()
        self.rows.setSpacing(4)
        self.body.addLayout(self.rows)
        self.body.addStretch(1)

    def reload(self) -> None:
        while self.rows.count():
            widget = self.rows.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        profiles = [p for p in self.library.profiles() if p.id not in self.hidden]
        if not profiles:
            self.rows.addWidget(theme.label(tr("profiles.empty"), "muted"))
        for p in profiles:
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            name = QLineEdit(p.name)
            name.setProperty("flat", True)
            name.editingFinished.connect(lambda e=name, pid=p.id: self._rename(pid, e.text()))
            delete = QToolButton()
            delete.setIcon(theme.icon("trash", theme.DANGER, 16))
            delete.setToolTip(tr("profiles.delete"))
            delete.clicked.connect(lambda _c=False, pid=p.id, e=name:
                                   self.delete_requested.emit(pid, e.text().strip()))
            h.addWidget(name, 1)
            h.addWidget(theme.label(tr("profiles.info", samples=p.samples,
                                       minutes=p.seconds / 60), "muted"))
            h.addWidget(delete)
            self.rows.addWidget(row)

    def _rename(self, profile_id: int, name: str) -> None:
        name = name.strip()
        if name:
            self.library.rename_profile(profile_id, name)
            self.changed.emit()


class _DownloadWorker(QObject):
    progress = Signal(object, object, str)
    finished = Signal(str)

    def __init__(self, models: list[Model]):
        super().__init__()
        self.models = models
        self.cancel = threading.Event()

    def run(self) -> None:
        try:
            errors: list[str] = []
            install_models(self.models, models_dir(), self.progress.emit, self.cancel,
                           errors=errors)
            self.finished.emit("\n".join(errors))
        except Cancelled:
            self.finished.emit("cancelled")
        except Exception as e:
            self.finished.emit(str(e) or type(e).__name__)


class ModelsPanel(QWidget):
    finished = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: _DownloadWorker | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self.hint = hint("")
        layout.addWidget(self.hint)
        self.list = QGridLayout()
        self.list.setHorizontalSpacing(10)
        self.list.setVerticalSpacing(8)
        self.list.setColumnStretch(1, 1)
        layout.addLayout(self.list)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.hide()
        self.status = theme.label("", "secondary", wrap=True)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.start_button = theme.button(tr("models.download"), theme.icon(
            "download", theme.ACCENT_TEXT), "primary")
        self.start_button.clicked.connect(self.start)
        self.cancel_button = theme.button(tr("models.cancel"))
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.hide()
        row.addWidget(self.start_button)
        row.addWidget(self.cancel_button)
        row.addStretch(1)
        layout.addLayout(row)
        self.missing: list[Model] = []
        self.refresh()

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def refresh(self) -> None:
        if self.busy:
            return
        self.missing = missing_models(models_dir())
        total = sum(a.size for m in self.missing for a in m.missing(models_dir()))
        self.hint.setText(tr("models.needed", size=size_text(total)) if self.missing
                          else tr("models.ready"))
        while self.list.count():
            self.list.takeAt(0).widget().deleteLater()
        for row, m in enumerate(ALL_MODELS):
            ok = m not in self.missing
            mark = QLabel()
            mark.setPixmap(theme.pixmap("check" if ok else "download",
                                        theme.SUCCESS if ok else theme.TEXT_MUTED, 16))
            self.list.addWidget(mark, row, 0, Qt.AlignmentFlag.AlignTop)
            self.list.addWidget(theme.label(m.title, wrap=True), row, 1)
            meta = theme.label(f"{size_text(m.size)} · {m.license}", "muted")
            self.list.addWidget(meta, row, 2, Qt.AlignmentFlag.AlignTop)
        self.start_button.setVisible(bool(self.missing))

    def start(self) -> None:
        if self.busy or not self.missing:
            return
        self.start_button.hide()
        self.cancel_button.show()
        self.progress.setValue(0)
        self.progress.show()
        self._set_status(tr("models.connecting"))
        self._thread = QThread(self)
        self._worker = _DownloadWorker(self.missing)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._thread.start()

    def cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel.set()

    def shutdown(self) -> None:
        if self._thread is not None:
            self._worker.cancel.set()
            self._thread.quit()
            self._thread.wait(5000)

    def _set_status(self, text: str, role: str = "secondary") -> None:
        self.status.setText(text)
        self.status.setProperty("role", role)
        self.status.style().polish(self.status)

    def _on_progress(self, done: int, total: int, title: str) -> None:
        self.progress.setValue(int(done * 1000 / total) if total else 0)
        self._set_status(tr("models.progress", title=title, done=size_text(done),
                            total=size_text(total)))

    def _on_finished(self, error: str) -> None:
        self._thread.quit()
        self._thread.wait()
        self._thread = self._worker = None
        self.cancel_button.hide()
        self.progress.hide()
        self.refresh()
        if not error:
            self._set_status("")
        else:
            self.start_button.setText(tr("models.retry"))
            self._set_status(tr("models.stopped") if error == "cancelled" else
                             tr("models.failed", error=error),
                             "secondary" if error == "cancelled" else "error")
        self.finished.emit(not error)


class SettingsPage(Page):
    changed = Signal()

    def __init__(self, settings: Settings):
        super().__init__(tr("settings.title"))
        self.settings = settings
        self.section(tr("settings.processing"))
        layout = form()
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        self.max_speakers = QSpinBox()
        self.max_speakers.setRange(2, MAX_SPEAKERS)
        layout.addRow(tr("settings.max_speakers"), self.max_speakers)
        self.device = QComboBox()
        for key in ("auto", "cpu", "cuda"):
            self.device.addItem(tr(f"settings.device_{key}"), key)
        layout.addRow(tr("settings.device"), self.device)
        self.line_chars = QSpinBox()
        self.line_chars.setRange(20, 80)
        self.line_chars.setSuffix(tr("settings.chars_suffix"))
        layout.addRow(tr("settings.line_chars"), self.line_chars)
        self.body.addLayout(layout)

        self.section(tr("settings.export"))
        self.body.addWidget(hint(tr("settings.export_hint")))
        row = QHBoxLayout()
        self.export_dir = QLineEdit()
        self.export_dir.editingFinished.connect(self._apply)
        choose = theme.button(tr("settings.choose"))
        choose.clicked.connect(self._choose_folder)
        show = theme.button(icon=theme.icon("folder"))
        show.setToolTip(tr("toast.show_folder"))
        show.clicked.connect(lambda: open_folder(export_folder(self.settings)))
        row.addWidget(self.export_dir, 1)
        row.addWidget(choose)
        row.addWidget(show)
        self.body.addLayout(row)

        self.embeddings = QCheckBox(tr("settings.export_embeddings"))
        self.embeddings.toggled.connect(self._apply)
        self.body.addWidget(self.embeddings)
        self.body.addWidget(hint(tr("settings.project_privacy")))

        self.section(tr("settings.models"))
        self.models = ModelsPanel()
        self.body.addWidget(self.models)
        self.body.addWidget(hint(tr("settings.models_dir", path=models_dir())))
        logs = theme.button(tr("settings.logs"), theme.icon("folder"), "ghost")
        logs.clicked.connect(lambda: open_folder(log_dir()))
        self.body.addWidget(logs, 0, Qt.AlignmentFlag.AlignLeft)
        self.body.addStretch(1)

        self.max_speakers.valueChanged.connect(self._apply)
        self.device.currentIndexChanged.connect(self._apply)
        self.line_chars.valueChanged.connect(self._apply)
        self.reload()

    def reload(self) -> None:
        s = self.settings
        for widget in (self.max_speakers, self.device, self.line_chars):
            widget.blockSignals(True)
        self.max_speakers.setValue(s.max_speakers)
        self.device.setCurrentIndex(max(0, self.device.findData(s.device)))
        self.line_chars.setValue(s.subtitle_line_chars)
        for widget in (self.max_speakers, self.device, self.line_chars):
            widget.blockSignals(False)
        self.export_dir.setText(str(export_folder(s)))
        self.embeddings.blockSignals(True)
        self.embeddings.setChecked(s.export_embeddings)
        self.embeddings.blockSignals(False)
        self.models.refresh()

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, tr("settings.choose"),
                                                str(export_folder(self.settings)))
        if path:
            self.export_dir.setText(path)
            self._apply()

    def _apply(self) -> None:
        s = self.settings
        s.max_speakers = self.max_speakers.value()
        s.device = self.device.currentData()
        s.subtitle_line_chars = self.line_chars.value()
        s.export_embeddings = self.embeddings.isChecked()
        folder = self.export_dir.text().strip()
        s.export_dir = folder if folder and Path(folder) != export_folder(Settings()) else ""
        s.save()
        self.changed.emit()


def _card(view: QWidget, width: int, margins: tuple[int, int, int, int], spacing: int,
          frame: QFrame | None = None) -> QVBoxLayout:
    if frame is None:
        frame = QFrame()
        frame.setProperty("role", "card")
    frame.setMaximumWidth(width)
    row = QHBoxLayout()
    row.addStretch(1)
    row.addWidget(frame, 10)
    row.addStretch(1)
    outer = QVBoxLayout(view)
    outer.addStretch(2)
    outer.addLayout(row)
    outer.addStretch(3)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return layout


class EmptyView(QWidget):
    add_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        card = QFrame()
        card.setObjectName("dropzone")
        card.setStyleSheet(
            f"QFrame#dropzone {{ border: 2px dashed {theme.BORDER_STRONG}; border-radius: 16px; }}"
        )
        layout = _card(self, 520, (36, 40, 36, 40), 12, card)
        icon = QLabel()
        icon.setPixmap(theme.pixmap("upload", theme.TEXT_MUTED, 40))
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title = theme.label(tr("states.drop_title"), "title")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint = theme.label(tr("states.drop_hint"), "muted", wrap=True)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        button = theme.button(tr("states.choose_files"), theme.icon("plus", theme.ACCENT_TEXT),
                              "primary")
        button.clicked.connect(self.add_requested)
        layout.addWidget(icon)
        layout.addWidget(title)
        layout.addWidget(hint)
        layout.addSpacing(6)
        layout.addWidget(button, 0, Qt.AlignmentFlag.AlignCenter)


class ProcessingView(QWidget):
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = _card(self, 560, (26, 24, 26, 22), 14)
        self.title = theme.label(tr("states.processing"), "title")
        layout.addWidget(self.title)
        self.rows: dict[str, tuple[QLabel, QLabel, QLabel]] = {}
        for key, _ in STAGES:
            row = QHBoxLayout()
            mark = QLabel()
            mark.setFixedWidth(20)
            name = QLabel(tr(f"stages.{key}"))
            detail = theme.label(role="muted")
            row.addWidget(mark)
            row.addWidget(name)
            row.addStretch(1)
            row.addWidget(detail)
            layout.addLayout(row)
            self.rows[key] = (mark, name, detail)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        layout.addSpacing(4)
        layout.addWidget(self.bar)
        bottom = QHBoxLayout()
        self.elapsed = theme.label(role="muted")
        self.cancel = theme.button(tr("states.cancel"))
        self.cancel.clicked.connect(self.cancel_requested)
        bottom.addWidget(self.elapsed, 1)
        bottom.addWidget(self.cancel)
        layout.addLayout(bottom)
        self._started = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)

    def show_state(self, state: dict | None) -> None:
        state = state or {}
        queued = state.get("queued", False)
        self.title.setText(tr("states.queued" if queued else "states.processing"))
        current = state.get("stage")
        keys = [k for k, _ in STAGES]
        index = keys.index(current) if current in keys else -1
        for i, key in enumerate(keys):
            mark, name, detail = self.rows[key]
            if i < index:
                mark.setPixmap(theme.pixmap("check", theme.SUCCESS, 16))
                name.setProperty("role", "secondary")
                detail.setText(state.get("details", {}).get(key, ""))
            elif i == index:
                mark.setPixmap(theme.pixmap("clock", theme.ACCENT, 16))
                name.setProperty("role", "")
                value = state.get("value", 0.0)
                text = state.get("details", {}).get(key, "")
                detail.setText(f"{text}  {int(value * 100)}%" if value > 0 else text)
            else:
                mark.clear()
                name.setProperty("role", "muted")
                detail.setText("")
            name.style().polish(name)
        self.bar.setValue(int(state.get("overall", 0.0) * 1000))
        self._started = state.get("started", 0.0)
        self.cancel.setText(tr("states.dequeue" if queued else "states.cancel"))
        self._tick()
        if self._started:
            self._timer.start()
        else:
            self._timer.stop()

    def _tick(self) -> None:
        if not self._started:
            self.elapsed.setText("")
            return
        seconds = int(time.monotonic() - self._started)
        self.elapsed.setText(tr("states.elapsed", minutes=seconds // 60, seconds=seconds % 60))


class MessageView(QWidget):
    action_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = _card(self, 520, (26, 24, 26, 22), 12)
        head = QHBoxLayout()
        self.icon = QLabel()
        self.title = theme.label("", "title", wrap=True)
        head.addWidget(self.icon)
        head.addWidget(self.title, 1)
        layout.addLayout(head)
        self.text = theme.label("", "secondary", wrap=True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.text)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(140)
        layout.addWidget(self.details)
        row = QHBoxLayout()
        row.addStretch(1)
        self.button = theme.button(kind="primary")
        self.button.clicked.connect(self.action_requested)
        row.addWidget(self.button)
        layout.addLayout(row)

    def show_message(self, kind: str, title: str, text: str, button: str,
                     details: str = "") -> None:
        name, color = ("alert", theme.DANGER) if kind == "error" else ("wave", theme.ACCENT)
        self.icon.setPixmap(theme.pixmap(name, color, 24))
        self.title.setText(title)
        self.text.setText(text)
        self.button.setText(button)
        self.details.setPlainText(details)
        self.details.setVisible(bool(details))


def _check(group: QButtonGroup, key: str) -> None:
    for button in group.buttons():
        button.setChecked(button.property("key") == key)


class ProcessPanel(QWidget):
    start_requested = Signal(dict)
    cancel_requested = Signal()

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.has_profiles = False
        layout = _card(self, 480, (26, 24, 26, 22), 14)
        layout.addWidget(theme.label(tr("process.title"), "title"))
        self.subject = theme.label("", "secondary", wrap=True)
        layout.addWidget(self.subject)
        self.form = form()
        self.language = QComboBox()
        for code in LANGUAGES:
            self.language.addItem(language_name(code), code)
        self.form.addRow(tr("process.language"), self.language)
        self.speakers = QComboBox()
        self.speakers.addItem(tr("process.speakers_auto"), 0)
        for n in range(1, MAX_SPEAKERS + 1):
            self.speakers.addItem(str(n), n)
        self.form.addRow(tr("process.speakers"), self.speakers)
        seg, self.diarizer = theme.segmented(
            [("pyannote", tr("process.precise")), ("sherpa", tr("process.fast"))], "pyannote")
        self.form.addRow(tr("process.diarization"), seg)
        self.whisper_row = QWidget()
        row = QHBoxLayout(self.whisper_row)
        row.setContentsMargins(0, 0, 0, 0)
        seg, self.whisper = theme.segmented(
            [("small", tr("process.whisper_small")),
             ("large-v3-turbo", tr("process.whisper_turbo"))], "small")
        row.addWidget(seg)
        row.addStretch(1)
        self.form.addRow(tr("process.whisper"), self.whisper_row)
        layout.addLayout(self.form)
        self.identify = QCheckBox(tr("process.identify"))
        layout.addWidget(self.identify)
        self.note = hint("")
        layout.addWidget(self.note)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel = theme.button(tr("common.cancel"))
        self.cancel.clicked.connect(self.cancel_requested)
        self.start = theme.button(kind="primary")
        self.start.clicked.connect(lambda: self.start_requested.emit(self.options()))
        buttons.addWidget(self.cancel)
        buttons.addWidget(self.start)
        layout.addSpacing(4)
        layout.addLayout(buttons)
        self.language.currentIndexChanged.connect(self._update)

    def prepare(self, subject: str, count: int, has_profiles: bool, cancellable: bool) -> None:
        s = self.settings
        self.subject.setText(subject)
        self.subject.setVisible(bool(subject))
        self.language.setCurrentIndex(max(0, self.language.findData(s.language)))
        self.speakers.setCurrentIndex(max(0, self.speakers.findData(s.num_speakers)))
        pyannote_ready = PYANNOTE.installed(models_dir())
        precise = self.diarizer.buttons()[0]
        precise.setEnabled(pyannote_ready)
        precise.setToolTip("" if pyannote_ready else tr("process.no_pyannote"))
        _check(self.diarizer, s.diarizer if pyannote_ready else "sherpa")
        _check(self.whisper, s.whisper_model)
        self.identify.setChecked(s.identify_speakers)
        self.identify.setVisible(has_profiles)
        self.has_profiles = has_profiles
        self.start.setText(tr("process.start") if count == 1 else
                           tr("process.start_many", count=count))
        self.cancel.setVisible(cancellable)
        self._update()

    def _update(self) -> None:
        code = self.language.currentData()
        self.form.setRowVisible(self.whisper_row, code != "ru")
        self.note.setText(tr({"ru": "process.note_ru", "auto": "process.note_auto"}.get(
            code, "process.note_other")))

    def options(self) -> dict:
        s = self.settings
        s.language = self.language.currentData()
        s.num_speakers = self.speakers.currentData()
        s.diarizer = self.diarizer.checkedButton().property("key")
        s.whisper_model = self.whisper.checkedButton().property("key")
        if self.has_profiles:
            s.identify_speakers = self.identify.isChecked()
        s.save()
        return {"language": s.language, "num_speakers": s.num_speakers,
                "max_speakers": s.max_speakers, "diarizer": s.diarizer,
                "whisper_model": s.whisper_model, "device": s.device,
                "identify": s.identify_speakers}
