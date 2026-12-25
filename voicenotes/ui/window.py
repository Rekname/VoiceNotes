import logging
import re
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from voicenotes.audio import SUPPORTED_EXTENSIONS, probe_duration
from voicenotes.config import Settings, models_dir, tr
from voicenotes.diar import identify_speakers, speaker_intervals
from voicenotes.engines import language_name
from voicenotes.hub import LLM
from voicenotes.library import (
    EXTENSION,
    Library,
    ProjectError,
    Recording,
    export_project,
    import_project,
)
from voicenotes.models import (
    Summary,
    Transcript,
    default_speaker_name,
    document_markdown,
    render_subtitles,
    summary_text,
    transcript_text,
)
from voicenotes.ui import theme
from voicenotes.ui.pages import (
    EmptyView,
    MessageView,
    ProcessingView,
    ProcessPanel,
    ProfilesPage,
    SettingsPage,
    export_folder,
    open_folder,
)
from voicenotes.ui.panels import (
    Inspector,
    LibraryPanel,
    Player,
    PlayerBar,
    SpeakerTimeline,
    short_date,
)
from voicenotes.ui.chat import ChatTab
from voicenotes.ui.tasks import ProcessingQueue, Task
from voicenotes.ui.transcript import SubtitlesTab, SummaryTab, TranscriptView

log = logging.getLogger(__name__)
UNDO_MS = 6000
AUTOSAVE_MS = 1500
CLOSE_AGAIN_S = 5.0


def safe_filename(title: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\s]+', " ", title).strip(" .")
    name = re.sub(r"[\x00-\x1f]", "", name)[:120].rstrip(" .")
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", name.split(".")[0], re.IGNORECASE):
        name = "_" + name
    return name or tr("common.untitled")


class Toast(QFrame):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("Toast")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QHBoxLayout(self)
        layout.setSpacing(10)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.action = theme.button(kind="link")
        self.action.clicked.connect(self._on_action)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.action)
        self._callback = None
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_text(self, text: str, ms: int = 2600, action: str = "", callback=None,
                  error: bool = False) -> None:
        self.label.setText(text)
        self.label.setProperty("role", "error" if error else "")
        self.label.style().polish(self.label)
        self._callback = callback
        self.action.setText(action)
        self.action.setVisible(bool(action))
        self.layout().setContentsMargins(14, 6, 6 if action else 14, 6)
        self.reposition()
        self.raise_()
        self.show()
        self._timer.start(ms)

    def reposition(self) -> None:
        parent = self.parentWidget()
        limit = max(200, min(620, parent.width() - 80))
        width = self.label.fontMetrics().horizontalAdvance(self.label.text()) + 4
        self.label.setFixedWidth(min(width, limit))
        self.adjustSize()
        self.move((parent.width() - self.width()) // 2, parent.height() - self.height() - 24)

    def _on_action(self) -> None:
        callback, self._callback = self._callback, None
        self.hide()
        if callback:
            callback()


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings, library: Library):
        super().__init__()
        self.settings = settings
        self.library = library
        self.recording: Recording | None = None
        self.transcript: Transcript | None = None
        self.dirty = False
        self.summary_task: Task | None = None
        self.summary_rec: str | None = None
        self.profile_task: Task | None = None
        self._matches: list[int] = []
        self._match_index = -1
        self._batch: list[str] = []
        self._hidden: str | None = None
        self._pending = None
        self._close_warned = float("-inf")

        self.setWindowTitle("VoiceNotes")
        self.setWindowIcon(theme.app_icon())
        self.setAcceptDrops(True)
        self.resize(1360, 860)
        self.setMinimumSize(980, 620)

        self.player = Player(self)
        self.queue = ProcessingQueue(library, self)
        self._undo_timer = QTimer(self)
        self._undo_timer.setSingleShot(True)
        self._undo_timer.timeout.connect(self._commit_pending)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(AUTOSAVE_MS)
        self._save_timer.timeout.connect(self.save)
        self._build()
        self._connect()
        self._shortcuts()
        self._restore_geometry()
        self.reload_library()
        self._show_recording(None)

    def _build(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(1)
        self.splitter = splitter

        self.library_panel = LibraryPanel()
        self.library_panel.setMinimumWidth(220)
        center = QWidget()
        center.setObjectName("CenterPanel")
        center.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.inspector = Inspector()
        self.inspector.setMinimumWidth(260)
        splitter.addWidget(self.library_panel)
        splitter.addWidget(center)
        splitter.addWidget(self.inspector)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([270, 790, 300])
        self.setCentralWidget(splitter)

        outer = QVBoxLayout(center)
        outer.setContentsMargins(28, 20, 28, 12)
        self.pages = QStackedWidget()
        outer.addWidget(self.pages)
        self.recording_view = QWidget()
        self.profiles_page = ProfilesPage(self.library)
        self.settings_page = SettingsPage(self.settings)
        for w in (self.recording_view, self.profiles_page, self.settings_page):
            self.pages.addWidget(w)
        layout = QVBoxLayout(self.recording_view)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        titles = QVBoxLayout()
        titles.setSpacing(2)
        self.title = QLineEdit()
        self.title.setProperty("flat", True)
        font = QApplication.font("QLabel")
        font.setPointSizeF(15)
        font.setWeight(QFont.Weight.DemiBold)
        self.title.setFont(font)
        self.meta = theme.label(role="muted")
        self.meta.setIndent(5)
        titles.addWidget(self.title)
        titles.addWidget(self.meta)
        layout.addLayout(titles)

        self.player_card = QFrame()
        self.player_card.setProperty("role", "card")
        card = QVBoxLayout(self.player_card)
        card.setContentsMargins(14, 10, 14, 12)
        card.setSpacing(10)
        self.player_bar = PlayerBar(self.player)
        self.timeline = SpeakerTimeline()
        card.addWidget(self.player_bar)
        card.addWidget(self.timeline)
        layout.addWidget(self.player_card)

        self.stack = QStackedWidget()
        self.empty_view = EmptyView()
        self.processing_view = ProcessingView()
        self.message_view = MessageView()
        self.process_panel = ProcessPanel(self.settings)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        transcript_page = QWidget()
        tp = QVBoxLayout(transcript_page)
        tp.setContentsMargins(0, 6, 0, 0)
        self.transcript_view = TranscriptView()
        tp.addWidget(self.transcript_view)
        self.subtitles_tab = SubtitlesTab(self.settings)
        self.summary_tab = SummaryTab(self.settings)
        self.tabs.addTab(transcript_page, tr("main.tab_transcript"))
        self.tabs.addTab(self.subtitles_tab, tr("main.tab_subtitles"))
        self.tabs.addTab(self.summary_tab, tr("main.tab_summary"))
        self.search_bar = self._search_bar()
        self.chat_tab = ChatTab()
        self.chat_tab.requested.connect(self.ask_question)
        self.chat_tab.speed.connect(lambda rate, avg: self.inspector.set_rate("chat", rate, avg))
        self.chat_tab.seek_requested.connect(lambda t: self.player.seek(t, play=True))
        self.tabs.addTab(self.chat_tab, tr("chat.title"))
        self.tabs.setCornerWidget(self.search_bar, Qt.Corner.TopRightCorner)
        self.tabs.currentChanged.connect(lambda i: self.search_bar.setVisible(i == 0))

        for w in (self.empty_view, self.processing_view, self.message_view, self.process_panel,
                  self.tabs):
            self.stack.addWidget(w)
        layout.addWidget(self.stack, 1)
        self.toast = Toast(center)

    def _search_bar(self) -> QWidget:
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 4)
        h.setSpacing(2)
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("main.search"))
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(230)
        self.search.addAction(theme.icon("search", theme.TEXT_MUTED, 16),
                              QLineEdit.ActionPosition.LeadingPosition)
        self.search_count = theme.label(role="muted")
        self.search_count.setMinimumWidth(56)
        self.search_count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        prev_button = QToolButton()
        prev_button.setText("↑")
        prev_button.setToolTip(tr("main.search_prev"))
        prev_button.clicked.connect(lambda: self._jump_match(-1))
        next_button = QToolButton()
        next_button.setText("↓")
        next_button.setToolTip(tr("main.search_next"))
        next_button.clicked.connect(lambda: self._jump_match(1))
        h.addWidget(self.search)
        h.addWidget(self.search_count)
        h.addWidget(prev_button)
        h.addWidget(next_button)
        return box

    def _connect(self) -> None:
        lp = self.library_panel
        lp.selected.connect(self.open_recording)
        lp.add_requested.connect(self.choose_files)
        lp.rename_requested.connect(self.rename_recording)
        lp.delete_requested.connect(self.delete_recording)
        lp.reprocess_requested.connect(self.reprocess)
        lp.export_requested.connect(self.export_project_for)
        lp.profiles_requested.connect(self.show_profiles)
        lp.settings_requested.connect(self.show_settings)
        lp.search_changed.connect(lambda _q: self.reload_library())

        self.empty_view.add_requested.connect(self.choose_files)
        self.processing_view.cancel_requested.connect(self._cancel_current)
        self.message_view.action_requested.connect(self._reprocess_current)
        self.process_panel.start_requested.connect(self._start_processing)
        self.process_panel.cancel_requested.connect(lambda: self._show_view(self.recording))
        self.title.editingFinished.connect(self._commit_title)

        self.profiles_page.closed.connect(self._close_page)
        self.profiles_page.changed.connect(self._refresh_inspector)
        self.profiles_page.delete_requested.connect(self._delete_profile)
        self.settings_page.closed.connect(self._close_page)
        self.settings_page.models.finished.connect(self._on_models_finished)

        self.queue.changed.connect(self._on_queue_changed)
        self.queue.finished.connect(lambda rec_id: self._on_job_end(rec_id, "toast.job_done"))
        self.queue.failed.connect(lambda rec_id, *_: self._on_job_end(rec_id, "toast.job_failed"))
        self.queue.cancelled.connect(self._on_job_end)

        self.player.position_changed.connect(self._on_position)
        self.player.error.connect(lambda msg: self.toast.show_text(tr("toast.player", error=msg)))
        self.timeline.seek_requested.connect(lambda t: self.player.seek(t))
        self.transcript_view.seek_requested.connect(lambda t: self.player.seek(t, play=True))
        self.transcript_view.edited.connect(self._on_edited)
        self.transcript_view.speaker_requested.connect(self._new_speaker_for)

        self.search.textChanged.connect(self._on_search)
        self.search.returnPressed.connect(lambda: self._jump_match(1))

        ins = self.inspector
        ins.speaker_renamed.connect(self._rename_speaker)
        ins.save_profile.connect(self._save_profile)
        ins.unlink_profile.connect(self._unlink_profile)
        ins.identify_requested.connect(self._identify)
        ins.export_requested.connect(self.export)
        ins.copy_requested.connect(self.copy_export)
        ins.reprocess_requested.connect(self._reprocess_current)

        self.subtitles_tab.copy_requested.connect(self._copy_text)
        self.summary_tab.generate_requested.connect(self.generate_summary)
        self.summary_tab.seek_requested.connect(lambda t: self.player.seek(t, play=True))
        self.summary_tab.cancel_requested.connect(
            lambda: self.summary_task.cancel() if self.summary_task else None
        )
        self.summary_tab.copy_requested.connect(
            lambda level: self._copy_text(summary_text(self.transcript, level))
        )
        self.settings_page.changed.connect(self.subtitles_tab.invalidate)

    def _shortcuts(self) -> None:
        def add(seq, slot, text_safe: bool = False) -> None:
            shortcut = QShortcut(QKeySequence(seq), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(slot if text_safe else self._guard(slot))

        add(Qt.Key.Key_Space, self.player.toggle)
        add(Qt.Key.Key_Left, lambda: self.player.skip(-5))
        add(Qt.Key.Key_Right, lambda: self.player.skip(5))
        add(QKeySequence.StandardKey.Save, self.save, True)
        add(QKeySequence.StandardKey.Open, self.choose_files, True)
        add(QKeySequence.StandardKey.Find, self._focus_search, True)
        prev_match = QAction(self)
        prev_match.setShortcut(QKeySequence("Shift+Return"))
        prev_match.triggered.connect(lambda: self._jump_match(-1))
        self.search.addAction(prev_match)

    def _guard(self, slot):
        def run() -> None:
            focus = QApplication.focusWidget()
            if isinstance(focus, (QLineEdit, QPlainTextEdit, QTextEdit)):
                return
            slot()
        return run

    def _restore_geometry(self) -> None:
        qs = QSettings("VoiceNotes", "VoiceNotes")
        if isinstance(geometry := qs.value("geometry"), QByteArray):
            self.restoreGeometry(geometry)
        if isinstance(state := qs.value("splitter"), QByteArray):
            self.splitter.restoreState(state)

    def reload_library(self, select: str | None = None) -> None:
        recordings = [r for r in self.library.recordings(self.library_panel.search.text())
                      if r.id != self._hidden]
        self.library_panel.set_recordings(recordings, keep=select)
        for rec_id, state in self.queue.states.items():
            status = "queued" if state.get("queued") else "processing"
            self.library_panel.set_progress(rec_id, state.get("overall", 0.0), status)

    def choose_files(self) -> None:
        patterns = " ".join(f"*{e}" for e in (*SUPPORTED_EXTENSIONS, EXTENSION))
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr("main.add_title"), self.settings.last_dir,
            f"{tr('files.audio', patterns=patterns)};;{tr('files.all')}",
        )
        if paths:
            self.settings.last_dir = str(Path(paths[0]).parent)
            self.settings.save()
            self.open_paths([Path(p) for p in paths])

    def open_paths(self, paths: list[Path]) -> None:
        projects = [p for p in paths if p.suffix.lower() == EXTENSION]
        audio = [p for p in paths if p.suffix.lower() != EXTENSION]
        if projects:
            self.import_projects(projects)
        if audio:
            self.add_files(audio)

    def add_files(self, paths: list[Path]) -> None:
        paths = [p for p in paths if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.is_file()]
        if not paths:
            self.show_error(tr("main.unsupported", formats=", ".join(SUPPORTED_EXTENSIONS)))
            return
        added: list[Recording] = []
        errors: list[str] = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for path in paths:
                try:
                    added.append(self.library.add(path, duration=probe_duration(path)))
                except OSError as e:
                    errors.append(tr("main.add_failed", name=path.name, error=e))
        finally:
            QApplication.restoreOverrideCursor()
        if errors:
            self.show_error("\n".join(errors))
        if added:
            self._batch = [rec.id for rec in added]
            self.reload_library(select=added[0].id)
            self.open_recording(added[0].id, force=True)

    def import_projects(self, paths: list[Path]) -> None:
        last = None
        errors: list[str] = []
        for path in paths:
            try:
                last = import_project(path, self.library)
            except ProjectError as e:
                errors.append(tr("main.open_failed", name=path.name, error=e))
        if last:
            self.reload_library(select=last.id)
            self.open_recording(last.id)
            self.toast.show_text(tr("toast.project_added"))
        if errors:
            self.show_error("\n".join(errors))

    def rename_recording(self, rec_id: str) -> None:
        self.open_recording(rec_id)
        if self.recording and self.recording.id == rec_id:
            self.title.setFocus()
            self.title.selectAll()

    def _commit_title(self) -> None:
        rec = self.recording
        title = self.title.text().strip()
        if rec is None or title == rec.title:
            return
        if title:
            self.library.rename(rec.id, title)
            rec.title = title
            self.reload_library()
        self._update_header()

    def delete_recording(self, rec_id: str) -> None:
        rec = self.library.get(rec_id)
        if rec is None:
            return
        self._commit_pending()
        self.queue.cancel(rec_id)
        if self.recording and self.recording.id == rec_id:
            self._autosave()
            self._show_recording(None)
        self._hidden = rec_id
        self.reload_library()

        def commit() -> None:
            self._hidden = None
            self.library.delete(rec_id)

        def restore() -> None:
            self._hidden = None
            self.reload_library(select=rec_id)
            self.open_recording(rec_id)

        self._defer(tr("toast.deleted", title=rec.title), commit, restore)

    def _delete_profile(self, profile_id: int, name: str) -> None:
        self._commit_pending()
        self.profiles_page.hidden.add(profile_id)
        self.profiles_page.reload()

        def commit() -> None:
            self.profiles_page.hidden.discard(profile_id)
            self.library.delete_profile(profile_id)
            if self.transcript and self.transcript.unlink_profile(profile_id):
                self.transcript_view.viewport().update()
            self._refresh_inspector()

        def restore() -> None:
            self.profiles_page.hidden.discard(profile_id)
            self.profiles_page.reload()

        self._defer(tr("toast.profile_deleted", name=name), commit, restore)

    def _defer(self, text: str, commit, restore) -> None:
        self._pending = (commit, restore)
        self._undo_timer.start(UNDO_MS)
        self.toast.show_text(text, UNDO_MS, tr("toast.undo"), self._undo_pending)

    def _commit_pending(self) -> None:
        self._undo_timer.stop()
        if self._pending:
            commit, _ = self._pending
            self._pending = None
            commit()

    def _undo_pending(self) -> None:
        self._undo_timer.stop()
        if self._pending:
            _, restore = self._pending
            self._pending = None
            restore()

    def _reprocess_current(self) -> None:
        if self.recording:
            self.reprocess(self.recording.id)

    def reprocess(self, rec_id: str) -> None:
        if self.queue.busy(rec_id) or rec_id == self._hidden:
            return
        self.open_recording(rec_id)
        if self.recording and self.recording.id == rec_id:
            self._autosave()
            self._show_view(self.recording, process=True)

    def _start_processing(self, options: dict) -> None:
        rec = self.recording
        if rec is None:
            return
        ids = self._batch if rec.id in self._batch else [rec.id]
        self._batch = []
        for rec_id in ids:
            if rec_id != self._hidden and self.library.get(rec_id):
                self.queue.enqueue(rec_id, options)
        self.reload_library()
        self._show_recording(self.library.get(rec.id))

    def _autosave(self) -> None:
        if self.dirty:
            self.save()

    def open_recording(self, rec_id: str, force: bool = False) -> None:
        self._close_page()
        if self.recording and self.recording.id == rec_id and not force:
            return
        self._autosave()
        self.library_panel.select(rec_id, emit=False)
        self._show_recording(self.library.get(rec_id))

    def _show_recording(self, rec: Recording | None) -> None:
        self.recording = rec
        self.transcript = rec.transcript if rec else None
        self._set_dirty(False)
        self.player.load(rec.audio_path if rec and rec.audio_path.exists() else None,
                         rec.duration if rec else 0.0)
        self._update_header()
        self.search.clear()

        has_audio = bool(rec and rec.audio_path.exists())
        self.player_card.setVisible(rec is not None)
        self.player_bar.set_enabled(has_audio)
        self.timeline.setVisible(bool(self.transcript and self.transcript.segments))
        self._load_transcript()
        self._show_view(rec)
        if self.summary_task and self.summary_rec == (rec.id if rec else None):
            self.summary_tab.start()
        elif self.summary_tab.busy:
            self.summary_tab.stop()

    def _show_view(self, rec: Recording | None, process: bool = False) -> None:
        if rec is None:
            view = self.empty_view
        elif self.queue.busy(rec.id):
            self.processing_view.show_state(self.queue.states[rec.id])
            view = self.processing_view
        elif process or (self.transcript is None and rec.status != "error"):
            count = len(self._batch) if rec.id in self._batch else 1
            subject = tr("main.files_count", count=count) if count > 1 else ""
            self.process_panel.prepare(subject, count, bool(self.library.profiles()),
                                       rec.status == "error" or self.transcript is not None)
            view = self.process_panel
        elif rec.status == "error":
            self.message_view.show_message("error", tr("message.error_title"),
                                           tr("message.error_text"), tr("message.error_button"),
                                           rec.error)
            view = self.message_view
        elif not self.transcript.segments:
            self.message_view.show_message("info", tr("message.empty_title"),
                                           tr("message.empty_text"), tr("message.error_button"))
            view = self.message_view
        else:
            view = self.tabs
        self.stack.setCurrentWidget(view)
        self.inspector.setVisible(view is self.tabs
                                  and self.pages.currentWidget() is self.recording_view)

    def _show_page(self, page) -> None:
        page.reload()
        self.pages.setCurrentWidget(page)
        self.inspector.hide()

    def _close_page(self) -> None:
        if self.pages.currentWidget() is not self.recording_view:
            self.pages.setCurrentWidget(self.recording_view)
            self.inspector.setVisible(self.stack.currentWidget() is self.tabs)

    def _load_transcript(self) -> None:
        tr = self.transcript
        duration = self.recording.duration if self.recording else 0.0
        self.transcript_view.set_transcript(tr)
        self.timeline.set_transcript(tr, duration)
        self.subtitles_tab.set_transcript(tr)
        self.summary_tab.set_transcript(tr)
        if tr is not self.chat_tab.transcript:
            self.inspector.set_rate("summary", 0)
            self.inspector.set_rate("chat", 0)
        self.chat_tab.set_recording(self.recording.id if self.recording else None, tr)
        self._refresh_inspector()

    def _refresh_inspector(self) -> None:
        profiles = self.library.profiles()
        self.inspector.set_transcript(self.transcript, {p.id: p.name for p in profiles},
                                      bool(profiles))

    def _update_header(self) -> None:
        rec = self.recording
        self.title.setReadOnly(rec is None)
        self.title.setToolTip("" if rec is None else tr("main.title_tip"))
        if rec is None:
            self.title.setText(tr("main.welcome"))
            self.meta.setText(tr("main.welcome_hint"))
            self.setWindowTitle("VoiceNotes")
            return
        self.title.setText(rec.title)
        self.title.setCursorPosition(0)
        parts = [short_date(rec.created_at), rec.source_name]
        if self.transcript:
            parts.insert(1, language_name(self.transcript.language))
        self.meta.setText(" · ".join(p for p in parts if p))
        self.setWindowTitle(f"{rec.title} — VoiceNotes")

    def _set_dirty(self, dirty: bool) -> None:
        self.dirty = dirty
        if dirty:
            self._save_timer.start()
        else:
            self._save_timer.stop()

    def _on_edited(self) -> None:
        self._set_dirty(True)
        self.timeline.set_transcript(self.transcript, self.recording.duration)
        self.subtitles_tab.invalidate()
        self.summary_tab.refresh()
        self.chat_tab.set_recording(self.recording.id, self.transcript)
        self._refresh_inspector()
        self.transcript_view.viewport().update()

    def save(self) -> None:
        if not self.dirty or not self.recording or not self.transcript:
            return
        stored = self.library.get(self.recording.id)
        if stored and stored.transcript:
            for level, summary in stored.transcript.summaries.items():
                self.transcript.summaries.setdefault(level, summary)
        self.library.save_transcript(self.recording.id, self.transcript)
        self._set_dirty(False)

    def _on_position(self, seconds: float) -> None:
        self.timeline.set_position(seconds)
        self.transcript_view.set_position(seconds, self.player.playing)

    def _focus_search(self) -> None:
        if self.stack.currentWidget() is self.tabs:
            self.tabs.setCurrentIndex(0)
            self.search.setFocus()
            self.search.selectAll()

    def _on_search(self, text: str) -> None:
        self._matches = self.transcript_view.set_query(text)
        self._match_index = -1
        if not text.strip():
            self.search_count.setText("")
        elif not self._matches:
            self.search_count.setText(tr("main.search_none"))
        else:
            self._jump_match(1)

    def _jump_match(self, step: int) -> None:
        if not self._matches:
            return
        self._match_index = (self._match_index + step) % len(self._matches)
        self.transcript_view.reveal(self._matches[self._match_index])
        self.search_count.setText(tr("main.search_count", index=self._match_index + 1,
                                     total=len(self._matches)))

    def _cancel_current(self) -> None:
        if self.recording:
            self.queue.cancel(self.recording.id)

    def _on_queue_changed(self, rec_id: str) -> None:
        state = self.queue.states.get(rec_id)
        if state is None:
            return
        status = "queued" if state.get("queued") else "processing"
        self.library_panel.set_progress(rec_id, state.get("overall", 0.0), status)
        if self.recording and self.recording.id == rec_id:
            if self.stack.currentWidget() is not self.processing_view:
                self._show_view(self.recording)
            self.processing_view.show_state(state)

    def _on_job_end(self, rec_id: str, toast: str = "") -> None:
        rec = self.library.get(rec_id)
        if rec:
            self.library_panel.update_recording(rec)
        if self.recording and self.recording.id == rec_id:
            self._show_recording(rec)
        elif rec and toast:
            self.toast.show_text(tr(toast, title=rec.title))

    def _rename_speaker(self, key: str, name: str) -> None:
        if self.transcript and key in self.transcript.speakers:
            self.transcript.speakers[key].name = name
            self._on_edited()

    def _new_speaker_for(self, row: int) -> None:
        if not self.transcript:
            return
        speaker = self.transcript.new_speaker()
        self.transcript_view.set_speaker(row, speaker.key)
        self.inspector.focus_speaker(speaker.key)

    def _save_profile(self, key: str) -> None:
        if not self.transcript or not self.recording or self.profile_task:
            return
        speaker = self.transcript.speakers[key]
        if speaker.name in {default_speaker_name(i) for i in range(len(self.transcript.speakers))}:
            self.toast.show_text(tr("toast.name_first"), 5000)
            self.inspector.focus_speaker(key)
            return
        existing = next((p for p in self.library.profiles()
                         if p.name.casefold() == speaker.name.casefold()), None)
        intervals = speaker_intervals(key, self.transcript.segments)
        task = Task("voicenotes.pipeline:speaker_embedding",
                    {"audio_path": str(self.recording.audio_path), "intervals": intervals}, self)
        rec_id = self.recording.id
        self.profile_task = task
        self.toast.show_text(tr("toast.building_profile"), 8000)

        def done(result: dict) -> None:
            self.profile_task = None
            vector = np.asarray(result["embedding"], dtype=np.float32)
            if existing:
                pid, name = existing.id, existing.name
                self.library.extend_profile(pid, vector, result["seconds"])
            else:
                name = speaker.name
                pid = self.library.add_profile(name, vector, result["seconds"])
            current = self.transcript if self.recording and self.recording.id == rec_id else None
            if current and key in current.speakers:
                sp = current.speakers[key]
                sp.name, sp.profile_id, sp.similarity = name, pid, None
                sp.embedding = vector.tolist()
                self._on_edited()
            self.toast.show_text(tr("toast.profile_extended" if existing else "toast.profile_saved",
                                    name=name))

        def failed(message: str, _tb: str) -> None:
            self.profile_task = None
            self.show_error(tr("main.profile_failed", error=message))

        task.finished.connect(done)
        task.failed.connect(failed)
        task.cancelled.connect(lambda: setattr(self, "profile_task", None))
        task.start()

    def _unlink_profile(self, key: str) -> None:
        if self.transcript and key in self.transcript.speakers:
            speaker = self.transcript.speakers[key]
            speaker.profile_id = speaker.similarity = None
            self._on_edited()

    def _identify(self) -> None:
        if not self.transcript:
            return
        profiles = self.library.profiles()
        count = identify_speakers(self.transcript.speakers, {p.id: p.embedding for p in profiles},
                                  {p.id: p.name for p in profiles})
        if count:
            self._on_edited()
            self.toast.show_text(tr("toast.identified", count=count))
        else:
            self.toast.show_text(tr("toast.no_matches"))

    def show_profiles(self) -> None:
        self._show_page(self.profiles_page)

    def show_settings(self) -> None:
        self._show_page(self.settings_page)

    def _on_models_finished(self, ok: bool) -> None:
        self.toast.show_text(tr("toast.models_ready" if ok else "toast.models_failed"), 5000,
                             error=not ok)

    def show_error(self, text: str) -> None:
        self.toast.show_text(text, 6000, error=True)

    def bring_to_front(self) -> None:
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()

    def ask_question(self, question: str) -> None:
        if self.summary_task:
            self.toast.show_text(tr("toast.summary_busy"))
        elif not LLM.installed(models_dir()):
            self.show_settings()
            self.toast.show_text(tr("toast.need_llm"), 6000)
        else:
            self.chat_tab.ask(question)

    def generate_summary(self, level: str) -> None:
        if self.chat_tab.task:
            self.toast.show_text(tr("chat.busy"))
            return
        if not self.transcript or not self.recording:
            return
        if self.summary_task is not None:
            self.toast.show_text(tr("toast.summary_busy"))
            return
        if not LLM.installed(models_dir()):
            self.show_settings()
            self.toast.show_text(tr("toast.need_llm"), 6000)
            return
        self._autosave()
        source = self.transcript.summary_source()
        payload = {"transcript": self.transcript.to_dict(), "level": level}
        task = Task("voicenotes.llm:run_summary", payload, self)
        rec_id = self.recording.id
        self.inspector.set_rate("summary", 0)
        self.summary_task, self.summary_rec = task, rec_id
        self.summary_tab.start()

        def on_event(event: dict) -> None:
            if self.recording and self.recording.id == rec_id:
                if event["type"] == "speed":
                    self.inspector.set_rate("summary", event["rate"], event["average"])
                else:
                    self.summary_tab.on_event(event)

        def end(message: str = "", *, completed=False) -> None:
            task.deleteLater()
            self.summary_task = self.summary_rec = None
            if self.recording and self.recording.id == rec_id:
                if not completed:
                    self.inspector.set_rate("summary", 0)
                self.summary_tab.stop(message)

        def done(result: dict) -> None:
            summary = Summary(result["level"], result["text"], result.get("model", ""),
                              source=source)
            current = self.recording and self.recording.id == rec_id
            if current:
                self._autosave()
            stored = self.library.get(rec_id)
            if (not stored or not stored.transcript or self.queue.busy(rec_id)
                    or stored.transcript.summary_source() != source):
                end(tr("summary.stale"))
                return
            stored.transcript.summaries[summary.level] = summary
            self.library.save_transcript(rec_id, stored.transcript)
            if current and self.transcript:
                self.transcript.summaries[summary.level] = summary
            else:
                self.toast.show_text(tr("toast.summary_ready"))
            end(completed=True)

        task.event.connect(on_event)
        task.finished.connect(done)
        task.failed.connect(lambda message, _tb: end(tr("toast.summary_failed", error=message)))
        task.cancelled.connect(end)
        task.start()

    def _render_export(self, fmt: str) -> str:
        tr, rec = self.transcript, self.recording
        if fmt == "history":
            self._autosave()
            return self.library.history(rec.id)
        if fmt == "md":
            return document_markdown(rec.title, tr, rec.created_at, self.settings.summary_level)
        if fmt in ("srt", "vtt"):
            return render_subtitles(tr, fmt, self.settings.subtitle_line_chars,
                                    self.settings.subtitle_speakers)
        summary = summary_text(tr, self.settings.summary_level)
        body = transcript_text(tr)
        return f"{rec.title}\n\n{summary}\n\n{body}" if summary else f"{rec.title}\n\n{body}"

    def export(self, fmt: str) -> None:
        if not self.transcript or not self.recording:
            return
        try:
            if fmt == "project":
                self._export_project(self.recording, self.transcript)
            else:
                ext = "history.txt" if fmt == "history" else fmt
                self._save_text(self._render_export(fmt), ext)
        except (OSError, ProjectError) as e:
            self.show_error(tr("main.export_failed", error=e))

    def copy_export(self, fmt: str) -> None:
        if self.transcript and self.recording and fmt != "project":
            try:
                self._copy_text(self._render_export(fmt))
            except (OSError, ProjectError) as e:
                self.show_error(tr("main.export_failed", error=e))

    def export_project_for(self, rec_id: str) -> None:
        rec = self.library.get(rec_id)
        if rec and rec.transcript:
            transcript = self.transcript if self.recording and self.recording.id == rec_id else None
            self._export_project(rec, transcript or rec.transcript)

    def _target(self, name: str, ext: str) -> Path:
        folder = export_folder(self.settings)
        folder.mkdir(parents=True, exist_ok=True)
        base = safe_filename(name)
        path, n = folder / f"{base}{ext}", 2
        while path.exists():
            path, n = folder / f"{base} ({n}){ext}", n + 1
        return path

    def _saved(self, path: Path) -> None:
        self.toast.show_text(tr("toast.file_saved", name=path.name), 5000,
                             tr("toast.show_folder"), lambda: open_folder(path.parent))

    def _export_project(self, rec: Recording, transcript: Transcript) -> None:
        rec.transcript = transcript
        try:
            path = self._target(rec.title, EXTENSION)
            export_project(rec, path, include_embeddings=self.settings.export_embeddings)
        except (OSError, ProjectError) as e:
            self.show_error(tr("main.export_failed", error=e))
            return
        self._saved(path)

    def _save_text(self, text: str, ext: str) -> None:
        title = self.recording.title if self.recording else tr("common.untitled")
        try:
            path = self._target(title, f".{ext}")
            path.write_text(text, encoding="utf-8")
        except OSError as e:
            self.show_error(tr("main.save_failed", error=e))
            return
        self._saved(path)

    def _copy_text(self, text: str) -> None:
        if text:
            QApplication.clipboard().setText(text)
            self.toast.show_text(tr("toast.copied"))

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.open_paths([Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()])

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.toast.isVisible():
            self.toast.reposition()

    def closeEvent(self, event) -> None:
        busy = (self.queue.active or self.summary_task or self.profile_task or self.chat_tab.task
                or self.settings_page.models.busy)
        if busy and time.monotonic() - self._close_warned > CLOSE_AGAIN_S:
            self._close_warned = time.monotonic()
            self.toast.show_text(tr("toast.close_again"), int(CLOSE_AGAIN_S * 1000), error=True)
            event.ignore()
            return
        self._autosave()
        self._commit_pending()
        self.queue.shutdown()
        for task in (self.summary_task, self.profile_task, self.chat_tab.task):
            if task:
                task.kill()
        self.settings_page.models.shutdown()
        self.player.pause()
        qs = QSettings("VoiceNotes", "VoiceNotes")
        qs.setValue("geometry", self.saveGeometry())
        qs.setValue("splitter", self.splitter.saveState())
        self.settings.save()
        self.library.close()
        event.accept()
