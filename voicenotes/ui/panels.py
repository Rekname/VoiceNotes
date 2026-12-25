from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QModelIndex, QObject, QPointF, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from voicenotes.config import tr
from voicenotes.engines import language_name
from voicenotes.library import Recording
from voicenotes.models import SpeakerStats, Transcript, compute_stats, format_clock
from voicenotes.ui import theme

RATES = [1.0, 1.25, 1.5, 2.0, 0.75]


class Player(QObject):
    position_changed = Signal(float)
    playing_changed = Signal(bool)
    duration_changed = Signal(float)
    error = Signal(str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._audio = QAudioOutput(self)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio)
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self._player.playbackStateChanged.connect(self._on_state)
        self._player.durationChanged.connect(lambda ms: self.duration_changed.emit(ms / 1000))
        self._player.positionChanged.connect(lambda ms: self.position_changed.emit(ms / 1000))
        self._player.errorOccurred.connect(lambda _e, msg: self.error.emit(msg))
        self._fallback_duration = 0.0

    def load(self, path: Path | None, duration: float = 0.0) -> None:
        self._player.stop()
        self._fallback_duration = duration
        self._player.setSource(QUrl.fromLocalFile(str(path)) if path else QUrl())

    @property
    def duration(self) -> float:
        ms = self._player.duration()
        return ms / 1000 if ms > 0 else self._fallback_duration

    @property
    def position(self) -> float:
        return self._player.position() / 1000

    @property
    def playing(self) -> bool:
        return self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    @property
    def has_media(self) -> bool:
        return not self._player.source().isEmpty()

    def toggle(self) -> None:
        if not self.has_media:
            return
        if self.playing:
            self._player.pause()
        else:
            self._player.play()

    def pause(self) -> None:
        self._player.pause()

    def seek(self, seconds: float, play: bool = False) -> None:
        if not self.has_media:
            return
        self._player.setPosition(int(max(0.0, seconds) * 1000))
        self.position_changed.emit(max(0.0, seconds))
        if play and not self.playing:
            self._player.play()

    def skip(self, delta: float) -> None:
        self.seek(min(self.duration, max(0.0, self.position + delta)))

    def set_rate(self, rate: float) -> None:
        self._player.setPlaybackRate(rate)

    def _on_state(self, _state) -> None:
        if self.playing:
            self._timer.start()
        else:
            self._timer.stop()
        self.playing_changed.emit(self.playing)

    def _tick(self) -> None:
        self.position_changed.emit(self.position)


class PlayerBar(QWidget):
    def __init__(self, player: Player, parent: QWidget | None = None):
        super().__init__(parent)
        self.player = player
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.back = self._tool("back", tr("player.back"), lambda: player.skip(-5))
        self.play = QToolButton()
        self.play.setIconSize(QSize(20, 20))
        self.play.setToolTip(tr("player.play"))
        self.play.setFixedSize(38, 38)
        self.play.setStyleSheet(
            f"QToolButton {{ background: {theme.ACCENT}; border-radius: 19px; }}"
            f"QToolButton:hover {{ background: {theme.ACCENT_HOVER}; }}"
            f"QToolButton:disabled {{ background: {theme.SURFACE_ACTIVE}; }}"
        )
        self.play.clicked.connect(player.toggle)
        self.forward = self._tool("forward", tr("player.forward"), lambda: player.skip(5))

        self.time = theme.label("00:00 / 00:00", "secondary")
        self.time.setMinimumWidth(120)
        self.rate = theme.button("1×", kind="ghost")
        self.rate.setToolTip(tr("player.rate"))
        self.rate.setFixedWidth(52)
        self.rate.clicked.connect(self._next_rate)
        self._rate_index = 0

        layout.addWidget(self.back)
        layout.addWidget(self.play)
        layout.addWidget(self.forward)
        layout.addSpacing(8)
        layout.addWidget(self.time)
        layout.addStretch(1)
        layout.addWidget(self.rate)

        player.position_changed.connect(self._update_time)
        player.duration_changed.connect(lambda _d: self._update_time(player.position))
        player.playing_changed.connect(self._update_icon)
        self._update_icon(False)

    def _tool(self, name: str, tip: str, slot) -> QToolButton:
        button = QToolButton()
        button.setIcon(theme.icon(name, theme.TEXT_SECONDARY))
        button.setToolTip(tip)
        button.setFixedSize(32, 32)
        button.clicked.connect(slot)
        return button

    def set_enabled(self, enabled: bool) -> None:
        for w in (self.back, self.play, self.forward, self.rate):
            w.setEnabled(enabled)

    def _update_icon(self, playing: bool) -> None:
        self.play.setIcon(theme.icon("pause" if playing else "play", theme.ACCENT_TEXT, 20))

    def _update_time(self, position: float) -> None:
        self.time.setText(f"{format_clock(position)} / {format_clock(self.player.duration)}")

    def _next_rate(self) -> None:
        self._rate_index = (self._rate_index + 1) % len(RATES)
        rate = RATES[self._rate_index]
        self.player.set_rate(rate)
        self.rate.setText(f"{rate:g}×")


LABEL_WIDTH = 104
LANE = 16
GAP = 6
MAX_HEIGHT = 150


class SpeakerTimeline(QWidget):
    seek_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._lanes: list[tuple[str, int, list[tuple[float, float]]]] = []
        self._duration = 0.0
        self._position = 0.0
        self._cache: QPixmap | None = None
        self._lane_height = LANE
        self._dragging = False

    def set_transcript(self, transcript: Transcript | None, duration: float = 0.0) -> None:
        self._lanes = []
        self._duration = max(duration, transcript.duration if transcript else 0.0)
        if transcript:
            spans: dict[str, list[tuple[float, float]]] = {}
            for seg in transcript.segments:
                spans.setdefault(seg.speaker, []).append((seg.start, seg.end))
            for speaker in transcript.ordered_speakers():
                if speaker.key in spans:
                    self._lanes.append((speaker.name, speaker.color, spans[speaker.key]))
        count = max(1, len(self._lanes))
        self._lane_height = max(6, min(LANE, (MAX_HEIGHT - GAP * (count - 1)) // count))
        self.setFixedHeight(count * self._lane_height + (count - 1) * GAP + 4)
        self._cache = None
        self.update()

    def set_position(self, seconds: float) -> None:
        if abs(seconds - self._position) * self._px_per_sec() < 0.5:
            self._position = seconds
            return
        self._position = seconds
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(400, self.height())

    def _track(self) -> QRectF:
        return QRectF(LABEL_WIDTH, 0, max(1.0, self.width() - LABEL_WIDTH - 2), self.height())

    def _px_per_sec(self) -> float:
        return self._track().width() / self._duration if self._duration > 0 else 0.0

    def _time_at(self, x: float) -> float:
        track = self._track()
        ratio = (x - track.left()) / track.width()
        return max(0.0, min(1.0, ratio)) * self._duration

    def resizeEvent(self, event) -> None:
        self._cache = None
        super().resizeEvent(event)

    def _render_static(self) -> QPixmap:
        ratio = self.devicePixelRatioF()
        pm = QPixmap(int(self.width() * ratio), int(self.height() * ratio))
        pm.setDevicePixelRatio(ratio)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = self._track()
        metrics = QFontMetrics(self.font())
        scale = self._px_per_sec()

        lanes = self._lanes or [("", 0, [])]
        for i, (name, color, spans) in enumerate(lanes):
            y = 2 + i * (self._lane_height + GAP)
            if name:
                c = theme.speaker_color(color)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(c)
                p.drawEllipse(QPointF(5, y + self._lane_height / 2), 3.5, 3.5)
                p.setPen(QColor(theme.TEXT_SECONDARY))
                label = metrics.elidedText(name, Qt.TextElideMode.ElideRight, LABEL_WIDTH - 22)
                p.drawText(QRectF(14, y - 2, LABEL_WIDTH - 18, self._lane_height + 4),
                           Qt.AlignmentFlag.AlignVCenter, label)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SURFACE))
            p.drawRoundedRect(QRectF(track.left(), y, track.width(), self._lane_height), 4, 4)
            if not spans:
                continue
            c = theme.speaker_color(color)
            c.setAlphaF(0.9)
            p.setBrush(c)
            for start, end in spans:
                x = track.left() + start * scale
                w = max(1.5, (end - start) * scale)
                p.drawRoundedRect(QRectF(x, y + 2, w, self._lane_height - 4), 2, 2)
        p.end()
        return pm

    def paintEvent(self, _event) -> None:
        if self._cache is None or self._cache.size() != self.size() * self.devicePixelRatioF():
            self._cache = self._render_static()
        p = QPainter(self)
        p.drawPixmap(0, 0, self._cache)
        if self._duration > 0:
            x = self._track().left() + self._position * self._px_per_sec()
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.TEXT))
            p.drawRoundedRect(QRectF(x - 1, 0, 2, self.height()), 1, 1)
        p.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._duration > 0:
            if event.position().x() >= LABEL_WIDTH - 4:
                self._dragging = True
                self.seek_requested.emit(self._time_at(event.position().x()))

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        if self._duration > 0 and x >= LABEL_WIDTH:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            point = event.globalPosition().toPoint()
            QToolTip.showText(point, format_clock(self._time_at(x)), self)
        else:
            self.unsetCursor()
        if self._dragging:
            self.seek_requested.emit(self._time_at(x))

    def mouseReleaseEvent(self, _event) -> None:
        self._dragging = False


ID_ROLE = Qt.ItemDataRole.UserRole
TITLE_ROLE = Qt.ItemDataRole.UserRole + 1
META_ROLE = Qt.ItemDataRole.UserRole + 2
STATUS_ROLE = Qt.ItemDataRole.UserRole + 3
PROGRESS_ROLE = Qt.ItemDataRole.UserRole + 4


def short_date(iso: str) -> str:
    try:
        d = datetime.fromisoformat(iso)
    except ValueError:
        return ""
    now = datetime.now()
    text = f"{d.day} {tr('library.months').split()[d.month - 1]}"
    return text if d.year == now.year else f"{text} {d.year}"


class RecordingDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index) -> QSize:
        return QSize(100, 58)

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(option.rect).adjusted(8, 2, -8, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected or hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.SURFACE_ACTIVE if selected else theme.SURFACE_HOVER))
            painter.drawRoundedRect(rect, 8, 8)

        status = index.data(STATUS_ROLE)
        progress = index.data(PROGRESS_ROLE)
        title_font = QFont(option.font)
        title_font.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Medium)
        meta_font = QFont(option.font)
        meta_font.setPointSizeF(option.font.pointSizeF() - 0.5)

        inner = rect.adjusted(12, 8, -12, -8)
        painter.setFont(title_font)
        painter.setPen(QColor(theme.TEXT))
        title = QFontMetrics(title_font).elidedText(
            index.data(TITLE_ROLE), Qt.TextElideMode.ElideRight, int(inner.width())
        )
        painter.drawText(QRectF(inner.left(), inner.top(), inner.width(), 20),
                         Qt.AlignmentFlag.AlignVCenter, title)

        painter.setFont(meta_font)
        meta = index.data(META_ROLE)
        busy = status == "processing" and progress is not None and progress >= 0
        if busy:
            meta = f"{tr('status.processing')} · {int(progress * 100)}%"
        elif status != "done":
            meta = " · ".join(p for p in (meta, tr(f"status.{status}")) if p)
        color = theme.TEXT_MUTED
        if status == "error":
            color = theme.DANGER
        elif status in ("processing", "queued"):
            color = theme.ACCENT
        painter.setPen(QColor(color))
        meta_rect = QRectF(inner.left(), inner.top() + 22, inner.width(), 16)
        if busy:
            bar_w = min(90.0, inner.width() * 0.4)
            text_w = inner.width() - bar_w - 8
            painter.drawText(QRectF(meta_rect.left(), meta_rect.top(), text_w, 16),
                             Qt.AlignmentFlag.AlignVCenter, meta)
            bar = QRectF(inner.right() - bar_w, meta_rect.center().y() - 2, bar_w, 4)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.SURFACE_ACTIVE if not selected else theme.BORDER_STRONG))
            painter.drawRoundedRect(bar, 2, 2)
            painter.setBrush(QColor(theme.ACCENT))
            painter.drawRoundedRect(QRectF(bar.left(), bar.top(), bar_w * progress, 4), 2, 2)
        else:
            text = QFontMetrics(meta_font).elidedText(meta, Qt.TextElideMode.ElideRight,
                                                     int(inner.width()))
            painter.drawText(meta_rect, Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


class LibraryPanel(QWidget):
    selected = Signal(str)
    add_requested = Signal()
    rename_requested = Signal(str)
    delete_requested = Signal(str)
    reprocess_requested = Signal(str)
    export_requested = Signal(str)
    profiles_requested = Signal()
    settings_requested = Signal()
    search_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("LeftPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 14, 0, 10)
        layout.setSpacing(10)

        header = QHBoxLayout()
        header.setContentsMargins(18, 0, 10, 0)
        logo = QLabel()
        logo.setPixmap(theme.app_icon().pixmap(22, 22))
        brand = theme.label("VoiceNotes", "brand")
        add = QToolButton()
        add.setIcon(theme.icon("plus", theme.TEXT))
        add.setToolTip(tr("library.add"))
        add.clicked.connect(self.add_requested)
        header.addWidget(logo)
        header.addSpacing(6)
        header.addWidget(brand)
        header.addStretch(1)
        header.addWidget(add)
        layout.addLayout(header)

        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("library.search"))
        self.search.setClearButtonEnabled(True)
        self.search.addAction(theme.icon("search", theme.TEXT_MUTED, 16),
                              QLineEdit.ActionPosition.LeadingPosition)
        search_row = QHBoxLayout()
        search_row.setContentsMargins(14, 0, 14, 0)
        search_row.addWidget(self.search)
        layout.addLayout(search_row)
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(250)
        self._search_timer.timeout.connect(lambda: self.search_changed.emit(self.search.text()))
        self.search.textChanged.connect(lambda _t: self._search_timer.start())

        self.model = QStandardItemModel(self)
        self.view = QListView()
        self.view.setModel(self.model)
        self.view.setItemDelegate(RecordingDelegate(self.view))
        self.view.setMouseTracking(True)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._context_menu)
        self.view.selectionModel().currentChanged.connect(self._on_current)
        self.view.clicked.connect(lambda index: self.selected.emit(index.data(ID_ROLE)))
        self.delete_key = self._shortcut(QKeySequence.StandardKey.Delete, self.delete_requested)
        self.rename_key = self._shortcut(Qt.Key.Key_F2, self.rename_requested)
        layout.addWidget(self.view, 1)

        self.empty = theme.label(tr("library.empty"), "muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(10, 0, 10, 0)
        profiles = theme.button(tr("library.profiles"), theme.icon("users"), "ghost")
        profiles.setToolTip(tr("library.profiles_tip"))
        profiles.clicked.connect(self.profiles_requested)
        settings = QToolButton()
        settings.setIcon(theme.icon("settings"))
        settings.setToolTip(tr("library.settings"))
        settings.clicked.connect(self.settings_requested)
        footer.addWidget(profiles)
        footer.addStretch(1)
        footer.addWidget(settings)
        layout.addLayout(footer)
        self._update_empty()

    def _shortcut(self, key, signal) -> QShortcut:
        shortcut = QShortcut(QKeySequence(key), self.view)
        shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        shortcut.activated.connect(lambda: self._emit_current(signal))
        return shortcut

    def _emit_current(self, signal) -> None:
        if rec_id := self.current_id():
            signal.emit(rec_id)

    def _update_empty(self) -> None:
        has_items = self.model.rowCount() > 0
        searching = bool(self.search.text())
        self.view.setVisible(has_items or searching)
        self.empty.setVisible(not has_items)
        self.empty.setText(tr("library.not_found" if searching else "library.empty"))

    @staticmethod
    def _fill(item: QStandardItem, rec: Recording) -> None:
        duration = format_clock(rec.duration) if rec.duration else ""
        meta = " · ".join(p for p in (duration, short_date(rec.created_at)) if p)
        item.setData(rec.title, TITLE_ROLE)
        item.setData(meta, META_ROLE)
        item.setData(rec.status, STATUS_ROLE)
        item.setToolTip(rec.error if rec.status == "error" else rec.source_name)

    def set_recordings(self, recordings: list[Recording], keep: str | None = None) -> None:
        current = keep or self.current_id()
        self.view.selectionModel().blockSignals(True)
        self.model.clear()
        for rec in recordings:
            item = QStandardItem()
            item.setData(rec.id, ID_ROLE)
            item.setData(-1.0, PROGRESS_ROLE)
            self._fill(item, rec)
            self.model.appendRow(item)
        self.view.selectionModel().blockSignals(False)
        self._update_empty()
        if current:
            self.select(current, emit=False)

    def update_recording(self, rec: Recording) -> None:
        if item := self._item(rec.id):
            self._fill(item, rec)

    def set_progress(self, rec_id: str, value: float, status: str = "processing") -> None:
        if item := self._item(rec_id):
            item.setData(status, STATUS_ROLE)
            item.setData(value, PROGRESS_ROLE)

    def _item(self, rec_id: str) -> QStandardItem | None:
        for row in range(self.model.rowCount()):
            item = self.model.item(row)
            if item.data(ID_ROLE) == rec_id:
                return item
        return None

    def current_id(self) -> str | None:
        index = self.view.currentIndex()
        return index.data(ID_ROLE) if index.isValid() else None

    def select(self, rec_id: str, emit: bool = True) -> None:
        item = self._item(rec_id)
        if item is None:
            return
        self.view.selectionModel().blockSignals(not emit)
        self.view.setCurrentIndex(item.index())
        self.view.selectionModel().blockSignals(False)

    def _on_current(self, current: QModelIndex, _previous) -> None:
        if current.isValid():
            self.selected.emit(current.data(ID_ROLE))

    def _context_menu(self, pos) -> None:
        index = self.view.indexAt(pos)
        if not index.isValid():
            return
        rec_id = index.data(ID_ROLE)
        status = index.data(STATUS_ROLE)
        menu = QMenu(self)
        menu.addAction(theme.icon("pencil"), tr("common.rename"),
                       lambda: self.rename_requested.emit(rec_id))
        if status not in ("processing", "queued"):
            menu.addAction(theme.icon("refresh"), tr("common.reprocess"),
                           lambda: self.reprocess_requested.emit(rec_id))
        if status == "done":
            menu.addAction(theme.icon("download"), tr("library.export_project"),
                           lambda: self.export_requested.emit(rec_id))
        menu.addSeparator()
        menu.addAction(theme.icon("trash", theme.DANGER), tr("common.delete"),
                       lambda: self.delete_requested.emit(rec_id))
        menu.exec(self.view.viewport().mapToGlobal(pos))


EXPORT_FORMATS = ("md", "srt", "vtt", "txt", "project", "history")


def section(title: str) -> QLabel:
    return theme.label(title.upper(), "section")


class Dot(QWidget):
    def __init__(self, color: QColor, size: int = 10):
        super().__init__()
        self.color = color
        self.setFixedSize(size, size)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.color)
        p.drawEllipse(self.rect())


class ShareBar(QWidget):
    def __init__(self, share: float, color: QColor):
        super().__init__()
        self.share = share
        self.color = color
        self.setFixedHeight(6)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.SURFACE_ACTIVE))
        p.drawRoundedRect(QRectF(self.rect()), 3, 3)
        p.setBrush(self.color)
        p.drawRoundedRect(QRectF(0, 0, max(6.0, self.width() * self.share), self.height()), 3, 3)


class SpeakerRow(QWidget):
    renamed = Signal(str, str)
    save_profile = Signal(str)
    unlink_profile = Signal(str)

    def __init__(self, stats: SpeakerStats, profile: str | None, similarity: float | None):
        super().__init__()
        self.key = stats.key
        self._name = stats.name
        color = theme.speaker_color(stats.color)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.setHorizontalSpacing(6)
        layout.setVerticalSpacing(2)
        layout.setColumnStretch(1, 1)
        layout.addWidget(Dot(color), 0, 0)
        self.edit = QLineEdit(stats.name)
        self.edit.setProperty("flat", True)
        self.edit.setMinimumWidth(60)
        self.edit.setToolTip(tr("inspector.name_tip"))
        self.edit.editingFinished.connect(self._commit)
        layout.addWidget(self.edit, 0, 1)
        self.profile = QToolButton()
        if profile:
            self.profile.setIcon(theme.icon("user-check", theme.SUCCESS, 16))
            matched = (tr("inspector.matched", name=profile) if similarity is None else
                       tr("inspector.matched_score", name=profile, score=similarity))
            self.profile.setToolTip(f"{matched}. {tr('inspector.unlink')}")
            self.profile.clicked.connect(lambda: self.unlink_profile.emit(self.key))
        else:
            self.profile.setIcon(theme.icon("user-plus", theme.TEXT_MUTED, 16))
            self.profile.setToolTip(tr("inspector.save_profile"))
            self.profile.clicked.connect(lambda: self.save_profile.emit(self.key))
        layout.addWidget(self.profile, 0, 2)
        layout.addWidget(ShareBar(stats.share, color), 1, 1)
        info = tr("inspector.speaker_info", share=stats.share * 100,
                  time=format_clock(stats.seconds), turns=stats.turns)
        layout.addWidget(theme.label(info, "muted"), 2, 1, 1, 2)

    def _commit(self) -> None:
        name = self.edit.text().strip()
        if not name:
            self.edit.setText(self._name)
        elif name != self._name:
            self._name = name
            self.renamed.emit(self.key, name)


class Inspector(QWidget):
    speaker_renamed = Signal(str, str)
    save_profile = Signal(str)
    unlink_profile = Signal(str)
    identify_requested = Signal()
    export_requested = Signal(str)
    copy_requested = Signal(str)
    reprocess_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("RightPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        self.body = QVBoxLayout(content)
        self.body.setContentsMargins(18, 18, 14, 18)
        self.body.setSpacing(10)

        self.body.addWidget(section(tr("inspector.speakers")))
        self.rows: dict[str, SpeakerRow] = {}
        self.speakers_box = QVBoxLayout()
        self.speakers_box.setSpacing(2)
        self.body.addLayout(self.speakers_box)
        self.identify = theme.button(tr("inspector.identify"), theme.icon("user-check"), "ghost")
        self.identify.setToolTip(tr("inspector.identify_tip"))
        self.identify.clicked.connect(self.identify_requested)
        self.body.addWidget(self.identify, 0, Qt.AlignmentFlag.AlignLeft)

        self.body.addSpacing(10)
        self.body.addWidget(section(tr("speed.title")))
        self.speed_grid = QGridLayout()
        self.speed_grid.setColumnStretch(0, 1)
        self.speed_values = {}
        for i, key in enumerate(("diarize", "asr", "total", "summary", "chat")):
            label = theme.label(tr(f"speed.{key}"), "secondary", wrap=True)
            value = theme.label("—")
            self.speed_values[key] = value
            self.speed_grid.addWidget(label, i, 0)
            self.speed_grid.addWidget(value, i, 1, Qt.AlignmentFlag.AlignRight)
            tip = tr("speed.audio_tip" if i < 3 else "speed.text_tip")
            label.setToolTip(tip)
            value.setToolTip(tip)
        self.body.addLayout(self.speed_grid)
        self.body.addSpacing(10)
        self.body.addWidget(section(tr("inspector.export")))
        self.format = QComboBox()
        self.format.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.format.setMinimumContentsLength(12)
        for key in EXPORT_FORMATS:
            self.format.addItem(tr(f"export.{key}"), key)
        self.body.addWidget(self.format)
        row = QHBoxLayout()
        save = theme.button(tr("common.save"), theme.icon("download", theme.ACCENT_TEXT),
                            "primary")
        save.clicked.connect(lambda: self.export_requested.emit(self.format.currentData()))
        self.copy = theme.button(icon=theme.icon("copy"))
        self.copy.setToolTip(tr("inspector.copy_tip"))
        self.copy.setFixedWidth(42)
        self.copy.clicked.connect(lambda: self.copy_requested.emit(self.format.currentData()))
        self.format.currentIndexChanged.connect(
            lambda _i: self.copy.setEnabled(self.format.currentData() != "project")
        )
        row.addWidget(save, 1)
        row.addWidget(self.copy)
        self.body.addLayout(row)

        self.body.addSpacing(10)
        self.body.addWidget(section(tr("inspector.record")))
        self.totals = theme.label("", "secondary", wrap=True)
        self.processing = theme.label("", "muted", wrap=True)
        self.body.addWidget(self.totals)
        self.body.addWidget(self.processing)
        again = theme.button(tr("common.reprocess"), theme.icon("refresh"), "ghost")
        again.clicked.connect(self.reprocess_requested)
        self.body.addWidget(again, 0, Qt.AlignmentFlag.AlignLeft)
        self.body.addStretch(1)

    def set_transcript(self, transcript: Transcript | None, profiles: dict[int, str],
                       has_profiles: bool) -> None:
        while self.speakers_box.count():
            self.speakers_box.takeAt(0).widget().deleteLater()
        self.rows = {}
        times = transcript.timings if transcript else {}
        for key in ("diarize", "asr", "total"):
            seconds = sum(times.values()) if key == "total" else times.get(key)
            value = "—"
            if seconds and transcript and transcript.duration:
                value = tr("speed.audio", seconds=seconds, ratio=transcript.duration / seconds)
            self.speed_values[key].setText(value.replace(".", ","))
        if transcript is None:
            self.totals.setText("")
            self.processing.setText("")
            return

        stats = compute_stats(transcript)
        for s in stats.speakers:
            speaker = transcript.speakers[s.key]
            row = SpeakerRow(s, profiles.get(speaker.profile_id), speaker.similarity)
            row.renamed.connect(self.speaker_renamed)
            row.save_profile.connect(self.save_profile)
            row.unlink_profile.connect(self.unlink_profile)
            self.speakers_box.addWidget(row)
            self.rows[s.key] = row
        self.identify.setVisible(has_profiles)
        self.totals.setText(tr("inspector.totals", duration=format_clock(stats.duration),
                               speech=format_clock(stats.speech),
                               words=f"{stats.words:,}".replace(",", " "), turns=stats.turns))
        language = language_name(transcript.language)
        self.processing.setText(f"{language} · {transcript.asr} · {transcript.diarizer}")

    def set_rate(self, key: str, rate: float, average: bool = False):
        value = "—"
        if rate:
            if average:
                value = tr("speed.average", rate=f"{rate:.1f}".replace(".", ","))
            else:
                value = tr("speed.tokens", rate=rate)
        self.speed_values[key].setText(value)

    def focus_speaker(self, key: str) -> None:
        if row := self.rows.get(key):
            row.edit.setFocus()
            row.edit.selectAll()
