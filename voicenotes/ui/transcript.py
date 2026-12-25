import bisect
import re

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QPainter,
    QTextCharFormat,
    QTextLayout,
    QTextOption,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListView,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from voicenotes.audio import retime_words
from voicenotes.config import Settings, tr
from voicenotes.models import SUMMARY_LEVELS, Segment, Transcript, format_clock, render_subtitles
from voicenotes.ui import theme


class SubtitlesTab(QWidget):
    copy_requested = Signal(str)

    def __init__(self, settings: Settings, parent: QWidget | None = None):
        super().__init__(parent)
        self.settings = settings
        self.transcript: Transcript | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(10)

        bar = QHBoxLayout()
        seg, self.formats = theme.segmented([("srt", "SRT"), ("vtt", "WebVTT")],
                                            settings.subtitle_format)
        self.formats.buttonClicked.connect(self._format_changed)
        self.speakers = QCheckBox(tr("subtitles.speakers"))
        self.speakers.setChecked(settings.subtitle_speakers)
        self.speakers.toggled.connect(self._speakers_changed)
        copy = theme.button(tr("common.copy"), theme.icon("copy"))
        copy.clicked.connect(lambda: self.copy_requested.emit(self.editor.toPlainText()))
        bar.addWidget(seg)
        bar.addSpacing(12)
        bar.addWidget(self.speakers)
        bar.addStretch(1)
        bar.addWidget(copy)
        layout.addLayout(bar)

        self.editor = QPlainTextEdit()
        self.editor.setReadOnly(True)
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSizeF(QFont().pointSizeF())
        for feature in ("liga", "calt"):
            mono.setFeature(QFont.Tag(feature), 0)
        self.editor.setFont(mono)
        self.editor.setStyleSheet(
            f"QPlainTextEdit {{ background: {theme.PANEL}; border: 1px solid {theme.BORDER};"
            f" border-radius: 10px; padding: 10px; color: {theme.TEXT_SECONDARY}; }}"
        )
        layout.addWidget(self.editor, 1)
        self._dirty = True

    @property
    def fmt(self) -> str:
        button = self.formats.checkedButton()
        return button.property("key") if button else "srt"

    def _format_changed(self, _button) -> None:
        self.settings.subtitle_format = self.fmt
        self.settings.save()
        self.render()

    def _speakers_changed(self, checked: bool) -> None:
        self.settings.subtitle_speakers = checked
        self.settings.save()
        self.render()

    def set_transcript(self, transcript: Transcript | None) -> None:
        self.transcript = transcript
        self.invalidate()

    def invalidate(self) -> None:
        self._dirty = True
        if self.isVisible():
            self.render()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._dirty:
            self.render()

    def render(self) -> None:
        self._dirty = False
        if self.transcript is None:
            self.editor.setPlainText("")
            return
        self.editor.setPlainText(
            render_subtitles(self.transcript, self.fmt, self.settings.subtitle_line_chars,
                             self.speakers.isChecked())
        )


class SummaryTab(QWidget):
    generate_requested = Signal(str)
    seek_requested = Signal(float)
    cancel_requested = Signal()
    copy_requested = Signal(str)

    def __init__(self, settings: Settings, parent: QWidget | None = None):
        super().__init__(parent)
        self.settings = settings
        self.transcript: Transcript | None = None
        self.busy = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(10)

        bar = QHBoxLayout()
        levels = [(key, tr(f"summary.{key}")) for key in SUMMARY_LEVELS]
        seg, self.levels = theme.segmented(levels, settings.summary_level)
        self.levels.buttonClicked.connect(self._level_changed)
        self.generate = theme.button(tr("summary.generate"),
                                     theme.icon("sparkles", theme.ACCENT_TEXT), "primary")
        self.generate.clicked.connect(self._on_generate)
        self.copy = theme.button(tr("common.copy"), theme.icon("copy"))
        self.copy.clicked.connect(lambda: self.copy_requested.emit(self.level))
        bar.addWidget(seg)
        bar.addStretch(1)
        bar.addWidget(self.copy)
        bar.addWidget(self.generate)
        layout.addLayout(bar)

        self.status = QWidget()
        status = QHBoxLayout(self.status)
        status.setContentsMargins(0, 0, 0, 0)
        self.status_label = theme.label(role="secondary")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(160)
        status.addWidget(self.status_label, 1)
        status.addWidget(self.progress)
        self.status.hide()
        layout.addWidget(self.status)

        self.stack = QStackedWidget()
        self.placeholder = QLabel()
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.placeholder.setProperty("role", "muted")
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(False)
        self.view.setOpenLinks(False)
        self.view.anchorClicked.connect(self._seek)
        self.view.document().setDocumentMargin(4)
        self.view.document().setDefaultStyleSheet(
            f"h1, h2, h3 {{ color: {theme.TEXT}; }} li {{ margin-bottom: 4px; }}"
            f" p {{ line-height: 140%; }}"
        )
        font = self.view.font()
        font.setPointSizeF(font.pointSizeF() + 1)
        self.view.setFont(font)
        self.stack.addWidget(self.placeholder)
        self.stack.addWidget(self.view)
        layout.addWidget(self.stack, 1)

        self._stream = ""
        self._render_timer = QTimer(self)
        self._render_timer.setInterval(250)
        self._render_timer.timeout.connect(self._render_stream)
        self.refresh()

    @property
    def level(self) -> str:
        button = self.levels.checkedButton()
        return button.property("key") if button else "short"

    def _level_changed(self, _button) -> None:
        self.settings.summary_level = self.level
        self.settings.save()
        if not self.busy:
            self.refresh()

    def _on_generate(self) -> None:
        if self.busy:
            self.generate.setEnabled(False)
            self.status_label.setText(tr("common.stopping"))
            self.cancel_requested.emit()
        else:
            self.generate_requested.emit(self.level)

    def set_transcript(self, transcript: Transcript | None) -> None:
        self.transcript = transcript
        self.refresh()

    def refresh(self) -> None:
        summary = self.transcript.current_summaries().get(self.level) if self.transcript else None
        has_text = bool(self.transcript and self.transcript.segments)
        self.generate.setEnabled(has_text or self.busy)
        self.copy.setEnabled(summary is not None and not self.busy)
        if self.busy:
            return
        self.generate.setText("  " + tr("summary.regenerate" if summary else "summary.generate"))
        if summary:
            times = {}
            for index, segment in enumerate(self.transcript.segments):
                times.setdefault(format_clock(segment.start), index)

            def link(match):
                index = times.get(match[1])
                return match[0] if index is None else f"[{match[1]}](segment:{index})"

            self.view.setMarkdown(re.sub(r"\[((?:\d+:)?\d\d:\d\d)\]", link, summary.text))
            self.stack.setCurrentWidget(self.view)
        else:
            stale = self.transcript and self.level in self.transcript.summaries
            key = "summary.placeholder" if has_text else "summary.no_text"
            self.placeholder.setText(tr("summary.stale" if stale else key))
            self.stack.setCurrentWidget(self.placeholder)

    def _seek(self, url) -> None:
        if self.busy or not self.transcript or url.scheme() != "segment":
            return
        index = url.path()
        if index.isdecimal() and len(index) <= 8 and int(index) < len(self.transcript.segments):
            self.seek_requested.emit(self.transcript.segments[int(index)].start)

    def start(self) -> None:
        self.busy = True
        self._stream = ""
        self.status.show()
        self.status_label.setText(tr("summary.loading"))
        self.generate.setText("  " + tr("summary.stop"))
        self.generate.setIcon(theme.icon("x", theme.ACCENT_TEXT))
        self.copy.setEnabled(False)
        self.placeholder.setText(tr("summary.reading"))
        self.stack.setCurrentWidget(self.placeholder)

    def on_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "progress":
            self.status_label.setText(event.get("title", ""))
        elif kind == "token":
            if not self._stream:
                self.stack.setCurrentWidget(self.view)
                self.status_label.setText(tr("summary.writing"))
                self._render_timer.start()
            self._stream += event.get("text", "")

    def _render_stream(self) -> None:
        bar = self.view.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        text = self._stream
        if self.transcript:
            text = self.transcript.resolve_summary_refs(text, streaming=True)
        self.view.setMarkdown(text)
        if at_bottom:
            bar.setValue(bar.maximum())

    def stop(self, message: str = "") -> None:
        self.busy = False
        self._render_timer.stop()
        self.status.hide()
        self.generate.setIcon(theme.icon("sparkles", theme.ACCENT_TEXT))
        self.refresh()
        if message:
            self.placeholder.setText(message)
            self.stack.setCurrentWidget(self.placeholder)


PAD_X = 24
PAD_RIGHT = 20
HEADER = 26
GAP_SAME = 4
GAP_NEW = 14
PAD_Y = 6


class TranscriptModel(QAbstractListModel):
    edited = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.transcript: Transcript | None = None

    def set_transcript(self, transcript: Transcript | None) -> None:
        self.beginResetModel()
        self.transcript = transcript
        self.endResetModel()

    def segment(self, row: int) -> Segment | None:
        if self.transcript and 0 <= row < len(self.transcript.segments):
            return self.transcript.segments[row]
        return None

    def starts_new_turn(self, row: int) -> bool:
        if row == 0:
            return True
        return self.segment(row - 1).speaker != self.segment(row).speaker

    def rowCount(self, parent=None) -> int:
        if (parent is not None and parent.isValid()) or not self.transcript:
            return 0
        return len(self.transcript.segments)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        seg = self.segment(index.row())
        if seg and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return seg.text
        return None

    def flags(self, index):
        return (Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsEditable)

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole) -> bool:
        seg = self.segment(index.row())
        if seg is None or role != Qt.ItemDataRole.EditRole:
            return False
        text = " ".join(str(value).split())
        if not text or text == seg.text:
            return False
        seg.words = retime_words(seg.words, text, seg.start, seg.end)
        seg.text = text
        self.dataChanged.emit(index, index)
        self.edited.emit()
        return True

    def set_speaker(self, row: int, key: str) -> None:
        seg = self.segment(row)
        if seg is None or seg.speaker == key:
            return
        seg.speaker = key
        self.dataChanged.emit(self.index(row), self.index(min(row + 1, self.rowCount() - 1)))
        self.edited.emit()


class SegmentDelegate(QStyledItemDelegate):
    def __init__(self, view: "TranscriptView"):
        super().__init__(view)
        self.view = view
        self.current_row = -1
        self.query = ""
        self.editing: dict[int, str] = {}
        self._heights: dict[tuple, int] = {}
        base = view.font()
        self.text_font = QFont(base)
        self.text_font.setPointSizeF(base.pointSizeF() + 1.0)
        self.name_font = QFont(base)
        self.name_font.setWeight(QFont.Weight.DemiBold)
        self.time_font = QFont(base)
        self.time_font.setPointSizeF(base.pointSizeF() - 0.5)

    def _text_width(self, width: int) -> int:
        return max(80, width - PAD_X - PAD_RIGHT)

    def _layout(self, text: str, width: int, highlight: bool = True) -> tuple[QTextLayout, float]:
        layout = QTextLayout(text, self.text_font)
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapMode.WordWrap)
        layout.setTextOption(option)
        if highlight and self.query:
            fmt = QTextCharFormat()
            fmt.setBackground(QColor(theme.HIGHLIGHT))
            fmt.setForeground(QColor(theme.TEXT))
            ranges = []
            for m in re.finditer(re.escape(self.query), text, re.IGNORECASE):
                r = QTextLayout.FormatRange()
                r.start, r.length, r.format = m.start(), m.end() - m.start(), fmt
                ranges.append(r)
            layout.setFormats(ranges)
        layout.beginLayout()
        height = 0.0
        leading = QFontMetrics(self.text_font).leading() + 3
        while True:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(width)
            line.setPosition(QPointF(0, height))
            height += line.height() + leading
        layout.endLayout()
        return layout, max(height - leading, QFontMetrics(self.text_font).height())

    def _top(self, row: int) -> int:
        return (GAP_NEW + HEADER) if self.view.model().starts_new_turn(row) else GAP_SAME

    def _text_height(self, row: int, width: int) -> int:
        text = self.editing.get(row, self.view.model().segment(row).text)
        _, h = self._layout(text, self._text_width(width), highlight=False)
        return int(h) + (14 if row in self.editing else 0)

    def text_rect(self, option_rect: QRect, row: int) -> QRect:
        top = option_rect.top() + self._top(row) + PAD_Y
        return QRect(option_rect.left() + PAD_X, top, self._text_width(option_rect.width()),
                     self._text_height(row, option_rect.width()))

    def sizeHint(self, option, index) -> QSize:
        row = index.row()
        width = self.view.viewport().width()
        text = self.editing.get(row, self.view.model().segment(row).text)
        key = (row, width, text, self.view.model().starts_new_turn(row))
        if key not in self._heights:
            if len(self._heights) > 5000:
                self._heights.clear()
            self._heights[key] = self._top(row) + PAD_Y * 2 + self._text_height(row, width)
        return QSize(width, self._heights[key])

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        row = index.row()
        model = self.view.model()
        seg = model.segment(row)
        transcript = model.transcript
        speaker = transcript.speakers.get(seg.speaker)
        color = theme.speaker_color(speaker.color if speaker else 0)
        rect = option.rect
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        body = QRectF(rect.left() + 8, rect.top() + self._top(row), rect.width() - 14,
                      rect.height() - self._top(row))
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if row == self.current_row:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.SURFACE))
            painter.drawRoundedRect(body, 8, 8)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(body.left() + 4, body.top() + 8, 3,
                                           body.height() - 16), 1.5, 1.5)
        elif hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            hover = QColor(theme.SURFACE)
            hover.setAlphaF(0.55)
            painter.setBrush(hover)
            painter.drawRoundedRect(body, 8, 8)

        if model.starts_new_turn(row):
            y = rect.top() + GAP_NEW
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QPointF(rect.left() + PAD_X + 4, y + HEADER / 2), 4, 4)
            painter.setFont(self.name_font)
            painter.setPen(color)
            name = transcript.speaker_name(seg.speaker)
            name_rect = QRectF(rect.left() + PAD_X + 14, y, rect.width() / 2, HEADER)
            painter.drawText(name_rect, Qt.AlignmentFlag.AlignVCenter, name)
            name_width = painter.fontMetrics().horizontalAdvance(name)
            painter.setFont(self.time_font)
            painter.setPen(QColor(theme.TEXT_MUTED))
            painter.drawText(QRectF(name_rect.left() + name_width + 10, y, 120, HEADER),
                             Qt.AlignmentFlag.AlignVCenter, format_clock(seg.start))
            if speaker and speaker.profile_id is not None:
                pm = theme.pixmap("user-check", theme.TEXT_MUTED, 14)
                time_width = painter.fontMetrics().horizontalAdvance(format_clock(seg.start))
                tx = name_rect.left() + name_width + 10 + time_width + 8
                painter.drawPixmap(QPointF(tx, y + (HEADER - 14) / 2), pm)

        if row not in self.editing:
            width = self._text_width(rect.width())
            layout, _ = self._layout(seg.text, width)
            painter.setPen(QColor(theme.TEXT))
            top = rect.top() + self._top(row) + PAD_Y
            layout.draw(painter, QPointF(rect.left() + PAD_X, top))
        painter.restore()

    def createEditor(self, parent: QWidget, option, index) -> QWidget:
        editor = QPlainTextEdit(parent)
        editor.setFont(self.text_font)
        editor.setFrameShape(QPlainTextEdit.Shape.NoFrame)
        editor.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        editor.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        editor.setStyleSheet(
            f"QPlainTextEdit {{ background: {theme.SURFACE_HOVER}; border: 1px solid "
            f"{theme.ACCENT}; border-radius: 6px; padding: 2px; }}"
        )
        editor.document().setDocumentMargin(4)
        row = index.row()
        self.editing[row] = index.data()

        def grow() -> None:
            self.editing[row] = editor.toPlainText()
            self.sizeHintChanged.emit(index)

        editor.textChanged.connect(grow)
        editor.installEventFilter(self)
        return editor

    def setEditorData(self, editor: QPlainTextEdit, index) -> None:
        editor.setPlainText(index.data())
        cursor = editor.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        editor.setTextCursor(cursor)

    def setModelData(self, editor: QPlainTextEdit, model, index) -> None:
        model.setData(index, editor.toPlainText())

    def updateEditorGeometry(self, editor: QWidget, option, index) -> None:
        r = self.text_rect(option.rect, index.row())
        editor.setGeometry(r.adjusted(-6, -5, 6, 5))

    def destroyEditor(self, editor: QWidget, index) -> None:
        self.editing.pop(index.row(), None)
        super().destroyEditor(editor, index)
        self.sizeHintChanged.emit(index)

    def eventFilter(self, editor, event) -> bool:
        if event.type() == QEvent.Type.KeyPress and isinstance(editor, QPlainTextEdit):
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            ):
                self.commitData.emit(editor)
                self.closeEditor.emit(editor, QStyledItemDelegate.EndEditHint.NoHint)
                return True
            if key == Qt.Key.Key_Escape:
                self.closeEditor.emit(editor, QStyledItemDelegate.EndEditHint.RevertModelCache)
                return True
        return super().eventFilter(editor, event)

    def time_at(self, option_rect: QRect, row: int, pos: QPointF) -> float | None:
        seg = self.view.model().segment(row)
        top = option_rect.top() + self._top(row) + PAD_Y
        if pos.y() < option_rect.top() + self._top(row):
            return seg.start if pos.y() >= option_rect.top() + GAP_NEW else None
        layout, height = self._layout(seg.text, self._text_width(option_rect.width()), False)
        local = QPointF(pos.x() - option_rect.left() - PAD_X, pos.y() - top)
        if local.y() < 0 or local.y() > height:
            return seg.start
        char = -1
        for i in range(layout.lineCount()):
            line = layout.lineAt(i)
            if line.y() <= local.y() <= line.y() + line.height() + 4:
                char = line.xToCursor(local.x())
                break
        if char < 0:
            return seg.start
        word_index = len(seg.text[:char].split()) - (0 if seg.text[:char].endswith(" ") else 1)
        word_index = max(0, word_index)
        if seg.words and len(seg.words) == len(seg.text.split()):
            return seg.words[min(word_index, len(seg.words) - 1)].start
        ratio = char / max(1, len(seg.text))
        return seg.start + ratio * seg.duration


class TranscriptView(QListView):
    seek_requested = Signal(float)
    edited = Signal()
    speaker_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._model = TranscriptModel(self)
        self.setModel(self._model)
        self.delegate = SegmentDelegate(self)
        self.setItemDelegate(self.delegate)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(24)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setUniformItemSizes(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                             | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.setMouseTracking(True)
        self.setSpacing(0)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)
        self.setStyleSheet("QListView::item:selected { background: transparent; }")
        self._model.edited.connect(self.edited)
        self._starts: list[float] = []
        self._user_scrolled = QTimer(self)
        self._user_scrolled.setSingleShot(True)
        self._user_scrolled.setInterval(4000)
        self._press_pos: QPointF | None = None

    @property
    def transcript(self) -> Transcript | None:
        return self._model.transcript

    def set_transcript(self, transcript: Transcript | None) -> None:
        self.delegate.current_row = -1
        self.delegate.editing.clear()
        self.delegate._heights.clear()
        self._model.set_transcript(transcript)
        self._starts = [s.start for s in transcript.segments] if transcript else []

    def refresh(self) -> None:
        self.delegate._heights.clear()
        self._starts = [s.start for s in self.transcript.segments] if self.transcript else []
        self._model.layoutAboutToBeChanged.emit()
        self._model.layoutChanged.emit()
        self.viewport().update()

    def set_position(self, seconds: float, playing: bool) -> None:
        if not self._starts:
            return
        row = bisect.bisect_right(self._starts, seconds) - 1
        seg = self._model.segment(row)
        if seg is not None and seconds > seg.end + 1.0:
            row = -1
        if row == self.delegate.current_row:
            return
        old = self.delegate.current_row
        self.delegate.current_row = row
        for r in (old, row):
            if r >= 0:
                self.update(self._model.index(r))
        if row >= 0 and playing and not self._user_scrolled.isActive():
            if self.state() != QAbstractItemView.State.EditingState:
                self.scrollTo(self._model.index(row), QAbstractItemView.ScrollHint.EnsureVisible)

    def set_query(self, query: str) -> list[int]:
        self.delegate.query = query.strip()
        self.viewport().update()
        if not self.delegate.query or not self.transcript:
            return []
        q = self.delegate.query.lower()
        return [i for i, s in enumerate(self.transcript.segments) if q in s.text.lower()]

    def reveal(self, row: int) -> None:
        index = self._model.index(row)
        self.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)
        self.setCurrentIndex(index)

    def wheelEvent(self, event) -> None:
        self._user_scrolled.start()
        super().wheelEvent(event)

    def resizeEvent(self, event) -> None:
        self.delegate._heights.clear()
        super().resizeEvent(event)

    def mousePressEvent(self, event) -> None:
        self._press_pos = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if event.button() != Qt.MouseButton.LeftButton or self._press_pos is None:
            return
        if (event.position() - self._press_pos).manhattanLength() > 6:
            return
        index = self.indexAt(event.position().toPoint())
        if not index.isValid() or self.state() == QAbstractItemView.State.EditingState:
            return
        t = self.delegate.time_at(self.visualRect(index), index.row(), event.position())
        if t is not None:
            self.seek_requested.emit(t)

    def edit_row(self, row: int) -> None:
        index = self._model.index(row)
        self.setCurrentIndex(index)
        self.edit(index)

    def set_speaker(self, row: int, key: str) -> None:
        self._model.set_speaker(row, key)
        self.refresh()

    def _context_menu(self, pos) -> None:
        index = self.indexAt(pos)
        if not index.isValid() or not self.transcript:
            return
        row = index.row()
        seg = self._model.segment(row)
        menu = QMenu(self)
        menu.addAction(theme.icon("play"), tr("transcript.play_from"),
                       lambda: self.seek_requested.emit(seg.start))
        menu.addAction(theme.icon("pencil"), tr("transcript.edit"), lambda: self.edit_row(row))
        speakers = menu.addMenu(theme.icon("users"), tr("transcript.change_speaker"))
        for speaker in self.transcript.ordered_speakers():
            action = QAction(speaker.name, speakers)
            action.setCheckable(True)
            action.setChecked(speaker.key == seg.speaker)
            action.triggered.connect(lambda _c=False, k=speaker.key: self.set_speaker(row, k))
            speakers.addAction(action)
        speakers.addSeparator()
        speakers.addAction(theme.icon("user-plus"), tr("transcript.new_speaker"),
                           lambda: self.speaker_requested.emit(row))
        menu.addSeparator()
        menu.addAction(theme.icon("copy"), tr("transcript.copy"),
                       lambda: QApplication.clipboard().setText(seg.text))
        menu.exec(self.viewport().mapToGlobal(pos))
