from functools import cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QButtonGroup, QHBoxLayout, QLabel, QPushButton, QWidget

BG = "#111214"
PANEL = "#16171a"
SURFACE = "#1d1e22"
SURFACE_HOVER = "#25272c"
SURFACE_ACTIVE = "#2c2f35"
BORDER = "#26282d"
BORDER_STRONG = "#34373e"
TEXT = "#e7e8eb"
TEXT_SECONDARY = "#a0a3ab"
TEXT_MUTED = "#6c6f78"
ACCENT = "#8b9cff"
ACCENT_HOVER = "#a2b0ff"
ACCENT_TEXT = "#0f1020"
DANGER = "#f2787a"
SUCCESS = "#5ccb8a"
HIGHLIGHT = "#5a4a1c"

SPEAKER_COLORS = [
    "#6ea8fe", "#f6ad55", "#68d391", "#f687b3",
    "#b794f4", "#f6e05e", "#4fd1c5", "#fc8181",
]

RADIUS = 8


def speaker_color(index: int) -> QColor:
    return QColor(SPEAKER_COLORS[index % len(SPEAKER_COLORS)])


def label(text: str = "", role: str = "", wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setProperty("role", role)
    widget.setWordWrap(wrap)
    return widget


def button(text: str = "", icon: QIcon | None = None, kind: str = "") -> QPushButton:
    widget = QPushButton(icon or QIcon(), f"  {text}" if icon and text else text)
    widget.setProperty("kind", kind)
    return widget


def segmented(options: list[tuple[str, str]], current: str) -> tuple[QWidget, QButtonGroup]:
    box = QWidget()
    box.setStyleSheet(f"QWidget#seg {{ background: {SURFACE}; border-radius: 8px; }}")
    box.setObjectName("seg")
    box.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    layout = QHBoxLayout(box)
    layout.setContentsMargins(3, 3, 3, 3)
    layout.setSpacing(2)
    group = QButtonGroup(box)
    group.setExclusive(True)
    for key, title in options:
        item = button(title, kind="segment")
        item.setCheckable(True)
        item.setChecked(key == current)
        item.setProperty("key", key)
        group.addButton(item)
        layout.addWidget(item)
    if group.checkedButton() is None:
        group.buttons()[0].setChecked(True)
    return box, group


def _font() -> QFont:
    families = set(QFontDatabase.families())
    for name in ("Inter", "Segoe UI Variable Text", "Segoe UI", "Noto Sans", "Cantarell"):
        if name in families:
            font = QFont(name)
            break
    else:
        font = QApplication.font()
    font.setPointSizeF(10.0)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


STYLESHEET = f"""
* {{ outline: none; }}
QWidget {{ color: {TEXT}; background: transparent; }}
QMainWindow, QDialog {{ background: {BG}; }}
QToolTip {{
    background: {SURFACE_ACTIVE}; color: {TEXT}; border: 1px solid {BORDER_STRONG};
    border-radius: 6px; padding: 4px 8px;
}}

#LeftPanel, #RightPanel {{ background: {PANEL}; }}
#CenterPanel {{ background: {BG}; }}
QSplitter::handle {{ background: {BORDER}; }}
QSplitter::handle:horizontal {{ width: 1px; }}

QLabel[role="title"] {{ font-size: 15pt; font-weight: 600; }}
QLabel[role="brand"] {{ font-size: 12pt; font-weight: 600; }}
QLabel[role="section"] {{
    color: {TEXT_MUTED}; font-size: 8.5pt; font-weight: 600; letter-spacing: 0.6px;
}}
QLabel[role="muted"] {{ color: {TEXT_MUTED}; }}
QLabel[role="secondary"] {{ color: {TEXT_SECONDARY}; }}
QLabel[role="error"] {{ color: {DANGER}; }}

QPushButton {{
    background: {SURFACE}; border: 1px solid {BORDER_STRONG}; border-radius: {RADIUS}px;
    padding: 6px 14px; color: {TEXT};
}}
QPushButton:hover {{ background: {SURFACE_HOVER}; }}
QPushButton:pressed {{ background: {SURFACE_ACTIVE}; }}
QPushButton:disabled {{ color: {TEXT_MUTED}; border-color: {BORDER}; }}
QPushButton[kind="primary"] {{
    background: {ACCENT}; color: {ACCENT_TEXT}; border: none; font-weight: 600;
}}
QPushButton[kind="primary"]:hover {{ background: {ACCENT_HOVER}; }}
QPushButton[kind="primary"]:disabled {{ background: {SURFACE_ACTIVE}; color: {TEXT_MUTED}; }}
QPushButton[kind="danger"] {{ color: {DANGER}; }}
QPushButton[kind="ghost"], QToolButton {{
    background: transparent; border: none; border-radius: 6px; padding: 5px;
}}
QPushButton[kind="ghost"]:hover, QToolButton:hover {{ background: {SURFACE_HOVER}; }}
QPushButton[kind="ghost"]:pressed, QToolButton:pressed {{ background: {SURFACE_ACTIVE}; }}
QPushButton[kind="ghost"] {{ padding: 5px 10px; color: {TEXT_SECONDARY}; }}
QPushButton[kind="segment"] {{
    background: transparent; border: none; border-radius: 6px; padding: 5px 12px;
    color: {TEXT_SECONDARY};
}}
QPushButton[kind="segment"]:checked {{ background: {SURFACE_ACTIVE}; color: {TEXT}; }}
QPushButton[kind="segment"]:hover:!checked {{ color: {TEXT}; }}
QPushButton[kind="link"] {{
    background: transparent; border: none; padding: 4px 8px; color: {ACCENT}; font-weight: 600;
}}
QPushButton[kind="link"]:hover {{ color: {ACCENT_HOVER}; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QComboBox {{
    background: {SURFACE}; border: 1px solid {BORDER_STRONG}; border-radius: {RADIUS}px;
    padding: 6px 8px; selection-background-color: {ACCENT}; selection-color: {ACCENT_TEXT};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT};
}}
QLineEdit[flat="true"] {{ background: transparent; border-color: transparent; padding: 3px 4px; }}
QLineEdit[flat="true"]:hover {{ border-color: {BORDER_STRONG}; }}
QLineEdit[flat="true"]:focus {{ background: {SURFACE}; border-color: {ACCENT}; }}
QLineEdit[flat="true"]:read-only {{ background: transparent; border-color: transparent; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {SURFACE}; border: 1px solid {BORDER_STRONG}; border-radius: 6px; padding: 4px;
    selection-background-color: {SURFACE_ACTIVE}; selection-color: {TEXT};
}}
QSpinBox::up-button, QSpinBox::down-button {{ width: 16px; border: none; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {{ color: {TEXT_MUTED}; }}
QCheckBox, QRadioButton {{ spacing: 8px; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 16px; height: 16px; border-radius: 4px; border: 1px solid {BORDER_STRONG};
    background: {SURFACE};
}}
QRadioButton::indicator {{ border-radius: 9px; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{
    background: {ACCENT}; border-color: {ACCENT};
}}

QTextBrowser {{ background: transparent; border: none; }}
QListView, QListWidget, QTreeView, QTableView {{ background: transparent; border: none; }}
QListWidget::item {{ border-radius: 6px; padding: 6px 8px; }}
QListWidget::item:hover {{ background: {SURFACE_HOVER}; }}
QListWidget::item:selected {{ background: {SURFACE_ACTIVE}; color: {TEXT}; }}

QTabBar {{ qproperty-drawBase: 0; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{
    background: transparent; color: {TEXT_SECONDARY}; padding: 8px 2px; margin-right: 18px;
    border: none; border-bottom: 2px solid transparent;
}}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; }}

QProgressBar {{
    background: {SURFACE_ACTIVE}; border: none; border-radius: 3px; max-height: 6px;
    min-height: 6px; text-align: center; color: transparent;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER_STRONG}; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {TEXT_MUTED}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{
    background: {BORDER_STRONG}; border-radius: 3px; min-width: 30px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QMenu {{
    background: {SURFACE}; border: 1px solid {BORDER_STRONG}; border-radius: 8px; padding: 4px;
}}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background: {SURFACE_ACTIVE}; }}
QMenu::item:disabled {{ color: {TEXT_MUTED}; }}
QMenu::separator {{ height: 1px; background: {BORDER_STRONG}; margin: 4px 6px; }}

QFrame[role="card"] {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px;
}}
QFrame#Toast {{
    background: {SURFACE_ACTIVE}; border: 1px solid {BORDER_STRONG}; border-radius: 8px;
}}
"""


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: BG,
        QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: SURFACE,
        QPalette.ColorRole.AlternateBase: PANEL,
        QPalette.ColorRole.Text: TEXT,
        QPalette.ColorRole.Button: SURFACE,
        QPalette.ColorRole.ButtonText: TEXT,
        QPalette.ColorRole.Highlight: ACCENT,
        QPalette.ColorRole.HighlightedText: ACCENT_TEXT,
        QPalette.ColorRole.ToolTipBase: SURFACE_ACTIVE,
        QPalette.ColorRole.ToolTipText: TEXT,
        QPalette.ColorRole.PlaceholderText: TEXT_MUTED,
        QPalette.ColorRole.Link: ACCENT,
        QPalette.ColorRole.Mid: BORDER_STRONG,
    }
    for role, color in roles.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText,
                 QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(TEXT_MUTED))
    app.setPalette(palette)
    app.setFont(_font())
    app.setStyleSheet(STYLESHEET)


_PATHS = {
    "plus": '<path d="M5 12h14"/><path d="M12 5v14"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    "play": '<path d="M7 4.5v15a1 1 0 0 0 1.5.86l12-7.5a1 1 0 0 0 0-1.72l-12-7.5A1 1 0 0 0 7 4.5z" '
            'fill="currentColor"/>',
    "pause": '<rect x="6" y="4" width="4" height="16" rx="1" fill="currentColor"/>'
             '<rect x="14" y="4" width="4" height="16" rx="1" fill="currentColor"/>',
    "back": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    "forward": '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    "settings": '<path d="M20 7h-9"/><path d="M14 17H5"/><circle cx="17" cy="17" r="3"/>'
                '<circle cx="7" cy="7" r="3"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
             '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "user-check": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
                  '<path d="m16 11 2 2 4-4"/>',
    "user-plus": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
                 '<path d="M19 8v6"/><path d="M22 11h-6"/>',
    "trash": '<path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/>'
             '<path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
    "copy": '<rect width="13" height="13" x="9" y="9" rx="2"/>'
            '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/>'
                '<path d="M12 15V3"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5"/>'
              '<path d="M12 3v12"/>',
    "sparkles": '<path d="M12 3 13.9 8.1 19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/>'
                '<path d="M19 3v4"/><path d="M21 5h-4"/><path d="M5 17v3"/><path d="M6.5 18.5h-3"/>',
    "more": '<circle cx="5" cy="12" r="1.2" fill="currentColor"/>'
            '<circle cx="12" cy="12" r="1.2" fill="currentColor"/>'
            '<circle cx="19" cy="12" r="1.2" fill="currentColor"/>',
    "x": '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "refresh": '<path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/>',
    "file": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/>'
            '<path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M16 13H8"/><path d="M16 17H8"/>'
            '<path d="M10 9H8"/>',
    "folder": '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 '
              '7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>',
    "pencil": '<path d="M21.17 6.81a1 1 0 0 0-3.99-3.99L3.84 16.17a2 2 0 0 0-.5.83l-1.32 4.35a.5.5 '
              '0 0 0 .62.62l4.35-1.32a2 2 0 0 0 .83-.5z"/>',
    "alert": '<circle cx="12" cy="12" r="10"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "wave": '<path d="M2 10v3"/><path d="M6 6v11"/><path d="M10 3v18"/><path d="M14 8v7"/>'
            '<path d="M18 5v13"/><path d="M22 10v3"/>',
    "save": '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 '
            '1-2-2V5a2 2 0 0 1 2-2z"/><path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/>'
            '<path d="M7 3v4a1 1 0 0 0 1 1h7"/>',
}


def svg(name: str, color: str) -> bytes:
    body = _PATHS[name].replace("currentColor", color)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round">{body}</svg>'
    ).encode()


def pixmap(name: str, color: str = TEXT_SECONDARY, size: int = 18, ratio: float = 2.0):
    renderer = QSvgRenderer(QByteArray(svg(name, color)))
    pm = QPixmap(int(size * ratio), int(size * ratio))
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter, QRectF(0, 0, pm.width(), pm.height()))
    painter.end()
    pm.setDevicePixelRatio(ratio)
    return pm


@cache
def icon(name: str, color: str = TEXT_SECONDARY, size: int = 18) -> QIcon:
    result = QIcon()
    result.addPixmap(pixmap(name, color, size), QIcon.Mode.Normal)
    result.addPixmap(pixmap(name, TEXT_MUTED, size), QIcon.Mode.Disabled)
    return result


def app_icon() -> QIcon:
    result = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(ACCENT))
        painter.drawRoundedRect(QRectF(0, 0, size, size), size * 0.22, size * 0.22)
        inner = QSvgRenderer(QByteArray(svg("wave", ACCENT_TEXT)))
        margin = size * 0.2
        inner.render(painter, QRectF(margin, margin, size - 2 * margin, size - 2 * margin))
        painter.end()
        result.addPixmap(pm)
    return result
