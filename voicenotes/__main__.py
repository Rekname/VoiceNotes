import hashlib
import logging
import multiprocessing
import os
import sqlite3
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from voicenotes import __version__
from voicenotes.config import Settings, data_dir, library_dir, models_dir, setup_logging, tr

log = logging.getLogger(__name__)
WAKE_ATTEMPTS = 10


def _excepthook(exc_type, exc, tb) -> None:
    log.error("Необработанная ошибка:\n%s", "".join(traceback.format_exception(exc_type, exc, tb)))
    from PySide6.QtWidgets import QApplication, QMessageBox

    from voicenotes.ui.window import MainWindow

    if QApplication.instance() is None:
        return
    window = next((w for w in QApplication.topLevelWidgets()
                   if isinstance(w, MainWindow) and w.isVisible()), None)
    if window:
        window.show_error(tr("app.crash", error=exc))
    else:
        QMessageBox.critical(None, "VoiceNotes", tr("app.crash", error=exc))


def _open_library(root: Path):
    from voicenotes.library import Library

    try:
        return Library(root), ""
    except sqlite3.DatabaseError as exc:
        code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        if code not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            raise
        log.exception("Библиотека повреждена")
        backup = root.with_name(f"{root.name}-broken-{datetime.now():%Y%m%d-%H%M%S}")
        root.rename(backup)
        return Library(root), tr("app.library_broken", path=backup)


def _server_name() -> str:
    return "voicenotes-" + hashlib.sha1(str(data_dir()).encode()).hexdigest()[:12]


def _wake_running() -> bool:
    from PySide6.QtNetwork import QLocalSocket

    for _ in range(WAKE_ATTEMPTS):
        socket = QLocalSocket()
        socket.connectToServer(_server_name())
        if socket.waitForConnected(500):
            return True
        time.sleep(0.5)
    return False


def run() -> int:
    os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.ffmpeg=false")
    setup_logging("app")
    log.info("VoiceNotes %s запущен", __version__)

    from PySide6.QtCore import QLockFile, Qt, QTimer
    from PySide6.QtNetwork import QLocalServer
    from PySide6.QtWidgets import QApplication, QMessageBox

    from voicenotes.hub import missing_models
    from voicenotes.ui import theme
    from voicenotes.ui.window import MainWindow

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("VoiceNotes")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName("voicenotes")
    app.setWindowIcon(theme.app_icon())
    theme.apply(app)
    sys.excepthook = _excepthook

    lock = QLockFile(str(data_dir() / "voicenotes.lock"))
    if not lock.tryLock(200):
        if not _wake_running():
            log.warning("Запущенный экземпляр не отвечает")
        return 0
    try:
        settings = Settings.load()
        library, notice = _open_library(library_dir())
    except (OSError, sqlite3.DatabaseError) as e:
        log.exception("Не удалось запустить приложение")
        QMessageBox.critical(None, "VoiceNotes", tr("app.start_failed", error=e))
        return 1

    window = MainWindow(settings, library)
    server = QLocalServer(window)
    QLocalServer.removeServer(_server_name())
    server.listen(_server_name())
    server.newConnection.connect(lambda: (server.nextPendingConnection().deleteLater(),
                                          window.bring_to_front()))
    window.show()
    if missing_models(models_dir()):
        window.show_settings()
        notice = notice or tr("app.first_run")
    if notice:
        QTimer.singleShot(300, lambda: window.toast.show_text(notice, 10000))
    return app.exec()


def main() -> int:
    multiprocessing.freeze_support()
    return run()


if __name__ == "__main__":
    sys.exit(main())
