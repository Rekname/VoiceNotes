import json
import logging
import logging.handlers
import os
import sys
import tomllib
import warnings
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

from platformdirs import user_config_path, user_data_path, user_log_path

APP_NAME = "VoiceNotes"
MAX_SPEAKERS = 30


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    path = Path(value).expanduser() if value else default
    path.mkdir(parents=True, exist_ok=True)
    return path


def data_dir() -> Path:
    return _env_path("VOICENOTES_DATA", user_data_path(APP_NAME, appauthor=False))


def models_dir() -> Path:
    return _env_path("VOICENOTES_MODELS", data_dir() / "models")


def library_dir() -> Path:
    return _env_path("VOICENOTES_LIBRARY", data_dir() / "library")


def config_dir() -> Path:
    return _env_path("VOICENOTES_CONFIG", user_config_path(APP_NAME, appauthor=False))


def log_dir() -> Path:
    return _env_path("VOICENOTES_LOGS", user_log_path(APP_NAME, appauthor=False))


LOCALE = Path(__file__).with_name("ru.toml")


def _flatten(data: dict, prefix: str = "") -> dict[str, str]:
    flat = {}
    for key, value in data.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


@cache
def strings() -> dict[str, str]:
    with LOCALE.open("rb") as f:
        return _flatten(tomllib.load(f))


def tr(key: str, **values) -> str:
    text = strings()[key]
    return text.format(**values) if values else text


_NOISY = ("pyannote", "lightning", "pytorch_lightning", "speechbrain", "faster_whisper",
          "numba", "urllib3", "httpx", "matplotlib", "fsspec")


def _ensure_std_streams() -> None:
    for fd, name in ((1, "stdout"), (2, "stderr")):
        try:
            os.fstat(fd)
        except OSError:
            null = os.open(os.devnull, os.O_WRONLY)
            if null != fd:
                os.dup2(null, fd)
                os.close(null)
        if getattr(sys, name) is None:
            setattr(sys, name, open(fd, "w", encoding="utf-8", closefd=False))


def setup_logging(name: str = "app") -> None:
    _ensure_std_streams()
    handler = logging.handlers.RotatingFileHandler(
        log_dir() / f"{name}.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    for noisy in _NOISY:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.captureWarnings(True)
    warnings.filterwarnings("ignore")


log = logging.getLogger(__name__)


@dataclass
class Settings:
    language: str = "ru"
    whisper_model: str = "small"
    diarizer: str = "pyannote"
    num_speakers: int = 0
    max_speakers: int = MAX_SPEAKERS
    identify_speakers: bool = True
    device: str = "auto"
    summary_level: str = "short"
    subtitle_format: str = "srt"
    subtitle_line_chars: int = 42
    subtitle_speakers: bool = True
    last_dir: str = ""
    export_dir: str = ""
    export_embeddings: bool = False

    @classmethod
    def load(cls) -> "Settings":
        path = config_dir() / "settings.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as e:
            log.warning("Не удалось прочитать настройки: %s", e)
            return cls()
        if not isinstance(data, dict):
            return cls()
        defaults = asdict(cls())
        settings = cls(**{k: v for k, v in data.items()
                          if k in defaults and type(v) is type(defaults[k])})
        settings.num_speakers = min(MAX_SPEAKERS, max(0, settings.num_speakers))
        settings.max_speakers = min(MAX_SPEAKERS, max(2, settings.max_speakers))
        settings.subtitle_line_chars = min(80, max(20, settings.subtitle_line_chars))
        return settings

    def save(self) -> None:
        path = config_dir() / "settings.json"
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2),
                           encoding="utf-8")
            tmp.replace(path)
        except OSError as e:
            log.warning("Не удалось сохранить настройки: %s", e)
