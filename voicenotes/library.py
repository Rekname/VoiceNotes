import contextlib
import hashlib
import json
import logging
import shutil
import sqlite3
import tempfile
import threading
import uuid
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from voicenotes.audio import SUPPORTED_EXTENSIONS
from voicenotes.config import tr
from voicenotes.models import Transcript, format_clock, now_iso

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    source_name TEXT NOT NULL DEFAULT '',
    audio_file  TEXT NOT NULL,
    audio_sha256 TEXT NOT NULL DEFAULT '',
    duration    REAL NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'new',
    error       TEXT NOT NULL DEFAULT '',
    options     TEXT NOT NULL DEFAULT '{}',
    transcript  TEXT,
    search_text TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS revisions (
    recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    replaced_at TEXT NOT NULL,
    body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS revisions_recording ON revisions(recording_id);
CREATE TABLE IF NOT EXISTS profiles (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    embedding  BLOB NOT NULL,
    samples    INTEGER NOT NULL DEFAULT 1,
    seconds    REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

@dataclass
class Recording:
    id: str
    title: str
    source_name: str
    audio_path: Path
    duration: float
    created_at: str
    status: str
    error: str = ""
    options: dict = field(default_factory=dict)
    transcript: Transcript | None = None
    audio_sha256: str = ""


@dataclass
class Profile:
    id: int
    name: str
    embedding: np.ndarray
    samples: int
    seconds: float
    created_at: str
    updated_at: str


def _search_text(transcript: Transcript | None) -> str:
    if transcript is None:
        return ""
    names = " ".join(s.name for s in transcript.speakers.values())
    summaries = " ".join(s.text for s in transcript.current_summaries().values())
    return f"{names}\n{transcript.text()}\n{summaries}".lower()


def audio_digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _revision_body(transcript: Transcript) -> str:
    return "\n".join(f"[{format_clock(s.start)}] {transcript.speaker_name(s.speaker)}: {s.text}"
                     for s in transcript.segments)


class Library:
    def __init__(self, root: Path):
        self.root = root
        self.audio_dir = root / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(root / "library.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.create_function("py_lower", 1, lambda s: s.lower() if s else s,
                                 deterministic=True)
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(SCHEMA)
            columns = {row["name"] for row in self._db.execute("PRAGMA table_info(recordings)")}
            if "audio_sha256" not in columns:
                self._exec("ALTER TABLE recordings ADD audio_sha256 TEXT NOT NULL DEFAULT ''")
            self._exec("UPDATE recordings SET status='new'"
                       " WHERE status IN ('queued', 'processing')")
            known = {r[0] for r in self._exec("SELECT audio_file FROM recordings")}
        except sqlite3.DatabaseError:
            self._db.close()
            raise
        for path in self.audio_dir.iterdir():
            if path.is_file() and path.name not in known:
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)

    def _exec(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock, self._db:
            return self._db.execute(sql, args).fetchall()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @staticmethod
    def _transcript(row: sqlite3.Row) -> Transcript | None:
        if not row["transcript"]:
            return None
        try:
            return Transcript.from_dict(json.loads(row["transcript"]))
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError):
            log.exception("Стенограмма записи %s повреждена", row["id"])
            return None

    def _row(self, row: sqlite3.Row, with_transcript: bool) -> Recording:
        transcript = self._transcript(row) if with_transcript else None
        try:
            options = json.loads(row["options"] or "{}")
        except (ValueError, TypeError, RecursionError):
            log.exception("Параметры записи %s повреждены", row["id"])
            options = {}
        return Recording(
            id=row["id"],
            title=row["title"],
            source_name=row["source_name"],
            audio_path=self.audio_dir / row["audio_file"],
            audio_sha256=row["audio_sha256"],
            duration=row["duration"],
            created_at=row["created_at"],
            status=row["status"],
            error=row["error"],
            options=options if isinstance(options, dict) else {},
            transcript=transcript,
        )

    def add(
        self,
        source: Path,
        title: str | None = None,
        duration: float = 0.0,
        source_name: str | None = None,
    ) -> Recording:
        rec_id = uuid.uuid4().hex[:12]
        audio_file = f"{rec_id}{source.suffix.lower()}"
        self._exec(
            "INSERT INTO recordings (id, title, source_name, audio_file, duration, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (rec_id, title or source.stem, source_name or source.name, audio_file, duration,
             now_iso()),
        )
        try:
            dest = self.audio_dir / audio_file
            shutil.copy2(source, dest)
            self._exec("UPDATE recordings SET audio_sha256=? WHERE id=?",
                       (audio_digest(dest), rec_id))
        except BaseException:
            self.delete(rec_id)
            raise
        return self.get(rec_id)

    def _add_project(self, audio: Path, digest: str, title: str, source_name: str,
                     options: dict, transcript: Transcript) -> Recording:
        rec_id = uuid.uuid4().hex
        dest = self.audio_dir / f"{rec_id}{audio.suffix}"
        with self._lock:
            try:
                with self._db:
                    self._db.execute(
                        "INSERT INTO recordings (id, title, source_name, audio_file, audio_sha256,"
                        " duration, created_at, status, options, transcript, search_text)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, 'done', ?, ?, ?)",
                        (rec_id, title, source_name, dest.name, digest, transcript.duration,
                         now_iso(), json.dumps(options),
                         json.dumps(transcript.to_dict(), ensure_ascii=False),
                         _search_text(transcript)),
                    )
                    audio.rename(dest)
            except BaseException:
                if not audio.exists():
                    dest.unlink(missing_ok=True)
                raise
            return self.get(rec_id)

    def get(self, rec_id: str) -> Recording | None:
        rows = self._exec("SELECT * FROM recordings WHERE id=?", (rec_id,))
        return self._row(rows[0], True) if rows else None

    def recordings(self, query: str = "") -> list[Recording]:
        sql = ("SELECT id, title, source_name, audio_file, audio_sha256, duration,"
               " created_at, status, error,"
               " options, NULL AS transcript FROM recordings")
        args: tuple = ()
        if query.strip():
            text = query.strip().lower().replace("\\", "\\\\")
            pattern = "%" + text.replace("%", "\\%").replace("_", "\\_") + "%"
            sql += " WHERE py_lower(title) LIKE ? ESCAPE '\\' OR search_text LIKE ? ESCAPE '\\'"
            args = (pattern, pattern)
        sql += " ORDER BY created_at DESC"
        return [self._row(r, False) for r in self._exec(sql, args)]

    def save_transcript(self, rec_id: str, transcript: Transcript) -> None:
        with self._lock, self._db:
            row = self._db.execute("SELECT id, transcript FROM recordings WHERE id=?",
                                   (rec_id,)).fetchone()
            old = self._transcript(row) if row else None
            if old and old.summary_source() != transcript.summary_source():
                self._db.execute("INSERT INTO revisions VALUES (?, ?, ?)",
                                 (rec_id, now_iso(), _revision_body(old)))
            self._db.execute(
                "UPDATE recordings SET transcript=?, search_text=?, duration=?, status='done',"
                " error='' WHERE id=?",
                (json.dumps(transcript.to_dict(), ensure_ascii=False), _search_text(transcript),
                 transcript.duration, rec_id),
            )

    def history(self, rec_id: str) -> str:
        rec = self.get(rec_id)
        if not rec or not rec.transcript:
            raise ProjectError(tr("errors.not_processed"))
        digest = audio_digest(rec.audio_path)
        state = "unknown" if not rec.audio_sha256 else (
            "ok" if digest == rec.audio_sha256 else "changed")
        lines = [rec.title, rec.source_name, rec.created_at,
                 f"{rec.transcript.asr} · {rec.transcript.diarizer}",
                 tr("history.original", value=rec.audio_sha256 or "—"),
                 tr("history.current", value=digest), tr(f"history.{state}")]
        for row in self._exec("SELECT * FROM revisions WHERE recording_id=? ORDER BY rowid",
                              (rec_id,)):
            lines.extend(["", tr("history.before", time=row["replaced_at"]), row["body"]])
        lines.extend(["", tr("history.latest"), _revision_body(rec.transcript)])
        return "\n".join(lines) + "\n"

    def set_status(self, rec_id: str, status: str, error: str = "") -> None:
        self._exec("UPDATE recordings SET status=?, error=? WHERE id=?", (status, error, rec_id))

    def restore_status(self, rec_id: str) -> None:
        self._exec("UPDATE recordings SET status=CASE WHEN transcript IS NULL THEN 'new' "
                   "ELSE 'done' END, error='' WHERE id=?", (rec_id,))

    def set_options(self, rec_id: str, options: dict) -> None:
        self._exec("UPDATE recordings SET options=? WHERE id=?", (json.dumps(options), rec_id))

    def rename(self, rec_id: str, title: str) -> None:
        self._exec("UPDATE recordings SET title=? WHERE id=?", (title, rec_id))

    def delete(self, rec_id: str) -> None:
        rec = self.get(rec_id)
        self._exec("DELETE FROM recordings WHERE id=?", (rec_id,))
        if rec:
            with contextlib.suppress(PermissionError):
                rec.audio_path.unlink(missing_ok=True)

    def profiles(self) -> list[Profile]:
        rows = self._exec("SELECT * FROM profiles ORDER BY name COLLATE NOCASE")
        return [
            Profile(r["id"], r["name"], np.frombuffer(r["embedding"], dtype=np.float32).copy(),
                    r["samples"], r["seconds"], r["created_at"], r["updated_at"])
            for r in rows
        ]

    def add_profile(self, name: str, embedding: np.ndarray, seconds: float) -> int:
        stamp = now_iso()
        blob = np.asarray(embedding, dtype=np.float32).tobytes()
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT INTO profiles (name, embedding, seconds, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?)", (name, blob, seconds, stamp, stamp))
            return cur.lastrowid

    def extend_profile(self, profile_id: int, embedding: np.ndarray, seconds: float) -> None:
        with self._lock, self._db:
            row = self._db.execute("SELECT embedding, seconds FROM profiles WHERE id=?",
                                   (profile_id,)).fetchone()
            if row is None:
                return
            total = row["seconds"] + seconds
            weight = row["seconds"] / total if total > 0 else 0.5
            old = np.frombuffer(row["embedding"], dtype=np.float32)
            merged = weight * old + (1 - weight) * np.asarray(embedding, np.float32)
            merged /= np.linalg.norm(merged) or 1.0
            self._db.execute("UPDATE profiles SET embedding=?, samples=samples+1, seconds=?,"
                             " updated_at=? WHERE id=?",
                             (merged.astype(np.float32).tobytes(), total, now_iso(), profile_id))

    def rename_profile(self, profile_id: int, name: str) -> None:
        self._exec("UPDATE profiles SET name=?, updated_at=? WHERE id=?",
                   (name, now_iso(), profile_id))

    def delete_profile(self, profile_id: int) -> None:
        self._exec("DELETE FROM profiles WHERE id=?", (profile_id,))
        for row in self._exec("SELECT id, transcript FROM recordings WHERE transcript IS NOT NULL"):
            transcript = self._transcript(row)
            if transcript and transcript.unlink_profile(profile_id):
                self._exec("UPDATE recordings SET transcript=? WHERE id=?",
                           (json.dumps(transcript.to_dict(), ensure_ascii=False), row["id"]))


FORMAT = "voicenotes-project"
EXTENSION = ".vnotes"
MAX_AUDIO_BYTES = 4 * 1024**3
MAX_MANIFEST_BYTES = 64 * 1024**2


class ProjectError(RuntimeError):
    pass


def export_project(recording: Recording, path: Path, *, include_embeddings: bool = False) -> None:
    if recording.transcript is None:
        raise ProjectError(tr("errors.not_processed"))
    digest = audio_digest(recording.audio_path)
    if recording.audio_sha256 and recording.audio_sha256 != digest:
        raise ProjectError(tr("errors.audio_changed"))
    transcript = recording.transcript.to_dict()
    current = recording.transcript.current_summaries()
    transcript["summaries"] = {k: v for k, v in transcript["summaries"].items() if k in current}
    for speaker in transcript["speakers"]:
        speaker.pop("profile_id", None)
        speaker.pop("similarity", None)
        if not include_embeddings:
            speaker.pop("embedding", None)
    manifest = {
        "format": FORMAT,
        "version": 1,
        "title": recording.title,
        "source_name": recording.source_name,
        "created_at": recording.created_at,
        "options": recording.options,
        "transcript": transcript,
        "audio_sha256": digest,
        "audio": "audio" + recording.audio_path.suffix.lower(),
    }
    data = json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8")
    if len(data) > MAX_MANIFEST_BYTES:
        raise ProjectError(tr("errors.manifest_too_big"))
    if recording.audio_path.stat().st_size > MAX_AUDIO_BYTES:
        raise ProjectError(tr("errors.audio_too_big"))
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f, zipfile.ZipFile(f, "w") as zf:
            zf.writestr("manifest.json", data, compress_type=zipfile.ZIP_DEFLATED)
            zf.write(recording.audio_path, manifest["audio"], compress_type=zipfile.ZIP_STORED)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def import_project(path: Path, library: Library) -> Recording:
    try:
        return _read_project(path, library)
    except ProjectError:
        raise
    except (OSError, sqlite3.DatabaseError) as e:
        raise ProjectError(tr("errors.project_import", error=e)) from e
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, UnicodeError) as e:
        raise ProjectError(tr("errors.project_broken", error=e)) from e


def _read_project(path: Path, library: Library) -> Recording:
    with zipfile.ZipFile(path) as zf:
        try:
            info = zf.getinfo("manifest.json")
        except KeyError as e:
            raise ProjectError(tr("errors.no_manifest")) from e
        if info.file_size > MAX_MANIFEST_BYTES:
            raise ProjectError(tr("errors.manifest_too_big"))
        try:
            manifest = json.loads(zf.read(info).decode("utf-8"))
        except ValueError as e:
            raise ProjectError(tr("errors.manifest_broken")) from e
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
            raise ProjectError(tr("errors.not_project"))

        audio_name = str(manifest.get("audio", ""))
        suffix = Path(audio_name).suffix.lower()
        if audio_name != f"audio{suffix}" or suffix not in SUPPORTED_EXTENSIONS:
            raise ProjectError(tr("errors.bad_audio_name"))
        try:
            audio_info = zf.getinfo(audio_name)
        except KeyError as e:
            raise ProjectError(tr("errors.no_project_audio")) from e
        if audio_info.file_size > MAX_AUDIO_BYTES:
            raise ProjectError(tr("errors.audio_too_big"))

        try:
            transcript = Transcript.from_dict(manifest["transcript"])
            for speaker in transcript.speakers.values():
                speaker.profile_id = None
                speaker.similarity = None
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as e:
            raise ProjectError(tr("errors.transcript_broken")) from e

        tmp = library.root / f".import-{uuid.uuid4().hex}{suffix}"
        try:
            with zf.open(audio_info) as src, open(tmp, "wb") as dst:
                hasher = hashlib.sha256()
                written = 0
                while chunk := src.read(1 << 20):
                    written += len(chunk)
                    if written > MAX_AUDIO_BYTES:
                        raise ProjectError(tr("errors.audio_too_big"))
                    dst.write(chunk)
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            if "audio_sha256" in manifest and digest != manifest["audio_sha256"]:
                raise ProjectError(tr("errors.audio_changed"))
            title = str(manifest.get("title") or path.stem)[:200]
            source_name = str(manifest.get("source_name") or "").replace("\\", "/")
            options = manifest.get("options")
            return library._add_project(
                tmp, digest, title, Path(source_name).name[:255] or audio_name,
                options if isinstance(options, dict) else {}, transcript,
            )
        finally:
            tmp.unlink(missing_ok=True)
