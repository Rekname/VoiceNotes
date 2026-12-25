import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import tarfile
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from voicenotes import __version__
from voicenotes.config import models_dir, strings, tr

CHECKSUMS = json.loads(Path(__file__).with_name("checksums.json").read_text(encoding="utf-8"))
MIRROR_REPO = os.environ.get("VOICENOTES_MIRROR", "Rekname/voicenotes-models")
MIRROR_REVISION = os.environ.get("VOICENOTES_MIRROR_REVISION", "main")

_GIGAAM_CDN = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"
_SHERPA_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


def hf_url(repo: str, filename: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def mirror_url(path: str) -> str:
    return hf_url(MIRROR_REPO, path, MIRROR_REVISION)


@dataclass(frozen=True)
class Asset:
    path: str
    size: int
    url: str
    member: str | None = None
    gated: bool = False

    def valid(self, path: Path, *, verify: bool = False) -> bool:
        try:
            if not path.is_file() or path.stat().st_size != self.size:
                return False
            if verify and self.path in CHECKSUMS:
                with path.open("rb") as f:
                    return hashlib.file_digest(f, "sha256").hexdigest() == CHECKSUMS[self.path]
            return True
        except OSError:
            return False

    def publish(self, tmp: Path, dest: Path) -> None:
        if not self.valid(tmp, verify=True):
            tmp.unlink(missing_ok=True)
            raise DownloadError(tr("errors.integrity", path=self.path))
        tmp.replace(dest)


@dataclass(frozen=True)
class Model:
    key: str
    folder: str
    license: str
    assets: tuple[Asset, ...]

    @property
    def title(self) -> str:
        return strings().get(f"model.{self.key}", self.key)

    def path(self, root: Path) -> Path:
        return root / self.folder

    def missing(self, root: Path, *, verify: bool = False) -> list[Asset]:
        return [a for a in self.assets if not a.valid(root / a.path, verify=verify)]

    def installed(self, root: Path) -> bool:
        return not self.missing(root)

    @property
    def size(self) -> int:
        return sum(a.size for a in self.assets)


def _hf_assets(folder: str, repo: str, files: dict[str, int], gated: bool = False):
    return tuple(
        Asset(f"{folder}/{name}", size, hf_url(repo, name), gated=gated)
        for name, size in files.items()
    )


GIGAAM = Model(
    key="gigaam",
    folder="gigaam",
    license="MIT",
    assets=(
        Asset("gigaam/v3_e2e_rnnt.ckpt", 448_929_252, f"{_GIGAAM_CDN}/v3_e2e_rnnt.ckpt"),
        Asset(
            "gigaam/v3_e2e_rnnt_tokenizer.model",
            255_336,
            f"{_GIGAAM_CDN}/v3_e2e_rnnt_tokenizer.model",
        ),
    ),
)

WHISPER_SMALL = Model(
    key="whisper-small",
    folder="whisper/small",
    license="MIT",
    assets=_hf_assets(
        "whisper/small",
        "Systran/faster-whisper-small",
        {
            "config.json": 2_370,
            "model.bin": 483_546_902,
            "tokenizer.json": 2_203_239,
            "vocabulary.txt": 459_861,
        },
    ),
)

WHISPER_TURBO = Model(
    key="whisper-large-v3-turbo",
    folder="whisper/large-v3-turbo",
    license="MIT",
    assets=_hf_assets(
        "whisper/large-v3-turbo",
        "dropbox-dash/faster-whisper-large-v3-turbo",
        {
            "config.json": 2_263,
            "model.bin": 1_617_884_929,
            "preprocessor_config.json": 340,
            "tokenizer.json": 2_710_337,
            "vocabulary.json": 1_068_114,
        },
    ),
)

PYANNOTE = Model(
    key="pyannote",
    folder="pyannote/community-1",
    license="CC-BY-4.0",
    assets=_hf_assets(
        "pyannote/community-1",
        "pyannote/speaker-diarization-community-1",
        {
            "config.yaml": 444,
            "README.md": 9_978,
            "segmentation/pytorch_model.bin": 5_906_507,
            "embedding/pytorch_model.bin": 26_646_242,
            "plda/plda.npz": 133_852,
            "plda/xvec_transform.npz": 134_376,
        },
        gated=True,
    ),
)

SHERPA_SEGMENTATION = Model(
    key="sherpa-segmentation",
    folder="sherpa",
    license="MIT",
    assets=(
        Asset(
            "sherpa/segmentation.onnx",
            5_992_913,
            f"{_SHERPA_RELEASES}/speaker-segmentation-models/"
            "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
            member="sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
        ),
    ),
)

SPEAKER_EMBEDDING = Model(
    key="speaker-embedding",
    folder="sherpa",
    license="CC-BY-4.0",
    assets=(
        Asset(
            "sherpa/speaker-embedding.onnx",
            26_530_550,
            f"{_SHERPA_RELEASES}/speaker-recongition-models/"
            "wespeaker_en_voxceleb_resnet34_LM.onnx",
        ),
    ),
)

LLM = Model(
    key="llm",
    folder="llm",
    license="Apache-2.0",
    assets=(
        Asset(
            "llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            2_497_281_120,
            hf_url("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        ),
    ),
)

ALL_MODELS: tuple[Model, ...] = (
    GIGAAM,
    WHISPER_SMALL,
    WHISPER_TURBO,
    PYANNOTE,
    SHERPA_SEGMENTATION,
    SPEAKER_EMBEDDING,
    LLM,
)


def missing_models(root: Path) -> list[Model]:
    return [m for m in ALL_MODELS if not m.installed(root)]


log = logging.getLogger(__name__)

ProgressFn = Callable[[int], None]
_CHUNK = 1 << 18


class DownloadError(RuntimeError):
    pass


class Cancelled(Exception):
    pass


def _hf_token() -> str | None:
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def fetch(
    url: str,
    dest: Path,
    progress: ProgressFn | None = None,
    cancel: threading.Event | None = None,
    token: str | None = None,
    asset: Asset | None = None,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.exists() else 0

    if asset and offset >= asset.size:
        if asset.valid(part, verify=True):
            part.replace(dest)
            if progress:
                progress(asset.size)
            return
        part.unlink()
        offset = 0

    headers = {"User-Agent": f"VoiceNotes/{__version__}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if offset:
        headers["Range"] = f"bytes={offset}-"

    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=30)
    except urllib.error.HTTPError as e:
        if e.code == 416 and offset:
            part.unlink(missing_ok=True)
            return fetch(url, dest, progress, cancel, token, asset)
        raise

    with response:
        if offset and response.status != 206:
            offset = 0
        if progress and offset:
            progress(offset)
        with open(part, "ab" if offset else "wb") as out:
            while chunk := response.read(_CHUNK):
                if cancel is not None and cancel.is_set():
                    raise Cancelled
                out.write(chunk)
                if progress:
                    progress(len(chunk))
    if asset:
        asset.publish(part, dest)
    else:
        part.replace(dest)


def _extract_member(archive: Path, member: str, dest: Path, asset: Asset) -> None:
    with tarfile.open(archive, "r:*") as tar:
        source = tar.extractfile(member)
        if source is None:
            raise DownloadError(tr("errors.no_member", archive=archive.name, member=member))
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        with source, open(tmp, "wb") as out:
            shutil.copyfileobj(source, out)
        asset.publish(tmp, dest)


def install_asset(
    asset: Asset,
    root: Path,
    progress: ProgressFn | None = None,
    cancel: threading.Event | None = None,
    use_mirror: bool = True,
) -> None:
    dest = root / asset.path
    if asset.valid(dest, verify=True):
        if progress:
            progress(asset.size)
        return

    errors = []
    if use_mirror:
        try:
            fetch(mirror_url(asset.path), dest, progress, cancel, asset=asset)
            return
        except Cancelled:
            raise
        except Exception as e:
            log.warning("Зеркало недоступно для %s: %s", asset.path, e)
            errors.append(tr("errors.mirror", error=e))

    token = _hf_token() if asset.gated else None
    try:
        if asset.member:
            archive = root / ".downloads" / asset.url.rsplit("/", 1)[-1]
            fetch(asset.url, archive, progress, cancel)
            _extract_member(archive, asset.member, dest, asset)
            archive.unlink(missing_ok=True)
        else:
            fetch(asset.url, dest, progress, cancel, token, asset)
    except Cancelled:
        raise
    except Exception as e:
        errors.append(tr("errors.source", error=e))
        hint = tr("errors.need_token") if asset.gated and not token else ""
        raise DownloadError(tr("errors.download", path=asset.path, hint=hint,
                               errors="; ".join(errors))) from e


def install_models(
    models: Iterable[Model],
    root: Path,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel: threading.Event | None = None,
    use_mirror: bool = True,
    errors: list[str] | None = None,
) -> None:
    pending = [(model, model.missing(root, verify=True)) for model in models]
    total = sum(a.size for _, assets in pending for a in assets)
    done = 0

    for model, assets in pending:
        for asset in assets:
            asset_done = 0

            def progress(n: int, _title=model.title) -> None:
                nonlocal done, asset_done
                done += n
                asset_done += n
                if on_progress:
                    on_progress(min(done, total), total, _title)

            try:
                install_asset(asset, root, progress, cancel, use_mirror)
            except DownloadError as e:
                if errors is None:
                    raise
                errors.append(f"{model.title}: {e}")
                done += max(0, asset.size - asset_done)
                break
            done += max(0, asset.size - asset_done)
            if on_progress:
                on_progress(min(done, total), total, model.title)


def run_download(models: list[Model], emit, cancel) -> str:
    def progress(done, total, title):
        if cancel.cancelled:
            raise Cancelled
        emit({"type": "progress", "done": done, "total": total, "title": title})

    errors = []
    try:
        install_models(models, models_dir(), progress, errors=errors)
    except Cancelled:
        cancel.check()
        raise
    return "\n".join(errors)


def main() -> int:
    parser = argparse.ArgumentParser(description=tr("models.cli"))
    parser.add_argument("keys", nargs="*", help=tr("models.cli_keys"))
    parser.add_argument("--no-mirror", action="store_true", help=tr("models.cli_no_mirror"))
    parser.add_argument("--verify", action="store_true", help=tr("models.verify"))
    args = parser.parse_args()

    models = [m for m in ALL_MODELS if not args.keys or m.key in args.keys]
    unknown = set(args.keys) - {m.key for m in ALL_MODELS}
    if unknown:
        parser.error(", ".join(sorted(unknown)))
    root = models_dir()
    if args.verify:
        failed = False
        for model in models:
            for asset in model.assets:
                if not asset.valid(root / asset.path, verify=True):
                    print(tr("errors.integrity", path=asset.path), file=sys.stderr)
                    failed = True
        if not failed:
            print(tr("models.verified"))
        return int(failed)
    last = -1

    def report(done: int, total: int, title: str) -> None:
        nonlocal last
        percent = int(done * 100 / total) if total else 100
        if percent != last:
            last = percent
            print(f"\r{percent:3d}%  {title[:60]:<60}", end="", flush=True)

    failed = False
    for model in models:
        try:
            install_models([model], root, report, use_mirror=not args.no_mirror)
        except DownloadError as e:
            failed = True
            print(f"\n{e}", file=sys.stderr)
    print("\n" + tr("models.dir", path=root))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
