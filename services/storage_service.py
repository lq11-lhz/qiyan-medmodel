from __future__ import annotations

import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from services.runtime_config import resolved_storage_root


STORAGE_ROOT = resolved_storage_root()
STORAGE_SCHEME = "local://"
LEGACY_STORAGE_ROOTS_ENV = "LEGACY_STORAGE_ROOTS"
LEGACY_STORAGE_ROOTS_SEPARATOR = ";"


class StorageReferenceError(ValueError):
    """A storage reference is unsafe, invalid, or unavailable."""


def is_storage_uri(reference: str | Path | None) -> bool:
    return isinstance(reference, str) and reference.startswith(STORAGE_SCHEME)


def _root_path(root: str | Path | None = None) -> Path:
    return Path(root) if root is not None else resolved_storage_root()


def _is_absolute_text(value: str) -> bool:
    windows_path = PureWindowsPath(value)
    return (
        Path(value).is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or PurePosixPath(value).is_absolute()
    )


def _is_fully_absolute_text(value: str) -> bool:
    return (
        Path(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or PurePosixPath(value).is_absolute()
    )


def _safe_relative_path(value: str) -> PurePosixPath:
    if not value or "\\" in value or _is_absolute_text(value):
        raise StorageReferenceError("存储引用无效。")
    relative = PurePosixPath(value)
    if any(part in {"..", ""} for part in relative.parts):
        raise StorageReferenceError("存储引用无效。")
    return relative


def _resolve_against_root(reference: str, root: Path) -> Path:
    relative = _safe_relative_path(reference)
    resolved_root = root.resolve()
    candidate = (resolved_root / Path(*relative.parts)).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise StorageReferenceError("存储引用无效。") from exc
    return candidate


def _is_within(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def _is_forbidden_legacy_path(path: Path) -> bool:
    raw = str(path)
    windows_path = PureWindowsPath(raw)
    if str(windows_path.drive).startswith("\\\\"):
        return True

    resolved = path.resolve()
    if resolved == Path(resolved.anchor).resolve():
        return True

    parts = [part.casefold().strip("\\/") for part in resolved.parts]
    if len(parts) >= 2 and parts[1] == "windows":
        return True

    posix_value = resolved.as_posix().casefold().rstrip("/")
    return any(
        posix_value == protected or posix_value.startswith(f"{protected}/")
        for protected in ("/etc", "/root", "/proc", "/sys", "/dev")
    )


def configured_legacy_storage_roots() -> tuple[Path, ...]:
    """Return explicitly configured read-only roots for historical absolute paths.

    LEGACY_STORAGE_ROOTS is a semicolon-separated list on every platform. An empty
    value disables compatibility reads outside LOCAL_STORAGE_ROOT.
    """
    raw = os.getenv(LEGACY_STORAGE_ROOTS_ENV, "").strip()
    if not raw:
        return ()

    roots: list[Path] = []
    for value in raw.split(LEGACY_STORAGE_ROOTS_SEPARATOR):
        value = value.strip()
        if not value:
            continue
        windows_path = PureWindowsPath(value)
        if not _is_fully_absolute_text(value) or str(windows_path.drive).startswith("\\\\"):
            raise StorageReferenceError("历史存储目录配置无效。")
        root = Path(value).expanduser().resolve()
        if _is_forbidden_legacy_path(root):
            raise StorageReferenceError("历史存储目录配置无效。")
        roots.append(root)
    return tuple(roots)


def _resolve_absolute_reference(reference: str, current_root: Path) -> Path:
    windows_path = PureWindowsPath(reference)
    if not _is_fully_absolute_text(reference) or str(windows_path.drive).startswith("\\\\"):
        raise StorageReferenceError("历史任务文件不可用。")

    candidate = Path(reference).expanduser().resolve()
    if _is_forbidden_legacy_path(candidate):
        raise StorageReferenceError("历史任务文件不可用。")

    allowed_roots = (current_root.resolve(), *configured_legacy_storage_roots())
    if not any(_is_within(candidate, root) for root in allowed_roots):
        raise StorageReferenceError("历史任务文件不可用。")
    return candidate


def to_storage_uri(path: str | Path) -> str:
    root = _root_path().resolve()
    if is_storage_uri(path):
        candidate = _resolve_against_root(str(path)[len(STORAGE_SCHEME) :], root)
    else:
        raw = str(path)
        candidate = Path(raw)
        if not _is_absolute_text(raw):
            candidate = root / candidate
        candidate = candidate.resolve()
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise StorageReferenceError("文件不属于本地存储目录。") from exc
    return f"{STORAGE_SCHEME}{relative.as_posix()}"


def resolve_storage_reference(
    reference: str | Path,
    *,
    must_exist: bool = True,
) -> Path:
    raw = str(reference or "").strip()
    if not raw:
        raise StorageReferenceError("存储文件不可用。")
    root = _root_path().resolve()
    historical_absolute = False
    if is_storage_uri(raw):
        candidate = _resolve_against_root(raw[len(STORAGE_SCHEME) :], root)
    elif _is_absolute_text(raw):
        historical_absolute = True
        candidate = _resolve_absolute_reference(raw, root)
    else:
        candidate = _resolve_against_root(raw.replace("\\", "/"), root)
    if must_exist and not candidate.exists():
        message = "历史任务文件不可用。" if historical_absolute else "存储文件不可用。"
        raise StorageReferenceError(message)
    return candidate


@dataclass(frozen=True)
class StoredFile:
    local_path: str
    storage_uri: str
    # Compatibility name only: this is a server-side storage reference, not a browser URL.
    download_url: str


class LocalStorage:
    scheme = "local"

    def __init__(self, root: str | Path = STORAGE_ROOT):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe_name(self, filename: str) -> str:
        stem = Path(filename or "file").stem or "file"
        suffix = Path(filename or "").suffix
        return f"{stem}_{uuid.uuid4().hex[:10]}{suffix}"

    def _stored(self, path: Path) -> StoredFile:
        path = path.resolve()
        relative = path.relative_to(self.root.resolve()).as_posix()
        uri = f"local://{relative}"
        return StoredFile(local_path=str(path), storage_uri=uri, download_url=uri)

    def _path_from_uri(self, storage_uri: str) -> Path:
        if storage_uri.startswith(STORAGE_SCHEME):
            return _resolve_against_root(storage_uri[len(STORAGE_SCHEME) :], self.root)
        raw = str(storage_uri)
        if _is_absolute_text(raw):
            return _resolve_absolute_reference(raw, self.root)
        return _resolve_against_root(raw.replace("\\", "/"), self.root)

    def save_upload_file(self, payload: bytes, *, user_id: int, filename: str, category: str = "uploads") -> StoredFile:
        folder = self.root / "users" / str(user_id) / category
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / self._safe_name(filename)
        path.write_bytes(payload)
        return self._stored(path)

    def download_file(self, storage_uri: str) -> str:
        path = self._path_from_uri(storage_uri)
        if not path.exists():
            raise StorageReferenceError(
                "历史任务文件不可用。" if _is_absolute_text(str(storage_uri)) else "存储文件不可用。"
            )
        return str(path)

    def upload_result_file(self, local_path: str | Path, *, user_id: int, job_id: str, filename: str | None = None) -> StoredFile:
        src = resolve_storage_reference(local_path)
        folder = self.root / "users" / str(user_id) / "jobs" / job_id / "results"
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / (filename or src.name)
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return self._stored(dest)

    def get_download_url(self, storage_uri: str) -> str:
        """Compatibility API returning a storage URI, never a browser URL."""
        if not is_storage_uri(storage_uri):
            raise StorageReferenceError("下载引用必须使用 local:// 存储 URI。")
        _resolve_against_root(storage_uri[len(STORAGE_SCHEME) :], self.root)
        return storage_uri

    def delete_file(self, storage_uri: str) -> bool:
        if not is_storage_uri(storage_uri):
            raise StorageReferenceError("只能删除 local:// 存储 URI 指向的文件。")
        path = _resolve_against_root(storage_uri[len(STORAGE_SCHEME) :], self.root)
        if path.exists() and path.is_file():
            path.unlink()
            return True
        return False

    def build_job_output_dir(self, *, user_id: int, job_id: str) -> dict[str, str]:
        folder = self.root / "users" / str(user_id) / "jobs" / job_id
        folder.mkdir(parents=True, exist_ok=True)
        stored = self._stored(folder)
        return {
            "local_path": stored.local_path,
            "storage_uri": stored.storage_uri,
            "download_url": stored.download_url,
        }

    def build_model_dir(self, *, user_id: int, model_id: str) -> dict[str, str]:
        folder = self.root / "users" / str(user_id) / "models" / model_id
        folder.mkdir(parents=True, exist_ok=True)
        stored = self._stored(folder)
        return {
            "local_path": stored.local_path,
            "storage_uri": stored.storage_uri,
            "download_url": stored.download_url,
        }


_storage = LocalStorage()


def get_storage() -> LocalStorage:
    global _storage
    configured_root = resolved_storage_root().resolve()
    if _storage.root.resolve() != configured_root:
        _storage = LocalStorage(configured_root)
    return _storage


def save_upload_file(payload: bytes, *, user_id: int, filename: str, category: str = "uploads") -> StoredFile:
    return get_storage().save_upload_file(payload, user_id=user_id, filename=filename, category=category)


def download_file(storage_uri: str) -> str:
    return get_storage().download_file(storage_uri)


def upload_result_file(local_path: str | Path, *, user_id: int, job_id: str, filename: str | None = None) -> StoredFile:
    return get_storage().upload_result_file(local_path, user_id=user_id, job_id=job_id, filename=filename)


def get_download_url(storage_uri: str) -> str:
    return get_storage().get_download_url(storage_uri)


def delete_file(storage_uri: str) -> bool:
    return get_storage().delete_file(storage_uri)


def build_job_output_dir(*, user_id: int, job_id: str) -> dict[str, str]:
    return get_storage().build_job_output_dir(user_id=user_id, job_id=job_id)
