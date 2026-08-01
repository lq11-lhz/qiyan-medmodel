from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from services.runtime_config import resolved_storage_root


STORAGE_ROOT = resolved_storage_root()


@dataclass(frozen=True)
class StoredFile:
    local_path: str
    storage_uri: str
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
        return StoredFile(local_path=str(path), storage_uri=uri, download_url=str(path))

    def _path_from_uri(self, storage_uri: str) -> Path:
        if storage_uri.startswith("local://"):
            return self.root / storage_uri.replace("local://", "", 1)
        return Path(storage_uri)

    def save_upload_file(self, payload: bytes, *, user_id: int, filename: str, category: str = "uploads") -> StoredFile:
        folder = self.root / "users" / str(user_id) / category
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / self._safe_name(filename)
        path.write_bytes(payload)
        return self._stored(path)

    def download_file(self, storage_uri: str) -> str:
        return str(self._path_from_uri(storage_uri))

    def upload_result_file(self, local_path: str | Path, *, user_id: int, job_id: str, filename: str | None = None) -> StoredFile:
        src = Path(local_path)
        folder = self.root / "users" / str(user_id) / "jobs" / job_id / "results"
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / (filename or src.name)
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return self._stored(dest)

    def get_download_url(self, storage_uri: str) -> str:
        if storage_uri.startswith("local://"):
            return str(self._path_from_uri(storage_uri))
        return quote(storage_uri, safe="/:")

    def delete_file(self, storage_uri: str) -> bool:
        path = self._path_from_uri(storage_uri)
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
