"""Safe, resumable storage helpers for large H3 artifacts.

Downloads are written to ``<target>.part`` and atomically promoted with
``os.replace`` only after the expected size (and, optionally, SHA-256) matches.
The deterministic partial filename makes an interrupted HTTP Range download
resumable across process restarts.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable, Protocol

from .manifest import ModelArtifact


MIB = 1024 * 1024
GIB = 1024 * MIB
DEFAULT_CHUNK_SIZE = 8 * MIB
# The 16 GB machine needs room for run checkpoints, decoded frames, virtual
# memory/swap growth and a partially resumed artifact. Treat 20 GiB as a hard
# safety reserve for the user-facing downloader.
DEFAULT_RESERVE_BYTES = 20 * GIB
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


class StorageError(RuntimeError):
    """Base class for artifact storage failures."""


class DownloadError(StorageError):
    """A remote response or interrupted transfer was invalid."""


class IntegrityError(StorageError):
    """The downloaded size or digest did not match the manifest."""


class InsufficientSpaceError(StorageError):
    """The destination volume cannot safely hold the requested bytes."""


class ProgressCallback(Protocol):
    def __call__(self, downloaded: int, total: int) -> None: ...


@dataclass(frozen=True, slots=True)
class SpaceCheck:
    path: Path
    free_bytes: int
    required_bytes: int
    reserve_bytes: int

    @property
    def ok(self) -> bool:
        return self.free_bytes >= self.required_bytes + self.reserve_bytes

    @property
    def shortfall_bytes(self) -> int:
        return max(0, self.required_bytes + self.reserve_bytes - self.free_bytes)


@dataclass(frozen=True, slots=True)
class DownloadResult:
    path: Path
    size: int
    resumed_from: int
    downloaded_bytes: int
    sha256_verified: bool
    already_present: bool = False


def _existing_ancestor(path: Path) -> Path:
    candidate = path.expanduser().absolute()
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            raise FileNotFoundError(f"cannot locate a filesystem for {path}")
        candidate = parent
    return candidate


def check_free_space(
    destination: str | os.PathLike[str],
    required_bytes: int,
    *,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
) -> SpaceCheck:
    """Inspect destination free space without creating or deleting files."""

    if required_bytes < 0 or reserve_bytes < 0:
        raise ValueError("required and reserve byte counts must be non-negative")
    path = Path(destination).expanduser()
    usage = shutil.disk_usage(_existing_ancestor(path))
    return SpaceCheck(path=path, free_bytes=usage.free, required_bytes=required_bytes, reserve_bytes=reserve_bytes)


def require_free_space(
    destination: str | os.PathLike[str],
    required_bytes: int,
    *,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
) -> SpaceCheck:
    """Raise :class:`InsufficientSpaceError` when a download is unsafe."""

    result = check_free_space(destination, required_bytes, reserve_bytes=reserve_bytes)
    if not result.ok:
        raise InsufficientSpaceError(
            f"not enough free space on the destination volume: need "
            f"{required_bytes + reserve_bytes:,} bytes including reserve, "
            f"have {result.free_bytes:,} bytes (short by {result.shortfall_bytes:,})"
        )
    return result


def sha256_file(path: str | os.PathLike[str], *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Hash a file with bounded memory."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_path(root: str | os.PathLike[str], artifact: ModelArtifact) -> Path:
    """Return the manifest-preserving local path for an artifact."""

    base = Path(root).expanduser()
    candidate = base.joinpath(*artifact.repo_path.split("/"))
    # ModelArtifact already rejects '..'; this check also guards future callers.
    if os.path.commonpath((str(base.absolute()), str(candidate.absolute()))) != str(base.absolute()):
        raise ValueError(f"artifact path escapes model root: {artifact.repo_path!r}")
    return candidate


def partial_path(target: str | os.PathLike[str]) -> Path:
    path = Path(target)
    return path.with_name(path.name + ".part")


def _remaining_bytes(target: Path, expected_size: int) -> int:
    part = partial_path(target)
    if target.exists() and target.stat().st_size == expected_size:
        return 0
    if part.exists():
        current = part.stat().st_size
        if current <= expected_size:
            return expected_size - current
    return expected_size


def preflight_artifacts(
    root: str | os.PathLike[str],
    artifacts: Iterable[ModelArtifact],
    *,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
) -> SpaceCheck:
    """Check aggregate remaining bytes for a set of resumable downloads."""

    base = Path(root).expanduser()
    remaining = sum(_remaining_bytes(artifact_path(base, item), item.size) for item in artifacts)
    return require_free_space(base, remaining, reserve_bytes=reserve_bytes)


def _open_url(opener: object, request: urllib.request.Request, timeout: float) -> BinaryIO:
    method = getattr(opener, "open", opener)
    return method(request, timeout=timeout)  # type: ignore[no-any-return, operator]


def _status(response: BinaryIO) -> int:
    status = getattr(response, "status", None)
    if status is None:
        getcode = getattr(response, "getcode", None)
        status = getcode() if getcode is not None else None
    if status is None:
        raise DownloadError("remote response did not provide an HTTP status")
    return int(status)


def _validate_response(response: BinaryIO, offset: int, expected_size: int) -> bool:
    """Validate a response; return False when a Range request was ignored."""

    status = _status(response)
    encoding = response.headers.get("Content-Encoding", "identity").lower()  # type: ignore[attr-defined]
    if encoding not in ("", "identity"):
        raise DownloadError(f"unexpected content encoding {encoding!r}; byte ranges would be unsafe")

    if offset and status == 200:
        return False
    if status not in (200, 206):
        raise DownloadError(f"unexpected HTTP status {status}")
    if status == 206:
        value = response.headers.get("Content-Range", "")  # type: ignore[attr-defined]
        match = _CONTENT_RANGE.match(value.strip())
        if not match:
            raise DownloadError(f"invalid Content-Range header: {value!r}")
        start, end, total = match.groups()
        if int(start) != offset or int(end) < int(start):
            raise DownloadError(f"server returned the wrong byte range: {value!r}")
        if total != "*" and int(total) != expected_size:
            raise DownloadError(
                f"remote size changed: expected {expected_size:,} bytes, response reports {int(total):,}"
            )
    elif offset:
        raise DownloadError("server ignored a Range request")
    return True


def _sync_directory(path: Path) -> None:
    """Best-effort directory fsync after an atomic rename."""

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _verify_complete(path: Path, expected_size: int, expected_sha256: str | None) -> bool:
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise IntegrityError(f"size mismatch for {path.name}: expected {expected_size:,}, got {actual_size:,}")
    if expected_sha256 is None:
        return False
    actual_digest = sha256_file(path)
    if actual_digest.lower() != expected_sha256.lower():
        raise IntegrityError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256.lower()}, got {actual_digest.lower()}"
        )
    return True


def download_file(
    url: str,
    target: str | os.PathLike[str],
    *,
    expected_size: int,
    expected_sha256: str | None = None,
    verify_sha256: bool = True,
    resume: bool = True,
    force: bool = False,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    timeout: float = 60.0,
    retries: int = 3,
    progress: ProgressCallback | None = None,
    opener: object = urllib.request.urlopen,
) -> DownloadResult:
    """Download one known-size file with Range resume and atomic promotion.

    A valid existing target is returned unchanged. ``force=True`` permits
    replacing an invalid target, but the old target remains intact until the new
    partial file has passed validation.
    """

    if expected_size <= 0:
        raise ValueError("expected_size must be positive")
    if chunk_size <= 0 or timeout <= 0 or retries < 0:
        raise ValueError("chunk_size and timeout must be positive; retries must be non-negative")
    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.lower()
        if len(expected_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in expected_sha256):
            raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")
    digest_to_check = expected_sha256 if verify_sha256 else None

    destination = Path(target).expanduser()
    part = partial_path(destination)
    if destination.is_symlink() or part.is_symlink():
        raise StorageError("refusing to write through a symbolic link")
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        try:
            verified = _verify_complete(destination, expected_size, digest_to_check)
        except IntegrityError:
            if not force:
                raise
        else:
            return DownloadResult(
                path=destination,
                size=expected_size,
                resumed_from=expected_size,
                downloaded_bytes=0,
                sha256_verified=verified,
                already_present=True,
            )

    if not resume and part.exists():
        with part.open("wb"):
            pass
    if part.exists() and part.stat().st_size > expected_size:
        if not force:
            raise IntegrityError(
                f"partial file is larger than expected ({part.stat().st_size:,} > {expected_size:,}); "
                "use force=True to restart it"
            )
        with part.open("wb"):
            pass

    if part.exists() and part.stat().st_size == expected_size:
        try:
            verified = _verify_complete(part, expected_size, digest_to_check)
        except IntegrityError:
            if not force:
                raise
            with part.open("wb"):
                pass
        else:
            os.replace(part, destination)
            _sync_directory(destination.parent)
            return DownloadResult(destination, expected_size, expected_size, 0, verified)

    start_offset = part.stat().st_size if part.exists() and resume else 0
    if not resume and start_offset:
        with part.open("wb"):
            pass
        start_offset = 0
    require_free_space(destination.parent, expected_size - start_offset, reserve_bytes=reserve_bytes)

    attempt = 0
    restarted_after_ignored_range = False
    last_error: BaseException | None = None
    network_downloaded = 0
    while True:
        offset = part.stat().st_size if part.exists() else 0
        if offset == expected_size:
            break
        if offset > expected_size:
            raise IntegrityError(f"partial file grew beyond expected size: {offset:,} > {expected_size:,}")

        headers = {
            "Accept-Encoding": "identity",
            "User-Agent": "h3stream/0.1 (+https://huggingface.co/Comfy-Org/MiniMax-H3)",
        }
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers, method="GET")

        response: BinaryIO | None = None
        try:
            response = _open_url(opener, request, timeout)
            if not _validate_response(response, offset, expected_size):
                response.close()
                response = None
                if restarted_after_ignored_range:
                    raise DownloadError("server repeatedly ignored HTTP Range requests")
                # The server is usable but not resumable. Restart safely from byte zero.
                with part.open("wb"):
                    pass
                restarted_after_ignored_range = True
                continue

            mode = "ab" if offset else "wb"
            output = part.open(mode)
            try:
                while True:
                    block = response.read(chunk_size)
                    if not block:
                        break
                    output.write(block)
                    offset += len(block)
                    network_downloaded += len(block)
                    if offset > expected_size:
                        raise IntegrityError(
                            f"server sent more data than declared ({offset:,} > {expected_size:,})"
                        )
                    if progress is not None:
                        progress(offset, expected_size)
            finally:
                output.flush()
                os.fsync(output.fileno())
                output.close()
            last_error = None
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 416:
                raise DownloadError(
                    f"server rejected resume offset {offset:,}; partial file may belong to another revision"
                ) from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            last_error = exc
        finally:
            if response is not None:
                response.close()

        current = part.stat().st_size if part.exists() else 0
        if current == expected_size:
            break
        if current > expected_size:
            raise IntegrityError(f"partial file grew beyond expected size: {current:,} > {expected_size:,}")
        if attempt >= retries:
            detail = f": {last_error}" if last_error is not None else ""
            raise DownloadError(
                f"download ended at {current:,} of {expected_size:,} bytes after {attempt + 1} attempts{detail}"
            ) from last_error
        attempt += 1
        time.sleep(min(2 ** (attempt - 1), 8))

    verified = _verify_complete(part, expected_size, digest_to_check)
    os.replace(part, destination)
    _sync_directory(destination.parent)
    return DownloadResult(
        path=destination,
        size=expected_size,
        resumed_from=start_offset,
        downloaded_bytes=network_downloaded,
        sha256_verified=verified,
    )


def download_artifact(
    artifact: ModelArtifact,
    target: str | os.PathLike[str],
    *,
    url: str | None = None,
    verify_sha256: bool = True,
    **kwargs: object,
) -> DownloadResult:
    """Download a manifest artifact to an explicit target path."""

    return download_file(
        url or artifact.url,
        target,
        expected_size=artifact.size,
        expected_sha256=artifact.sha256,
        verify_sha256=verify_sha256,
        **kwargs,
    )


def download_artifacts(
    artifacts: Iterable[ModelArtifact],
    root: str | os.PathLike[str],
    *,
    verify_sha256: bool = True,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
    **kwargs: object,
) -> tuple[DownloadResult, ...]:
    """Preflight and download artifacts while preserving repository layout."""

    selected = tuple(artifacts)
    preflight_artifacts(root, selected, reserve_bytes=reserve_bytes)
    results = []
    for artifact in selected:
        results.append(
            download_artifact(
                artifact,
                artifact_path(root, artifact),
                verify_sha256=verify_sha256,
                reserve_bytes=reserve_bytes,
                **kwargs,
            )
        )
    return tuple(results)


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_RESERVE_BYTES",
    "DownloadError",
    "DownloadResult",
    "InsufficientSpaceError",
    "IntegrityError",
    "SpaceCheck",
    "StorageError",
    "artifact_path",
    "check_free_space",
    "download_artifact",
    "download_artifacts",
    "download_file",
    "partial_path",
    "preflight_artifacts",
    "require_free_space",
    "sha256_file",
]
