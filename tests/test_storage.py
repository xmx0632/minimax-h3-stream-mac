from __future__ import annotations

import hashlib
import sys
import threading
import unittest
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from h3stream.manifest import H3_ARTIFACTS, H3_REVISION, total_download_size
from h3stream.storage import (
    DownloadResult,
    InsufficientSpaceError,
    IntegrityError,
    check_free_space,
    download_file,
    partial_path,
    require_free_space,
)


DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _RangeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        payload: bytes = self.server.payload  # type: ignore[attr-defined]
        range_header = self.headers.get("Range")
        self.server.requests.append(range_header)  # type: ignore[attr-defined]
        support_range: bool = self.server.support_range  # type: ignore[attr-defined]

        if range_header and support_range:
            prefix = "bytes="
            if not range_header.startswith(prefix) or not range_header.endswith("-"):
                self.send_error(400)
                return
            start = int(range_header[len(prefix) : -1])
            if start >= len(payload):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(payload)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = payload[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
        else:
            body = payload
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes" if support_range else "none")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        return


@contextmanager
def _server(payload: bytes, *, support_range: bool = True):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    server.payload = payload  # type: ignore[attr-defined]
    server.support_range = support_range  # type: ignore[attr-defined]
    server.requests = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}/model.bin"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class ManifestTests(unittest.TestCase):
    def test_manifest_is_pinned_to_real_mlx_q4_workflow_files(self) -> None:
        self.assertEqual(len(H3_REVISION), 40)
        self.assertGreaterEqual(len(H3_ARTIFACTS), 4)
        diffusion = H3_ARTIFACTS[0]
        self.assertEqual(diffusion.repo_path, "transformer.safetensors")
        self.assertEqual(diffusion.size, 18_698_813_290)
        self.assertEqual(
            diffusion.sha256,
            "a8e5a447024c373117e964034e33262659426d66b18320a5e36e80c82acd00ae",
        )
        self.assertIn(f"/resolve/{H3_REVISION}/", diffusion.url)
        self.assertEqual(total_download_size(), sum(item.size for item in H3_ARTIFACTS))


class DownloadTests(unittest.TestCase):
    def test_fresh_download_is_verified_and_atomically_promoted(self) -> None:
        payload = (b"h3-stream-test-" * 4096) + b"end"
        digest = hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as temp_dir, _server(payload) as (server, url):
            target = Path(temp_dir) / "weights.bin"
            snapshots: list[tuple[int, int]] = []
            result = download_file(
                url,
                target,
                expected_size=len(payload),
                expected_sha256=digest,
                reserve_bytes=0,
                chunk_size=1024,
                progress=lambda current, total: snapshots.append((current, total)),
                opener=DIRECT_OPENER,
            )

            self.assertIsInstance(result, DownloadResult)
            self.assertTrue(result.sha256_verified)
            self.assertFalse(result.already_present)
            self.assertEqual(result.downloaded_bytes, len(payload))
            self.assertEqual(target.read_bytes(), payload)
            self.assertFalse(partial_path(target).exists())
            self.assertEqual(server.requests, [None])
            self.assertEqual(snapshots[-1], (len(payload), len(payload)))

    def test_resume_sends_exact_http_range(self) -> None:
        payload = bytes(range(256)) * 1024
        digest = hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as temp_dir, _server(payload) as (server, url):
            target = Path(temp_dir) / "weights.bin"
            resume_at = 77_777
            partial_path(target).write_bytes(payload[:resume_at])

            result = download_file(
                url,
                target,
                expected_size=len(payload),
                expected_sha256=digest,
                reserve_bytes=0,
                opener=DIRECT_OPENER,
            )

            self.assertEqual(server.requests, [f"bytes={resume_at}-"])
            self.assertEqual(result.resumed_from, resume_at)
            self.assertEqual(result.downloaded_bytes, len(payload) - resume_at)
            self.assertEqual(target.read_bytes(), payload)

    def test_ignored_range_restarts_without_appending_duplicate_bytes(self) -> None:
        payload = b"0123456789abcdef" * 8192
        digest = hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as temp_dir, _server(payload, support_range=False) as (server, url):
            target = Path(temp_dir) / "weights.bin"
            resume_at = 1234
            partial_path(target).write_bytes(payload[:resume_at])

            result = download_file(
                url,
                target,
                expected_size=len(payload),
                expected_sha256=digest,
                reserve_bytes=0,
                opener=DIRECT_OPENER,
            )

            self.assertEqual(server.requests, [f"bytes={resume_at}-", None])
            self.assertEqual(result.resumed_from, resume_at)
            self.assertEqual(result.downloaded_bytes, len(payload))
            self.assertEqual(target.read_bytes(), payload)

    def test_failed_hash_never_replaces_existing_target(self) -> None:
        good = b"correct model bytes"
        bad = b"corrupt model bytes"
        self.assertEqual(len(good), len(bad))
        digest = hashlib.sha256(good).hexdigest()
        with TemporaryDirectory() as temp_dir, _server(bad) as (_server_obj, url):
            target = Path(temp_dir) / "weights.bin"
            target.write_bytes(b"keep this old file")

            with self.assertRaises(IntegrityError):
                download_file(
                    url,
                    target,
                    expected_size=len(good),
                    expected_sha256=digest,
                    reserve_bytes=0,
                    force=True,
                    opener=DIRECT_OPENER,
                )

            self.assertEqual(target.read_bytes(), b"keep this old file")
            self.assertEqual(partial_path(target).read_bytes(), bad)

    def test_sha_verification_can_be_disabled_explicitly(self) -> None:
        payload = b"payload"
        wrong_digest = "0" * 64
        with TemporaryDirectory() as temp_dir, _server(payload) as (_server_obj, url):
            target = Path(temp_dir) / "weights.bin"
            result = download_file(
                url,
                target,
                expected_size=len(payload),
                expected_sha256=wrong_digest,
                verify_sha256=False,
                reserve_bytes=0,
                opener=DIRECT_OPENER,
            )
            self.assertFalse(result.sha256_verified)
            self.assertEqual(target.read_bytes(), payload)

    def test_valid_existing_file_is_not_downloaded_again(self) -> None:
        payload = b"already here"
        digest = hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "weights.bin"
            target.write_bytes(payload)
            result = download_file(
                "http://127.0.0.1:1/should-not-connect",
                target,
                expected_size=len(payload),
                expected_sha256=digest,
                reserve_bytes=0,
            )
            self.assertTrue(result.already_present)
            self.assertEqual(result.downloaded_bytes, 0)


class SpaceTests(unittest.TestCase):
    def test_space_check_includes_reserve(self) -> None:
        with TemporaryDirectory() as temp_dir, mock.patch(
            "h3stream.storage.shutil.disk_usage",
            return_value=SimpleNamespace(total=10_000, used=4_000, free=6_000),
        ):
            result = check_free_space(temp_dir, 5_000, reserve_bytes=2_000)
            self.assertFalse(result.ok)
            self.assertEqual(result.shortfall_bytes, 1_000)
            with self.assertRaises(InsufficientSpaceError):
                require_free_space(temp_dir, 5_000, reserve_bytes=2_000)


if __name__ == "__main__":
    unittest.main()


def test_artifact_url_honors_mirror_env(monkeypatch):
    from h3stream.manifest import H3_REVISION, HUGGING_FACE_BASE_URL, get_artifact

    artifact = get_artifact("tokenizer")
    default = artifact.url
    assert default.startswith(HUGGING_FACE_BASE_URL)

    monkeypatch.setenv("HUGGING_FACE_BASE_URL", "https://hf-mirror.com")
    mirrored = artifact.url
    assert mirrored.startswith("https://hf-mirror.com/")
    assert mirrored.endswith("/resolve/" + H3_REVISION + "/tokenizer.json")
    assert mirrored.count("hf-mirror.com") == 1 and "huggingface.co" not in mirrored

    # a trailing slash on the override must not double up
    monkeypatch.setenv("HUGGING_FACE_BASE_URL", "https://hf-mirror.com/")
    assert artifact.url == mirrored
