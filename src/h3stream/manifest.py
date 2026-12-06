"""Pinned MLX 4-bit model manifest for the low-memory H3 runner.

The converted files come from ddalcu's Apple-Silicon H3 release.  They preserve
the MiniMax H3 Community License; the weights are not covered by this tool's
MIT license.  Importing this module never contacts Hugging Face or downloads.
Git-LFS object ids are SHA-256 digests of the complete large files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterator, Mapping
from urllib.parse import quote


H3_REPO_ID = "ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit"
# Snapshot observed on 2026-08-07. Pinning avoids silently mixing revisions.
H3_REVISION = "9c9273578ed5c2daf0b9a42eace823a6a49050ba"
HUGGING_FACE_BASE_URL = "https://huggingface.co"
MODEL_LICENSE_NAME = "MiniMax H3 Community License Agreement"
MODEL_LICENSE_URL = f"{HUGGING_FACE_BASE_URL}/{H3_REPO_ID}/blob/{H3_REVISION}/LICENSE"


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """One immutable remote model artifact.

    ``repo_path`` is both the path in the Hugging Face repository and the
    recommended path below a local model directory.
    """

    name: str
    component: str
    repo_path: str
    size: int
    sha256: str
    optional: bool = False
    repo_id: str = H3_REPO_ID
    revision: str = H3_REVISION

    def __post_init__(self) -> None:
        if not self.name or not self.component:
            raise ValueError("artifact name and component must not be empty")
        if self.repo_path.startswith("/") or ".." in self.repo_path.split("/"):
            raise ValueError(f"unsafe repository path: {self.repo_path!r}")
        if self.size <= 0:
            raise ValueError("artifact size must be positive")
        digest = self.sha256.lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"invalid SHA-256 digest for {self.name}")
        object.__setattr__(self, "sha256", digest)

    @property
    def filename(self) -> str:
        return self.repo_path.rsplit("/", 1)[-1]

    @property
    def url(self) -> str:
        # HUGGING_FACE_BASE_URL redirects the pinned set to a mirror, e.g.
        # https://hf-mirror.com, for networks where huggingface.co is unreachable.
        base = os.environ.get("HUGGING_FACE_BASE_URL") or HUGGING_FACE_BASE_URL
        repo = quote(self.repo_id, safe="/")
        revision = quote(self.revision, safe="")
        path = quote(self.repo_path, safe="/")
        return f"{base.rstrip('/')}/{repo}/resolve/{revision}/{path}"


H3_ARTIFACTS: tuple[ModelArtifact, ...] = (
    ModelArtifact(
        name="h3_transformer_mlx_q4",
        component="diffusion_model",
        repo_path="transformer.safetensors",
        size=18_698_813_290,
        sha256="a8e5a447024c373117e964034e33262659426d66b18320a5e36e80c82acd00ae",
    ),
    ModelArtifact(
        name="qwen3vl_32b_h3_mlx_q4",
        component="text_encoder",
        repo_path="text_encoder.safetensors",
        size=15_804_791_921,
        sha256="00a6817a979848c94a60aa9c0c380b2e6cb7735363aaabfaf1a6678fe4748a7f",
    ),
    ModelArtifact(
        name="h3_video_vae_mlx",
        component="video_vae",
        repo_path="video_vae.safetensors",
        size=5_207_808_496,
        sha256="7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
    ),
    ModelArtifact(
        name="h3_audio_vae_mlx",
        component="audio_vae",
        repo_path="audio_vae.safetensors",
        size=605_254_808,
        sha256="8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
        optional=True,
    ),
    ModelArtifact("config", "metadata", "config.json", 724, "37550ca664b3456544564464c1846a87afd890dc2e4d1029114956ea9f82d361"),
    ModelArtifact("tokenizer", "tokenizer", "tokenizer.json", 7_032_403, "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"),
    ModelArtifact("tokenizer_config", "tokenizer", "tokenizer_config.json", 11_003, "a07e942ac874baa13758de8d1fbdb186683cc03416b5589e1b6671c6b3057c68"),
    ModelArtifact("merges", "tokenizer", "merges.txt", 1_671_839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    ModelArtifact("vocab", "tokenizer", "vocab.json", 2_776_833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    ModelArtifact("model_license", "license", "LICENSE", 17_604, "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"),
    ModelArtifact("model_notice", "license", "NOTICE", 552, "3ea3c60ee64954fc0898e68b7534e3613ba74586256aec6edad557b7f217c7c6"),
    ModelArtifact("model_modifications", "license", "MODIFICATIONS.md", 1_630, "8a2a10482ccf8efbc135558d17a2d1d175e79d0828093821ee90fc8e1fda2053"),
)

ARTIFACTS = H3_ARTIFACTS
ARTIFACTS_BY_NAME: Mapping[str, ModelArtifact] = MappingProxyType(
    {artifact.name: artifact for artifact in H3_ARTIFACTS}
)


def get_artifact(name: str) -> ModelArtifact:
    """Return a manifest entry by stable short name."""

    try:
        return ARTIFACTS_BY_NAME[name]
    except KeyError as exc:
        choices = ", ".join(sorted(ARTIFACTS_BY_NAME))
        raise KeyError(f"unknown H3 artifact {name!r}; choose one of: {choices}") from exc


def iter_artifacts(*, include_optional: bool = True) -> Iterator[ModelArtifact]:
    """Iterate artifacts without performing network or filesystem work."""

    for artifact in H3_ARTIFACTS:
        if include_optional or not artifact.optional:
            yield artifact


def total_download_size(*, include_optional: bool = True) -> int:
    """Return the exact byte count for the selected pinned artifacts."""

    return sum(item.size for item in iter_artifacts(include_optional=include_optional))


def format_bytes(value: int) -> str:
    """Format an integer byte count using binary units."""

    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(amount) < 1024.0 or unit == "TiB":
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024.0
    raise AssertionError("unreachable")


__all__ = [
    "ARTIFACTS",
    "ARTIFACTS_BY_NAME",
    "H3_ARTIFACTS",
    "H3_REPO_ID",
    "H3_REVISION",
    "MODEL_LICENSE_NAME",
    "MODEL_LICENSE_URL",
    "ModelArtifact",
    "format_bytes",
    "get_artifact",
    "iter_artifacts",
    "total_download_size",
]
