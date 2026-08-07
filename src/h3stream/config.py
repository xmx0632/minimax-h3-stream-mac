"""Validated request geometry for the constrained 16 GB experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


FPS = 24
AUDIO_LATENTS_PER_SECOND = 40
FRAME_CHUNK = 17
FRAME_REMAINDER = 5
CANVAS_MULTIPLE = 32
DEFAULT_TEXT_TOKENS = 256


def align_frames(value: int) -> int:
    """Snap upward to the H3 video-VAE grid ``17*n + 5``."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("frame count must be a positive integer")
    while value % FRAME_CHUNK != FRAME_REMAINDER:
        value += 1
    return value


def frames_for_seconds(seconds: float) -> int:
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds <= 0:
        raise ValueError("seconds must be positive")
    return align_frames(max(5, round(float(seconds) * FPS)))


@dataclass(frozen=True, slots=True)
class H3Request:
    """One deliberately narrow text-to-video request.

    Version 0.1 only plans text-to-video. Image/video reference conditioning is
    intentionally excluded because it adds a vision tower and more packed rows.
    """

    prompt: str
    width: int = 512
    height: int = 288
    frames: int = 124
    fps: int = FPS
    steps: int = 16
    seed: int = 42
    text_tokens_budget: int = DEFAULT_TEXT_TOKENS
    query_chunk: int = 256
    decode_audio: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        for name in ("width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < CANVAS_MULTIPLE:
                raise ValueError(f"{name} must be an integer >= {CANVAS_MULTIPLE}")
            if value % CANVAS_MULTIPLE:
                raise ValueError(f"{name} must be divisible by {CANVAS_MULTIPLE}")
        if self.frames < 5 or self.frames % FRAME_CHUNK != FRAME_REMAINDER:
            raise ValueError("frames must be on the H3 17*n+5 grid; use 124 for about 5 seconds")
        if self.fps != FPS:
            raise ValueError(f"H3 output is fixed at {FPS} fps")
        if not 1 <= self.steps <= 100:
            raise ValueError("steps must be between 1 and 100")
        if not 1 <= self.text_tokens_budget <= 2048:
            raise ValueError("text_tokens_budget must be between 1 and 2048")
        if self.query_chunk not in (32, 64, 128, 256, 512):
            raise ValueError("query_chunk must be one of 32, 64, 128, 256, 512")

    @classmethod
    def from_seconds(cls, prompt: str, seconds: float = 5.0, **kwargs: object) -> "H3Request":
        return cls(prompt=prompt, frames=frames_for_seconds(seconds), **kwargs)

    @property
    def duration_seconds(self) -> float:
        return self.frames / self.fps

    @property
    def video_latent_frames(self) -> int:
        return ((self.frames - FRAME_REMAINDER) // FRAME_CHUNK) * 5 + 2

    @property
    def audio_latent_frames(self) -> int:
        return round(self.duration_seconds * AUDIO_LATENTS_PER_SECOND)

    @property
    def video_tokens(self) -> int:
        # VAE is 16x spatial; DiT packs 2x2 spatial patches.
        return self.video_latent_frames * (self.height // 32) * (self.width // 32)

    @property
    def audio_tokens(self) -> int:
        # Stereo channels are packed as separate rows.
        return self.audio_latent_frames * 2

    @property
    def denoise_steps(self) -> int:
        """Number of model evaluations requested by the user."""

        return self.steps

    @property
    def packed_tokens(self) -> int:
        return self.text_tokens_budget + self.video_tokens + self.audio_tokens

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result.update(
            duration_seconds=self.duration_seconds,
            video_latent_frames=self.video_latent_frames,
            audio_latent_frames=self.audio_latent_frames,
            video_tokens=self.video_tokens,
            audio_tokens=self.audio_tokens,
            denoise_steps=self.denoise_steps,
            packed_tokens=self.packed_tokens,
        )
        return result

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.as_dict(), ensure_ascii=False, indent=2) + "\n")
        return destination
