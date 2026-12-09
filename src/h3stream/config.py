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
MAX_TEXT_TOKENS = 2048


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

    ``schedule="piflow"`` selects the pi-Flow (pi-H3 / pi-Flow v2) sigma grid: raw
    timesteps from ``max_raw_t`` down to a final-step-scaled end, pushed through the
    model's own shift for video and audio. ``dwd_decode`` predicts pixels with the DWD
    head at the last step instead of decoding through the video VAE -- requires an
    AdaLN-pruned pi-H3 checkpoint via ``transformer_path``. ``first_frame`` /
    ``last_frame`` name image files for FL2VA keyframe conditioning (anchored at the
    video's first / last latent frame; the first is stretched onto the canvas, any
    later one cover-cropped onto it). ``reference_images`` carries Ref2VA content
    references: images that condition the generation through the vision tower only --
    they set subject and style, never become frames of the video and add no packed
    anchor rows. ``reference_audios`` carries Ref2VA audio references: a bare
    ``"<Audio j>: "`` label plus clean stereo condition rows pinned at timestep 1.0
    ahead of the target audio. All four empty means plain text-to-video.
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
    lora: str = ""
    lora_strength: float = 1.0
    schedule: str = "uniform"
    max_raw_t: float = 0.93
    min_raw_t: float = 0.0
    final_step_size_scale: float = 0.6
    dwd_decode: bool = False
    transformer_path: str = ""
    first_frame: str = ""
    last_frame: str = ""
    reference_images: tuple[str, ...] = ()
    reference_audios: tuple[str, ...] = ()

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
        if not 1 <= self.text_tokens_budget <= MAX_TEXT_TOKENS:
            raise ValueError(f"text_tokens_budget must be between 1 and {MAX_TEXT_TOKENS}")
        if self.query_chunk not in (32, 64, 128, 256, 512):
            raise ValueError("query_chunk must be one of 32, 64, 128, 256, 512")
        if not isinstance(self.lora, str):
            raise ValueError("lora must be a path string (empty for no adapter)")
        if not 0.0 < float(self.lora_strength) <= 2.0:
            raise ValueError("lora_strength must be in (0, 2]")
        if self.schedule not in ("uniform", "piflow"):
            raise ValueError("schedule must be 'uniform' or 'piflow'")
        if not 0.0 < float(self.max_raw_t) <= 1.0:
            raise ValueError("max_raw_t must be in (0, 1]")
        if not 0.0 <= float(self.min_raw_t) < float(self.max_raw_t):
            raise ValueError("min_raw_t must be in [0, max_raw_t)")
        if not 0.01 <= float(self.final_step_size_scale) <= 10.0:
            raise ValueError("final_step_size_scale must be in [0.01, 10]")
        if self.schedule == "piflow" and self.steps < 2:
            raise ValueError("piflow schedule needs at least 2 steps")
        if self.dwd_decode and self.schedule != "piflow":
            raise ValueError("dwd_decode is a pi-Flow/pi-H3 path; set schedule='piflow'")
        if not isinstance(self.transformer_path, str):
            raise ValueError("transformer_path must be a path string (empty for the pinned base)")
        if not isinstance(self.first_frame, str):
            raise ValueError("first_frame must be a path string (empty for text-to-video)")
        if not isinstance(self.last_frame, str):
            raise ValueError("last_frame must be a path string (empty for no end anchor)")
        if not isinstance(self.reference_images, tuple) or not all(
            isinstance(item, str) for item in self.reference_images
        ):
            raise ValueError("reference_images must be a tuple of path strings")
        if not isinstance(self.reference_audios, tuple) or not all(
            isinstance(item, str) for item in self.reference_audios
        ):
            raise ValueError("reference_audios must be a tuple of path strings")
        if (self.reference_images or self.reference_audios) and (self.first_frame or self.last_frame):
            raise ValueError(
                "Ref2VA references cannot be combined with FL2VA keyframes yet"
            )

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
    def keyframe_images(self) -> tuple[str, ...]:
        """FL2VA keyframe image paths in packed order (first anchor, then last)."""
        return tuple(path for path in (self.first_frame, self.last_frame) if path)

    @property
    def keyframe_anchors(self) -> tuple[str, ...]:
        """One anchor per keyframe, in packed order."""
        anchors = []
        if self.first_frame:
            anchors.append("first")
        if self.last_frame:
            anchors.append("last")
        return tuple(anchors)

    @property
    def condition_video_rows(self) -> int:
        """Packed rows the FL2VA keyframes add: one latent frame of 2x2 patches each."""
        return len(self.keyframe_anchors) * (self.height // 32) * (self.width // 32)

    @property
    def packed_tokens(self) -> int:
        return self.text_tokens_budget + self.video_tokens + self.audio_tokens + self.condition_video_rows

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        # tuples serialize to JSON lists; normalize so a state.json round trip still compares
        # equal against a freshly built request on resume
        result["reference_images"] = list(self.reference_images)
        result["reference_audios"] = list(self.reference_audios)
        result.update(
            duration_seconds=self.duration_seconds,
            video_latent_frames=self.video_latent_frames,
            audio_latent_frames=self.audio_latent_frames,
            video_tokens=self.video_tokens,
            audio_tokens=self.audio_tokens,
            condition_video_rows=self.condition_video_rows,
            denoise_steps=self.denoise_steps,
            packed_tokens=self.packed_tokens,
        )
        return result

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.as_dict(), ensure_ascii=False, indent=2) + "\n")
        return destination
