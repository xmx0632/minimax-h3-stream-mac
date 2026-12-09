"""Size the text-encoder token budget from what a request actually needs.

Every mode's text phase emits a countable number of text-encoder rows: the prompt's own
tokens, plus for each conditioning image a ``"<Picture j>: "`` label and a vision block, plus
for each reference audio an ``"<Audio j>: "`` label. ``--text-tokens`` used to be an integer
the caller had to guess (256 by default), so a long prompt stopped the run before the text
encoder even started.

``--text-tokens auto`` counts those rows first and sets the budget to the smallest multiple
of 64 that covers them, never below ``DEFAULT_TEXT_TOKENS`` and never above
``MAX_TEXT_TOKENS``. An explicit integer keeps its old meaning: a strict cap.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

from .config import DEFAULT_TEXT_TOKENS, MAX_TEXT_TOKENS, H3Request

AUTO_TEXT_TOKENS = "auto"
TEXT_TOKENS_STEP = 64
# The runner's budget check counts merged patches plus this overhead per image. The encoder
# emits merged patches flanked by a start and an end token, so one counted row is spare.
VISION_BLOCK_OVERHEAD = 3


class TextTokenBudgetError(ValueError):
    """No usable text-token budget can be derived for the request."""


def parse_text_tokens(value: str) -> int | str:
    """``argparse`` type for ``--text-tokens``: ``auto`` or an integer between 1 and the cap."""

    text = value.strip()
    if text.lower() == AUTO_TEXT_TOKENS:
        return AUTO_TEXT_TOKENS
    try:
        budget = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected '{AUTO_TEXT_TOKENS}' or an integer, got {value!r}") from exc
    if not 1 <= budget <= MAX_TEXT_TOKENS:
        raise argparse.ArgumentTypeError(
            f"an explicit text budget must be between 1 and {MAX_TEXT_TOKENS}, got {budget}"
        )
    return budget


@dataclass(frozen=True, slots=True)
class TextTokenNeed:
    """Text-encoder rows a request will emit, by source, plus the images' pixel sizes."""

    prompt: int
    vision_blocks: int
    labels: int
    image_sizes: tuple[tuple[int, int], ...] = ()  # (width, height) of each conditioning image as given

    @property
    def total(self) -> int:
        return self.prompt + self.vision_blocks + self.labels


def image_vision_tokens(image) -> int:
    """Rows one conditioning image occupies in the text phase.

    Mirrors the check in ``runner``: merged patches of the ``smart_resize`` target grid
    plus ``VISION_BLOCK_OVERHEAD``.
    """

    from .mlx_vision_stream import MERGE_SIZE, PATCH_SIZE, smart_resize

    cell = PATCH_SIZE * MERGE_SIZE
    height, width = smart_resize(image.height, image.width)
    return (height // cell) * (width // cell) + VISION_BLOCK_OVERHEAD


def largest_fitting_size(width: int, height: int, vision_tokens: int) -> tuple[int, int]:
    """Largest ``(width, height)`` on the vision grid that keeps the image's aspect ratio.

    The returned size needs at most ``vision_tokens`` rows by the runner's count. ``(0, 0)``
    means even one grid cell does not fit.
    """

    from .mlx_vision_stream import MERGE_SIZE, PATCH_SIZE

    grid = PATCH_SIZE * MERGE_SIZE
    cells = vision_tokens - VISION_BLOCK_OVERHEAD
    if cells < 1 or width < 1 or height < 1:
        return (0, 0)
    ratio = width / height
    rows = min(max(1, round(height / grid)), max(1, int(math.sqrt(cells / ratio))))
    while rows > 1 and rows * max(1, round(rows * ratio)) > cells:
        rows -= 1
    return (max(1, round(rows * ratio)) * grid, rows * grid)


def measure_text_tokens(tokenizer_json: str | Path, request: H3Request) -> TextTokenNeed:
    """Count the text-encoder rows ``request`` will emit, in the encoder's own token terms."""

    from .mlx_text_stream import tokenize_prompt

    images = (*request.keyframe_images, *request.reference_images)
    vision_blocks = 0
    image_sizes: list[tuple[int, int]] = []
    if images:
        from PIL import Image

        for image_path in images:
            with Image.open(image_path) as handle:
                vision_blocks += image_vision_tokens(handle)
                image_sizes.append(handle.size)
    labels = sum(len(tokenize_prompt(tokenizer_json, f"<Picture {index + 1}>: ")) for index in range(len(images)))
    labels += sum(
        len(tokenize_prompt(tokenizer_json, f"<Audio {index + 1}>: ")) for index in range(len(request.reference_audios))
    )
    return TextTokenNeed(
        prompt=len(tokenize_prompt(tokenizer_json, request.prompt)),
        vision_blocks=vision_blocks,
        labels=labels,
        image_sizes=tuple(image_sizes),
    )


def _room_advice(need: TextTokenNeed) -> str:
    """What to change when a request outgrows the cap: name the largest images that would fit."""

    count = len(need.image_sizes)
    if count == 0:
        return f"shorten the prompt by at least {need.total - MAX_TEXT_TOKENS} tokens"
    share = (MAX_TEXT_TOKENS - need.prompt - need.labels) // count
    subject = "this image" if count == 1 else f"these {count} images"
    if share < 1:
        return f"the prompt and labels alone leave no room for {subject}; shorten the prompt or drop references"
    sizes = ", ".join(
        f"image {index + 1} at most about {width}x{height}"
        for index, (width, height) in enumerate(largest_fitting_size(w, h, share) for w, h in need.image_sizes)
    )
    pronoun = "it" if count == 1 else "each"
    return (
        f"with this prompt {subject} fit{'s' if count == 1 else ''} only if {pronoun} takes at most {share} "
        f"text-encoder rows: {sizes} (same aspect ratios) or smaller, or use fewer of them"
    )


def fit_text_tokens_budget(need: TextTokenNeed) -> int:
    """Smallest multiple of ``TEXT_TOKENS_STEP`` that covers ``need``, inside the supported range."""

    if need.total > MAX_TEXT_TOKENS:
        raise TextTokenBudgetError(
            f"this request needs {need.total} text-encoder tokens (prompt {need.prompt} + vision blocks "
            f"{need.vision_blocks} + labels {need.labels}), above the {MAX_TEXT_TOKENS} the text path supports; "
            f"{_room_advice(need)}"
        )
    return max(DEFAULT_TEXT_TOKENS, math.ceil(need.total / TEXT_TOKENS_STEP) * TEXT_TOKENS_STEP)
