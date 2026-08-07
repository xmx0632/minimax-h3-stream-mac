"""Atomic, resumable run metadata. Latent payloads live beside this JSON."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any


VALID_PHASES = ("created", "text", "adaln", "denoise", "video_decode", "audio_decode", "complete", "failed")


@dataclass(slots=True)
class RunState:
    run_id: str
    phase: str = "created"
    completed_step: int = 0
    total_steps: int = 0
    request: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    last_error: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.phase not in VALID_PHASES:
            raise ValueError(f"unknown run phase: {self.phase}")
        if self.completed_step < 0 or self.total_steps < 0 or self.completed_step > self.total_steps:
            raise ValueError("invalid denoising progress")

    def advance(self, *, phase: str | None = None, completed_step: int | None = None) -> None:
        if phase is not None:
            if phase not in VALID_PHASES:
                raise ValueError(f"unknown run phase: {phase}")
            self.phase = phase
        if completed_step is not None:
            if completed_step < self.completed_step or completed_step > self.total_steps:
                raise ValueError("completed step cannot move backwards or exceed total")
            self.completed_step = completed_step
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_state(path: str | os.PathLike[str], state: RunState) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state.as_dict(), ensure_ascii=False, indent=2) + "\n"
    fd, temporary_name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return destination


def load_state(path: str | os.PathLike[str]) -> RunState:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("run state must be a JSON object")
    return RunState(**data)

