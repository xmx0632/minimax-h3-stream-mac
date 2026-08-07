from pathlib import Path

import pytest

from h3stream.config import H3Request
from h3stream.runner import (
    ExperimentalConsentError,
    ModelSetError,
    _build_schedulers,
    generate_experimental,
    verify_model_paths,
)


def test_generation_requires_explicit_consent(tmp_path: Path):
    with pytest.raises(ExperimentalConsentError):
        generate_experimental(
            H3Request(prompt="test"),
            model_dir=tmp_path,
            run_dir=tmp_path / "run",
            output_path=tmp_path / "out.mp4",
            accept_experimental=False,
        )


def test_missing_models_fail_before_runtime_imports(tmp_path: Path):
    with pytest.raises(ModelSetError, match="missing"):
        verify_model_paths(tmp_path, audio=False)


@pytest.mark.parametrize("steps", [1, 4, 16, 100])
def test_requested_steps_are_model_evaluations(steps: int):
    video, audio = _build_schedulers(steps)
    assert len(video.timesteps) == steps
    assert len(audio.timesteps) == steps
    assert len(video.sigmas) == steps + 1
