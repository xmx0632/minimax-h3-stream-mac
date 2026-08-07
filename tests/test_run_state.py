import json

import pytest

from h3stream.run_state import RunState, load_state, save_state


def test_atomic_roundtrip(tmp_path):
    state = RunState("demo", total_steps=16)
    state.advance(phase="denoise", completed_step=1)
    path = save_state(tmp_path / "state.json", state)
    loaded = load_state(path)
    assert loaded.run_id == "demo"
    assert loaded.completed_step == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_progress_cannot_move_backwards():
    state = RunState("demo", phase="denoise", completed_step=3, total_steps=16)
    with pytest.raises(ValueError):
        state.advance(completed_step=2)

