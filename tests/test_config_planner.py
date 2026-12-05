from h3stream.config import H3Request, align_frames, frames_for_seconds
from h3stream.planner import build_plan


def test_five_second_geometry():
    request = H3Request(prompt="test")
    assert request.frames == 124
    assert request.duration_seconds == 124 / 24
    assert request.video_latent_frames == 37
    assert request.video_tokens == 5328
    assert request.audio_latent_frames == 207
    assert request.audio_tokens == 414
    assert request.denoise_steps == 16
    assert request.packed_tokens == 5998


def test_frame_alignment():
    assert align_frames(120) == 124
    assert frames_for_seconds(5) == 124
    assert frames_for_seconds(0.2) == 5


def test_five_frame_audio_preview_geometry():
    request = H3Request.from_seconds("test", seconds=0.2, decode_audio=True, steps=16, seed=42)
    assert request.frames == 5
    assert request.duration_seconds == 5 / 24
    assert request.video_latent_frames == 2
    assert request.audio_latent_frames == 8
    assert request.video_tokens == 288
    assert request.audio_tokens == 16
    assert request.denoise_steps == 16


def test_plan_has_wide_uncertainty():
    report = build_plan(H3Request(prompt="test"))
    assert report.estimated_hours[0] < report.estimated_hours[1]
    assert report.recommended_free_bytes > report.model_bytes
    assert report.estimated_process_peak_bytes[1] <= 13 * 1024**3


def test_reference_images_validation_and_rows():
    import pytest

    from h3stream.config import H3Request

    plain = H3Request(prompt="x")
    assert plain.reference_images == ()
    assert plain.condition_video_rows == 0  # references add no packed rows

    refs = H3Request(prompt="x", reference_images=("a.png", "b.png"))
    assert refs.condition_video_rows == 0
    as_dict = refs.as_dict()
    assert as_dict["reference_images"] == ["a.png", "b.png"]  # JSON-round-trip safe

    with pytest.raises(ValueError):
        H3Request(prompt="x", first_frame="a.png", reference_audios=("c.wav",))
    auds = H3Request(prompt="x", reference_audios=("a.wav", "b.wav"))
    assert auds.as_dict()["reference_audios"] == ["a.wav", "b.wav"]
    with pytest.raises(ValueError):
        H3Request(prompt="x", first_frame="a.png", reference_images=("b.png",))
    with pytest.raises(ValueError):
        H3Request(prompt="x", reference_images=["a.png"])  # must be a tuple of strings
