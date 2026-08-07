import json
import shutil
import subprocess

import numpy as np
import pytest

from minimax_h3_mlx.media import save_mp4


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg required")
def test_audio_mux_preserves_every_video_frame(tmp_path):
    video = np.zeros((5, 32, 32, 3), dtype=np.uint8)
    for index in range(5):
        video[index, :, :, 0] = index * 40
    # Deliberately shorter than 5/24 s, reproducing the H3 audio rounding case.
    audio = np.zeros((2, 6400), dtype=np.float32)
    output = tmp_path / "preview.mp4"
    save_mp4(output, video, 24, audio=audio, sample_rate=32000)
    probe = subprocess.run(
        [
            shutil.which("ffprobe"), "-v", "error", "-count_frames",
            "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
            "-of", "json", str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(probe.stdout)["streams"][0]["nb_read_frames"] == "5"
