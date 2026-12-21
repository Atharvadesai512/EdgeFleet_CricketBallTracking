"""A video stream can end well before its reported container duration."""
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from umpire.ball_tracking import _retry_source_frame
from umpire.live import video_meta
from umpire.video_frames import clip_end_seconds, source_frame_count


def recording(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (96, 64))
    assert writer.isOpened()
    try:
        for i in range(frames):
            writer.write(np.full((64, 96, 3), i*8, np.uint8))
    finally:
        writer.release()


def test_count_matches_decoded_stream_and_invalidates_on_replacement(tmp_path):
    path = tmp_path / "short video.avi"
    recording(path, 20)
    # Simulate a duration-based OpenCV count. FFmpeg reads the real video.
    with patch("umpire.live._video_meta", return_value=dict(frames=29, fps=20., duration_s=1.45)):
        assert video_meta(path, verify=False)["frames"] == 29
        meta = video_meta(path)
        assert meta["reported_frames"] == 29
        assert meta["frames"] == 20
        assert meta["duration_s"] == 1.
        assert clip_end_seconds(meta, 1.45) == 1.
        assert clip_end_seconds(meta, .75) == .75
        with pytest.raises(ValueError, match="within the video"):
            clip_end_seconds(meta, 1.55)
        recording(path, 25)
        assert video_meta(path)["frames"] == 25


@pytest.mark.parametrize("code,errors,ending", [
    (1, b"", b"end"), (0, b"invalid NAL unit", b"end"), (0, b"", b"continue")
])
def test_partial_or_damaged_decode_cannot_establish_eof(tmp_path, code, errors, ending):
    path = tmp_path / "damaged.mp4"
    path.touch()
    with patch("umpire.video_frames.subprocess.run") as run:
        run.return_value = Mock(returncode=code, stderr=errors, stdout=b"frame=7\nprogress="+ending)
        assert source_frame_count(path) is None


def test_reopening_returns_the_requested_ordinal_and_respects_cancellation(tmp_path):
    path = tmp_path / "source.avi"
    recording(path, 16)
    cap = cv2.VideoCapture(str(path))
    try:
        stop = Event()
        image = _retry_source_frame(cap, path, 12, stop)
        assert image.mean() == pytest.approx(12*8, abs=2)
        assert cap.read()[1].mean() == pytest.approx(13*8, abs=2)
        stop.set()
        assert _retry_source_frame(cap, path, 3, stop) is None
    finally:
        cap.release()
