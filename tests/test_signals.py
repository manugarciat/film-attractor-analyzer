import cv2
import numpy as np
import pytest

from src.signals import extract


def test_signal_clock_and_previous_frame(tmp_path):
    path = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 32))
    assert writer.isOpened()
    for i in range(12):
        writer.write(np.full((32, 64, 3), 10*i, dtype=np.uint8))
    writer.release()
    df = extract(path, hz=2, width=32)
    assert df["frame"].to_list() == [0, 5, 10]
    assert df["time_us"].to_list() == [0, 500000, 1000000]
    assert df["prev_frame_mae"][0] is None
    assert df["prev_frame_mae"][1] == pytest.approx(10, abs=2)
    assert df["L"].is_sorted()
    with pytest.raises(ValueError):
        extract(path, hz=11)
