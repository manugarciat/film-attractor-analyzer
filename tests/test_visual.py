import cv2 as cv
import numpy as np
import polars as pl
import pytest
from src.visual import extract, aggregate


def test_short_shots_and_cuts(tmp_path):
    video = tmp_path / "cuts.avi"
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"MJPG"), 10, (64, 32))
    assert writer.isOpened()
    for i in range(10):
        writer.write(np.full((32,64,3), 255 if 1 <= i < 5 else 0, np.uint8))
    writer.release()
    cuts = pl.DataFrame(dict(shot_number=[0,1,2], start_time=[0.,.1,.5], end_time=[.1,.5,1.]))
    s = extract(video, cuts, width=64)
    assert s.filter(pl.col("on_grid"))["frame"].to_list() == [0,5]
    assert s["frame"].to_list() == [0,4,5,9]
    assert s["avg_motion"].to_list() == [None,0.,None,0.]
    d = aggregate(s,cuts)
    assert d["motion_pairs"].to_list() == [0,1,1]
    assert d["avg_motion"][0] is None
    assert d["avg_hue"].null_count() == 3
    assert d["edge_x"].null_count() == 3
    assert d["entropy_L_bits"].sum() == 0
    assert d["avg_L"][1] == pytest.approx(100)
    with pytest.raises(ValueError):
        extract(video, cuts.head(2))
