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

def test_signal_export(tmp_path):
    from src.publish_signals import publish
    meta = dict(method="visual-v2", video_sha256="x", fps=24, width=160, hz=2)
    s, m = tmp_path / "signal.parquet", tmp_path / "test.parquet"
    pl.DataFrame([dict(meta, shot_number=0, time_us=0, on_grid=True, avg_L=10,
                       edge_density=0, avg_motion=None, chroma_lab=1, entropy_L_bits=1)]).write_parquet(s)
    pl.DataFrame([dict(meta, shot_number=0, start_time=0., end_time=1.)]).write_parquet(m)
    assert pl.read_json(publish(s, m))["avg_L"][0] == 10
    pl.DataFrame([dict(meta, shot_number=0, start_time=.5, end_time=1.)]).write_parquet(m)
    with pytest.raises(ValueError, match="timing"):
        publish(s, m)


def test_sequence_ntsc_audio_grid(tmp_path):
    from src.sequence import analyze
    from src.publish_signals import publish
    video = tmp_path / "sample.avi"
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"MJPG"), 23.976, (64, 32))
    assert writer.isOpened()
    for i in range(24):
        writer.write(np.full((32, 64, 3), i*10, np.uint8))
    writer.release()
    signals, film, audio = [tmp_path / (s+".parquet") for s in ("signals","film","audio")]
    analyze(video, [(0, .2), (.2, 1.001)], signals, film)
    shots = pl.read_parquet(film)
    assert all(len(colors) == 5 for colors in shots["color_palette"])
    assert cv.imread(shots["keyframe_path"][0]).mean() == pytest.approx(20, abs=2)
    pl.DataFrame(dict(time_us=[0,500000], audio_rms=[.1,.2], method="audio-v1",
                      video_sha256=shots["video_sha256"][0], audio_peak=1., audio_dbfs=0.,
                      centroid_hz=100., spectral_flux=0.)).write_parquet(audio)
    result = pl.read_json(publish(signals, film, audio))
    assert result["audio_rms"].to_list() == [.1, None, .2]
    assert result["time_us"][-1] == pytest.approx(500500, abs=2)
