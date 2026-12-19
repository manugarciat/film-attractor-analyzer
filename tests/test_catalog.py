import duckdb
import polars as pl
import pytest

from src.catalog import register, rebuild


def test_rebuild(tmp_path):
    (tmp_path / "proxy.mp4").write_bytes(b"proxy")
    pl.DataFrame(dict(shot_number=[0, 1], start_time=[0., 1.],
                      end_time=[1., 2.])).write_parquet(tmp_path / "a.parquet")
    (tmp_path / "a.srt").write_text(
        "1\n00:00:00,400 --> 00:00:01,000\n¡Hola!\n\n"
        "2\n00:00:01,000 --> 00:00:01,500\nFin\n", encoding="cp1252")
    args = (tmp_path, "w", "Title", "edition", "proxy.mp4")
    key = register(*args, "a.parquet")
    assert register(*args, "a.parquet") == key
    register(*args, "a.srt", language="es", encoding="cp1252")
    register(*args, "a.srt", language="es", encoding="cp1252", offset_us=100000)
    rebuild(tmp_path)
    dbpath = tmp_path / "catalog.duckdb"
    dbpath.unlink()
    (tmp_path / "a.parquet").unlink()
    (tmp_path / "a.srt").unlink()
    rebuild(tmp_path)
    with duckdb.connect(str(dbpath), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone() == (3,)
        assert db.execute("""SELECT shot_number, overlap_us FROM shot_subtitles
            WHERE body='¡Hola!' ORDER BY 1,2""").fetchall() == [
                (0, 500000), (0, 600000), (1, 100000)]
    before = dbpath.read_bytes()
    (tmp_path / "runs" / key / "metrics.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed snapshot"):
        rebuild(tmp_path)
    assert dbpath.read_bytes() == before


def test_invalid_inputs(tmp_path):
    (tmp_path / "a.srt").write_text("1\n00:00:01,000 --> 00:00:00,000\nX")
    (tmp_path / "proxy").touch()
    with pytest.raises(ValueError, match="Invalid cue"):
        register(tmp_path, "w", "T", "e", "proxy", "a.srt", language="es")
    with pytest.raises(ValueError, match="outside"):
        register(tmp_path, "w", "T", "e", "../proxy", "a.srt", language="es")
    with pytest.raises(ValueError, match="No manifests"):
        rebuild(tmp_path)
