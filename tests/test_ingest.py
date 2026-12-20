from pathlib import Path

import polars as pl
import pytest

from src.ingest import slug, load_subtitles
from src.maps import recover_small_groups
from src.native_inputs import inputs


def test_assembly_keeps_density_clusters_and_requires_reciprocity():
    rows = [dict(density=-1, hits=[(j,.8) for j in range(4) if j!=i]) for i in range(4)]
    rows.extend([dict(density=0, hits=[]), dict(density=-1, hits=[(0,.9),(1,.8)])])
    recover_small_groups(rows)
    assert [r["extended"] for r in rows] == [1,1,1,1,0,-1]
    assert [r["density"] for r in rows] == [-1,-1,-1,-1,0,-1]


def test_native_anchor_uses_incoming_shot():
    shots = pl.DataFrame(dict(start_time=[0,1],end_time=[1,2],shot_number=[4,5],keyframe_path=["x","y"]))
    row = dict(start=0,anchor=1,text="hey")
    assert inputs(shots,[row]) == [dict(shot=5,start=0,path="y",text="hey")]
    with pytest.raises(ValueError):
        inputs(shots,[dict(row,anchor=2)])


def test_import_names_and_encoding(tmp_path):
    assert slug("Una película ... 2026") == "una_pelicula_2026"
    for invalid in ("../", "con", "film_v2"):
        with pytest.raises(ValueError):
            slug(invalid)
    path = tmp_path / "example.srt"
    path.write_bytes("película".encode("cp1252"))
    assert load_subtitles(path) == "película"
