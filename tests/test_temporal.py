import pytest

from src.temporal import windows


def shots():
    return [dict(segment_id=str(i), start_us=a*1000000, end_us=b*1000000, value=v)
            for i, (a,b,v) in enumerate([(0,1,0), (1,4,100), (4,5,0)])]


def test_shot_and_elapsed_weights():
    first, second = windows(shots(), "shots", 2, 1, ["value"])
    assert first["shot_mean_value"] == 50
    assert first["time_mean_value"] == 75
    assert second["start_us"] == 1000000


def test_exact_boundaries_and_incomplete_tail():
    a,b = windows(shots(), "seconds", 2, 2, ["value"])
    assert a["overlap_us"] == [1000000,1000000]
    assert b["shot_ids"] == ["1"]
    assert b["cuts_inside"] == 0
    assert b["time_mean_value"] == 100


def test_gaps_are_not_silently_filled():
    rows = shots()
    rows[1]["start_us"] += 1
    with pytest.raises(ValueError):
        list(windows(rows, "seconds", 2, 1, ["value"]))
