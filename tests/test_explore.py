import numpy as np
import pytest
from src.explore import geometry, summary
from src.jepa_publish import bars


def test_representative_and_projection():
    points=np.array([[0,0],[1,0],[1,1],[0,1]],dtype=float)
    result=geometry(points,bars(points))
    cycle=result["cycles"][0]
    assert sorted(cycle)==list(range(4))
    assert np.allclose(np.linalg.norm(points[cycle]-points[np.roll(cycle,1)],axis=1),1)
    assert result["variance"]==pytest.approx(1)


def test_summary_weights_time_without_renormalizing():
    x=np.eye(2)
    assert summary(x,np.array([0,1]),np.array([1,4]),2)==[.5,.5,.5,1.]
    with pytest.raises(ValueError):
        summary(x,np.array([0,2]),np.array([1,4]),2)


def test_scales_include_last_shot_and_global():
    from src.explore import scales
    x = np.random.default_rng(13).normal(size=(101, 5))
    profiles = scales(x)
    assert [p["width"] for p in profiles] == [24, 96, 101]
    for p in profiles:
        assert p["windows"][-1]["start"] + p["width"] == len(x)
    w, = profiles[-1]["windows"]
    assert w["geometry"]["count"] == len(bars(x))
    assert np.allclose(w["bars"], bars(x)[:12])
