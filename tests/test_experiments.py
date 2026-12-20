import numpy as np
import pytest

from src.experiments import experiment
from src.render_montage import cuts


def test_temporal_control_reproducible_and_order_sensitive():
    x = np.random.default_rng(8).normal(size=(38,6))
    anchors = np.arange(30)
    a = experiment(x,anchors,4,repeats=3)
    assert a["dimensions"] == 18
    assert len(a["control"]) == 3
    assert a["control"] == experiment(x,anchors,4,repeats=3)["control"]
    assert experiment(x,anchors,0)["control"] == []
    assert a["peak"] != experiment(np.random.default_rng(5).permutation(x),anchors,4,repeats=0)["peak"]


def test_validate_cut_boundaries():
    recipe = dict(version=1,clips=[dict(shot=7,start=1,end=1.5)])
    assert list(cuts(recipe,{7:(0,2)})) == [(1,.5)]
    with pytest.raises(ValueError):
        list(cuts(recipe,{7:(0,1.3)}))
