import numpy as np
import pytest
from src.jepa_contexts import window
from src.jepa_publish import bars, longest, profile


def test_samples_at_bin_centers():
    assert window(0,.1,10,24)==list(range(3,96,6))
    assert window(9,10,10,24)==list(range(147,240,6))


def test_h1_geometry_is_order_independent():
    square=np.array([[0.,0],[1,0],[1,1],[0,1]])
    assert longest(bars(square))==pytest.approx(np.sqrt(2)-1)
    assert bars(square)==bars(square[::-1])
    assert longest(bars(square[:3]))==0
    with pytest.raises(ValueError):
        profile(square)
