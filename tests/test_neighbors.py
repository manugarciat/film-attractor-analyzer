import numpy as np
import pytest

from src.neighbors import nearest


def test_neighbors():
    x = np.array([[1., 0], [0, 1], [1, 0], [-1, 0]])
    assert next(nearest(x)) == [(2, 1.), (1, 0.), (3, -1.)]
    assert list(nearest(x[:1])) == [[]]
    many = np.ones((260, 1))
    assert list(nearest(many, 2))[256] == [(0, 1.), (1, 1.)]


@pytest.mark.parametrize("value", [0., 2., np.nan, np.inf])
def test_bad_vector(value):
    with pytest.raises(ValueError):
        list(nearest(np.array([[value]])))
