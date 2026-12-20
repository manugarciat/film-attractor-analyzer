import numpy as np
import pytest
from src.atlas import compare


def test_cross_film_hits():
    x = np.array([[1.,0], [0,1], [0,1], [1,0], [-1,0]])
    films = np.array([0,0,1,1,2])
    labels, distances, hits = compare(x, films, 2)
    assert labels[0] == labels[3]
    assert distances[1] == distances[2]
    assert hits[0] == [[3,1.], [2,0.], [4,-1.]]
    assert all(films[i] != films[j] for i, others in enumerate(hits) for j, _ in others)
    with pytest.raises(ValueError):
        compare(x*2, films, 2)
