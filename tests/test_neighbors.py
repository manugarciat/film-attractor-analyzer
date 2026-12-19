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


def test_matrix_round_trip(tmp_path):
    import json
    from src.neighbors import publish_matrix

    path = tmp_path / "example.bin"
    x = np.array([[1., 0], [0, 1], [-1, 0]])
    publish_matrix(path, [10, 30, 20], x, dict(model="test", sha256="abc"))
    raw = path.read_bytes()
    end = 4 + int.from_bytes(raw[:4], "little")
    assert end % 4 == 0
    assert json.loads(raw[4:end])["ids"] == [10, 30, 20]
    np.testing.assert_allclose(np.frombuffer(raw[end:], "<f4").reshape(3, 3), x @ x.T)
