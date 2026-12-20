import numpy as np
from src.dialogue import windows
from src.maps import signature, project


def test_windows_boundary_and_gaps():
    result = windows([(1, 19_000_000, 21_000_000, "<i>Hello</i>"),
                      (2, 22_000_000, 23_000_000, "world"),
                      (3, 69_000_000, 71_000_000, "again")])
    assert [w["start"] for w in result] == [20, 60]
    assert result[0]["text"] == "Hello world"
    assert result[0]["cues"] == [1, 2]
    assert result[0]["anchor"] == 20


def test_signature_invariant_to_splitting_and_uniform_stretch():
    x = np.eye(2)
    a = signature(x, np.array([0, 3]), np.array([3, 4]), 2)
    b = signature(x[[0, 0, 1]], np.array([0, 2, 6]), np.array([2, 6, 8]), 2)
    np.testing.assert_allclose(a, [[1, .5], [.5, .5]])
    np.testing.assert_allclose(a, b)


def test_projection_keeps_high_dimensional_neighbors():
    x = np.random.default_rng(0).normal(size=(30, 12))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    result = project(x, [{} for _ in x], "example", 3)
    assert 0 <= result["recall"] <= 1
    for i, row in enumerate(result["rows"]):
        assert len(row["xyz"]) == 3
        assert [j for j, _ in row["hits"]] == np.argsort(-(x @ x[i]))[1:11].tolist()
        assert len(row["tsne"]) == 3
        same = [j for j in np.argsort(-(x @ x[i])) if j != i and
                result["rows"][j]["group"] == row["group"]]
        assert [j for j, _ in row["local"]] == same[:10]
    assert 0 <= result["tsneRecall"] <= 1


def test_fusion_uses_duration_and_equal_cosine_weights():
    from src.maps import fuse
    x = np.eye(2)
    windows = [dict(start=0, end=4), dict(start=4, end=6)]
    v, joint = fuse(x, np.array([0,3]), np.array([3,6]), windows, x)
    np.testing.assert_allclose(v[0], np.array([3,1])/np.sqrt(10))
    np.testing.assert_allclose(joint @ joint.T, (v @ v.T + x @ x.T)/2, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(joint,axis=1),1,atol=1e-6)
