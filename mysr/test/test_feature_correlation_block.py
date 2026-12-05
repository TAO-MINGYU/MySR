"""Duplicate decisions, numerical fallback and wide feature-matrix behavior."""

import numpy as np
import pytest

import mysr.feat_engine as feat
from mysr.feat_engine import FEATLikeFeatureEngineer, _raw_generated_duplicate
from mysr.feature_engineering import FeatureNode


def _legacy(matrix, raw_count, threshold):
    correlation = np.corrcoef(matrix, rowvar=False)
    cross = np.abs(correlation[:raw_count, raw_count:])
    return bool(np.any(np.isfinite(cross) & (cross >= threshold)))


@pytest.mark.parametrize("width", [17, 64, 257])
@pytest.mark.parametrize("generated", [1, 3])
@pytest.mark.parametrize(
    "kind", ["independent", "duplicate", "raw_duplicate", "constant"]
)
def test_wide_duplicate_decision_matches_corrcoef(width, generated, kind):
    rng = np.random.default_rng(19651)
    raw = rng.normal(size=(128, width))
    extra = rng.normal(size=(128, generated))
    if kind == "duplicate":
        extra[:, 0] = -3 * raw[:, -1]
    elif kind == "raw_duplicate":
        raw[:, -1] = raw[:, 0]
    elif kind == "constant":
        raw[:, -1] = 2
    matrix = np.column_stack((raw, extra))
    original = matrix.tobytes()
    with np.errstate(all="ignore"):
        expected = _legacy(matrix, width, 0.9999)
        actual = _raw_generated_duplicate(matrix, width, 0.9999)
    assert actual == expected
    assert matrix.tobytes() == original


@pytest.mark.parametrize("threshold", [0.75, 0.99, 0.9999, 1.0])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_threshold_neighbors_use_original_operation(monkeypatch, threshold, direction):
    rng = np.random.default_rng(19652)
    raw = rng.normal(size=(128, 64))
    a = raw[:, 0] - raw[:, 0].mean()
    b = rng.normal(size=128)
    b -= b.mean()
    b -= a * np.dot(a, b) / np.dot(a, a)
    b *= np.linalg.norm(a) / np.linalg.norm(b)
    extra = a * threshold + b * np.sqrt(max(0, 1 - threshold**2))
    matrix = np.column_stack((raw, extra))
    boundary = abs(np.corrcoef(matrix, rowvar=False)[0, -1])
    value = (
        np.nextafter(boundary, 0 if direction < 0 else np.inf)
        if direction
        else boundary
    )
    expected = _legacy(matrix, 64, value)
    original = np.corrcoef
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0].shape)
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "corrcoef", counted)
    assert _raw_generated_duplicate(matrix, 64, value) == expected
    assert calls == [matrix.shape]


@pytest.mark.parametrize(
    "kind", ["tiny", "huge", "offset", "constant", "few_rows", "small"]
)
def test_ill_conditioned_or_small_inputs_use_original_operation(monkeypatch, kind):
    rng = np.random.default_rng(19653)
    rows = 2 if kind == "few_rows" else 64
    width = 16 if kind == "small" else 64
    matrix = rng.normal(size=(rows, width + 2))
    if kind == "tiny":
        matrix *= 1e-300
    elif kind == "huge":
        matrix *= 1e300
    elif kind == "offset":
        matrix += 1e10
    elif kind == "constant":
        matrix[:, 0] = 1
    original = np.corrcoef
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0].shape)
        return original(*args, **kwargs)

    with np.errstate(all="ignore"):
        expected = _legacy(matrix, width, 0.9999)
        monkeypatch.setattr(np, "corrcoef", counted)
        assert _raw_generated_duplicate(matrix, width, 0.9999) == expected
    assert calls == [matrix.shape]


@pytest.mark.parametrize("duplicate", [False, True])
def test_stable_wide_inputs_do_not_compute_full_correlation(monkeypatch, duplicate):
    rng = np.random.default_rng(19654)
    raw = rng.normal(size=(128, 64))
    extra = raw[:, [0]] * -3 if duplicate else rng.normal(size=(128, 1))
    matrix = np.column_stack((raw, extra))

    def forbidden(*args, **kwargs):
        raise AssertionError("Unused raw/raw correlations must not be computed")

    monkeypatch.setattr(np, "corrcoef", forbidden)
    assert _raw_generated_duplicate(matrix, 64, 0.9999) is duplicate


@pytest.mark.parametrize(
    "kind", ["raw_duplicate", "generated_duplicate", "raw_generated", "no_raw"]
)
def test_feature_matrix_keeps_each_duplicate_policy(monkeypatch, kind):
    rng = np.random.default_rng(19655)
    values = rng.uniform(-1, 1, size=(128, 64))
    values[:, -1] = values[:, 0]
    x = FeatureNode.variable(2)
    square = FeatureNode("square", (x,))
    nodes = (square,)
    if kind == "generated_duplicate":
        nodes = (square, FeatureNode("mul", (x, x)))
    elif kind in ("raw_generated", "no_raw"):
        nodes = (FeatureNode("mul", (FeatureNode.constant(2), x)),)
    engine = FEATLikeFeatureEngineer()
    if kind == "no_raw":

        def forbidden(*args, **kwargs):
            raise AssertionError("No raw/generated comparison without raw columns")

        monkeypatch.setattr(feat, "_raw_generated_duplicate", forbidden)
    matrix = engine._feature_matrix(nodes, values, include_raw=kind != "no_raw")
    if kind in ("generated_duplicate", "raw_generated"):
        assert matrix is None
    elif kind == "no_raw":
        assert np.array_equal(matrix, (2 * values[:, 2])[:, None])
    else:
        assert np.array_equal(matrix, np.column_stack((values, values[:, 2] ** 2)))
