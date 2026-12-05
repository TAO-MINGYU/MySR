"""Public prediction contracts shared by the optimized unlabeled path."""

import warnings
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import sympy

from mysr import MySRRegressor
from mysr.export_numpy import sympy2numpy


def _model(selected=False):
    model = MySRRegressor(model_selection="accuracy")
    names = ["a", "c"] if selected else ["a", "b", "c"]
    symbols = list(sympy.symbols(" ".join(names), seq=True))
    model.feature_names_in_ = np.array(names)
    model.n_features_in_ = len(names)
    model.selection_mask_ = np.array([True, False, True]) if selected else None
    model.nout_ = 1
    model.equations_ = pd.DataFrame(
        {
            "complexity": [3],
            "loss": [0.1],
            "equation": [str(symbols[0] + 2 * symbols[1])],
            "lambda_format": [sympy2numpy(symbols[0] + 2 * symbols[1], symbols)],
        }
    )
    return model


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.int64, np.bool_, object, np.complex128]
)
@pytest.mark.parametrize("selected", [False, True])
def test_unlabeled_prediction_preserves_numeric_contract(dtype, selected):
    X = np.arange(24).reshape(8, 3).astype(dtype)
    model = _model(selected)
    names = model.feature_names_in_.copy()
    before = X.copy()
    expected = X[:, 0] + 2 * X[:, 2 if selected else 1]
    if dtype is object:
        expected = expected.astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            np.testing.assert_allclose(model.predict(X), expected, rtol=2e-7, atol=2e-7)
    assert not caught
    np.testing.assert_array_equal(model.feature_names_in_, names)
    np.testing.assert_array_equal(X, before)


@pytest.mark.parametrize(
    "layout", ["F", "negative-stride", "slice", "read-only", "list"]
)
def test_unlabeled_prediction_accepts_existing_array_layouts(layout):
    X = np.arange(24.0).reshape(8, 3)
    if layout == "F":
        X = X.copy(order="F")
    elif layout == "negative-stride":
        X = X[::-1, ::-1]
    elif layout == "slice":
        X = np.vstack([X, X])[::2]
    elif layout == "read-only":
        X.setflags(write=False)
    expected = X[:, 0] + 2 * X[:, 1]
    np.testing.assert_array_equal(
        _model().predict(X.tolist() if layout == "list" else X), expected
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_unselected_nonfinite_columns_still_fail_validation(bad):
    X = np.ones((8, 3))
    X[0, 1] = bad
    with pytest.raises(ValueError):
        _model(selected=True).predict(X)


def test_already_selected_array_width_is_not_silently_reinterpreted():
    with pytest.raises(IndexError):
        _model(selected=True).predict(np.ones((8, 2)))


@pytest.mark.parametrize(
    "X",
    [
        np.ones(3),
        np.ones((2, 3, 1)),
        np.empty((0, 3)),
        np.empty((2, 0)),
        np.ones((2, 2)),
        np.ones((2, 4)),
    ],
)
def test_invalid_unlabeled_shapes_remain_invalid(X):
    with pytest.raises(ValueError):
        _model().predict(X)


class _MetadataFrame(pd.DataFrame):
    _metadata: ClassVar[list[str]] = ["scientific_metadata"]

    @property
    def _constructor(self):
        return _MetadataFrame


class _FixedFeatureReplay:
    def transform(self, X):
        return np.column_stack([X, X[:, 0] * X[:, 1]])


@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("afe", [False, True])
def test_rangeindex_prediction_never_renames_caller_dataframe(subclass, afe):
    values = np.arange(24.0).reshape(8, 3)
    frame = _MetadataFrame(values) if subclass else pd.DataFrame(values)
    metadata = {"source": "caller"}
    if subclass:
        frame.scientific_metadata = metadata
    before = frame.copy(deep=True)
    model = _model()
    if afe:
        model.auto_feature_engineering = True
        model.feature_engineer_ = _FixedFeatureReplay()
        model.raw_feature_names_in_ = np.array(["a", "b", "c"])
        model.augmented_feature_names_ = np.array(["a", "b", "c", "d"])
        model.selection_mask_ = np.array([True, True, True, False])
    for _ in range(2):
        np.testing.assert_array_equal(
            model.predict(frame), values[:, 0] + 2 * values[:, 1]
        )
        pd.testing.assert_frame_equal(frame, before)
        if subclass:
            assert frame.scientific_metadata is metadata


def test_named_dataframe_selection_and_reordering_keep_existing_meaning():
    values = np.arange(24.0).reshape(8, 3)
    frame = pd.DataFrame(values, columns=["a", "b", "c"])
    before = frame.copy(deep=True)
    model = _model(selected=True)
    for X in (frame[["c", "b", "a"]], frame[["c", "a"]]):
        np.testing.assert_array_equal(model.predict(X), values[:, 0] + 2 * values[:, 2])
    pd.testing.assert_frame_equal(frame, before)


def test_live_frontier_selection_is_not_cached():
    model = _model()
    a, b, c = sympy.symbols("a b c")
    first = model.equations_.iloc[0].copy()
    alternative = first.copy()
    alternative["loss"] = 0.2
    alternative["lambda_format"] = sympy2numpy(c, [a, b, c])
    model.equations_ = pd.DataFrame([first, alternative], index=[7, 11])
    X = np.arange(24.0).reshape(8, 3)
    np.testing.assert_array_equal(model.predict(X), X[:, 0] + 2 * X[:, 1])
    model.equations_.loc[11, "loss"] = 0.01
    np.testing.assert_array_equal(model.predict(X), X[:, 2])
