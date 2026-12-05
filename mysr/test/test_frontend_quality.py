"""Regressions for data identity, complete outputs and CSV recovery."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import sympy

from mysr import MySRRegressor
from mysr.export_numpy import sympy2numpy


def _fit_frontend(tmp_path, X, y, **kwargs):
    model = MySRRegressor(
        output_directory=str(tmp_path),
        run_id="probe",
        progress=False,
        verbosity=0,
        parallelism="serial",
        populations=1,
    )
    with patch.object(model, "_run") as search, patch.object(model, "_checkpoint"):
        model.fit(X, y, **kwargs)
    return model, search.call_args


@pytest.mark.parametrize("target_column", [False, True])
@pytest.mark.parametrize("weight_column", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_single_output_weights_normalize_with_target(
    tmp_path,
    target_column,
    weight_column,
    dtype,
):
    X = np.arange(24, dtype=dtype).reshape(12, 2)
    y = X[:, 0].copy()
    weights = np.linspace(0, 2, len(y), dtype=dtype)
    target = y[:, None] if target_column else y
    supplied_weights = weights[:, None] if weight_column else weights
    _, search = _fit_frontend(tmp_path, X, target, weights=supplied_weights)
    np.testing.assert_array_equal(search.args[1], y)
    np.testing.assert_array_equal(search.kwargs["weights"], weights)
    assert search.kwargs["weights"].shape == search.args[1].shape == (len(y),)
    assert target.shape == ((len(y), 1) if target_column else (len(y),))
    assert supplied_weights.shape == ((len(y), 1) if weight_column else (len(y),))


def test_multioutput_weights_keep_output_identity(tmp_path):
    X = np.arange(24.0).reshape(12, 2)
    target = np.column_stack([X[:, 0], -X[:, 1]])
    weights = np.column_stack([np.arange(12.0), np.arange(12.0)[::-1]])
    model, search = _fit_frontend(tmp_path, X, target, weights=weights)
    assert model.nout_ == 2
    np.testing.assert_array_equal(search.args[1], target)
    np.testing.assert_array_equal(search.kwargs["weights"], weights)


@pytest.mark.parametrize("weights", [np.ones((12, 2)), np.ones((12, 1, 1))])
def test_incompatible_weights_fail_before_search(tmp_path, weights):
    X = np.arange(24.0).reshape(12, 2)
    with pytest.raises(ValueError, match="weights|dim"):
        _fit_frontend(tmp_path, X, X[:, 0], weights=weights)


@pytest.mark.parametrize("weights", [np.zeros(12), -np.ones(12), np.full(12, np.nan)])
def test_invalid_weight_values_fail_before_search(tmp_path, weights):
    X = np.arange(24.0).reshape(12, 2)
    with pytest.raises(ValueError, match="weights|NaN"):
        _fit_frontend(tmp_path, X, X[:, 0], weights=weights)


def test_numpy_variable_names_and_dataframe_input_are_preserved(tmp_path):
    X = np.arange(24.0).reshape(12, 2)
    names = np.array(["left side", "right"])
    with pytest.warns(UserWarning, match="Spaces"):
        model, _ = _fit_frontend(tmp_path, X, X[:, 0], variable_names=names)
    np.testing.assert_array_equal(names, ["left side", "right"])
    np.testing.assert_array_equal(model.feature_names_in_, ["left_side", "right"])
    frame = pd.DataFrame(X, columns=names)
    before = frame.copy(deep=True)
    with pytest.warns(UserWarning, match="Spaces"):
        model, _ = _fit_frontend(tmp_path, frame, X[:, 0])
    pd.testing.assert_frame_equal(frame, before)
    np.testing.assert_array_equal(model.feature_names_in_, ["left_side", "right"])


def test_numpy_names_are_ignored_for_named_dataframe(tmp_path):
    frame = pd.DataFrame(np.arange(24.0).reshape(12, 2), columns=["left", "right"])
    with pytest.warns(UserWarning, match="reset to `None`"):
        model, _ = _fit_frontend(
            tmp_path,
            frame,
            frame["left"],
            variable_names=np.array(["other", "names"]),
        )
    np.testing.assert_array_equal(model.feature_names_in_, frame.columns)


@pytest.mark.parametrize("names", [["a", "a"], ["a b", "a_b"]])
@pytest.mark.parametrize("as_dataframe", [False, True])
def test_duplicate_normalized_feature_names_fail_without_mutating_input(
    tmp_path,
    names,
    as_dataframe,
):
    X = np.arange(24.0).reshape(12, 2)
    frame = pd.DataFrame(X, columns=names)
    before = frame.copy(deep=True)
    with pytest.raises(ValueError, match="unique"):
        if as_dataframe:
            _fit_frontend(tmp_path, frame, X[:, 0])
        else:
            _fit_frontend(tmp_path, X, X[:, 0], variable_names=np.array(names))
    pd.testing.assert_frame_equal(frame, before)


def _write_frontier(directory, output=None, backup=False):
    filename = "hall_of_fame" + (f"_output{output}" if output is not None else "")
    path = directory / (filename + ".csv" + (".bak" if backup else ""))
    feature = "x1" if output == 2 else "x0"
    pd.DataFrame({"Complexity": [1], "Loss": [0.1], "Equation": [feature]}).to_csv(
        path,
        index=False,
    )


@pytest.mark.parametrize("backups", [(False, False), (True, True), (False, True)])
def test_multioutput_csv_recovery_restores_all_outputs(tmp_path, backups):
    for i, backup in enumerate(backups, 1):
        _write_frontier(tmp_path, i, backup)
    model = MySRRegressor.from_file(
        run_directory=tmp_path,
        binary_operators=["+"],
        n_features_in=2,
        nout=2,
    )
    X = np.arange(24.0).reshape(12, 2)
    np.testing.assert_array_equal(model.predict(X, index=[0, 0]), X)


def test_single_output_csv_recovery_preserves_position_index(tmp_path):
    _write_frontier(tmp_path, backup=True)
    model = MySRRegressor.from_file(
        run_directory=tmp_path,
        binary_operators=["+"],
        n_features_in=2,
    )
    X = np.arange(24.0).reshape(12, 2)
    np.testing.assert_array_equal(model.predict(X, index=-1), X[:, 0])


def test_multioutput_csv_recovery_requires_every_frontier(tmp_path):
    _write_frontier(tmp_path, 1)
    with pytest.raises(FileNotFoundError, match="hall_of_fame_output2"):
        MySRRegressor.from_file(
            run_directory=tmp_path,
            binary_operators=["+"],
            n_features_in=2,
            nout=2,
        )


@pytest.mark.parametrize("nout", [0, -1, True, 2.5])
def test_csv_recovery_rejects_invalid_output_count(tmp_path, nout):
    with pytest.raises(ValueError, match="nout"):
        MySRRegressor.from_file(
            run_directory=tmp_path,
            binary_operators=["+"],
            n_features_in=2,
            nout=nout,
        )


def _indexed_model(multioutput=True):
    model = MySRRegressor()
    model.nout_ = 2 if multioutput else 1
    model.selection_mask_ = None
    model.feature_names_in_ = np.array(["x0", "x1"])
    model.n_features_in_ = 2
    frames = [
        pd.DataFrame(
            {
                "equation": [f"x{i}"],
                "loss": [0.1],
                "complexity": [1],
                "score": [1.0],
                "lambda_format": [
                    sympy2numpy(sympy.Symbol(f"x{i}"), sympy.symbols("x0 x1"))
                ],
            },
            index=[7],
        )
        for i in range(model.nout_)
    ]
    model.equations_ = frames if multioutput else frames[0]
    return model


@pytest.mark.parametrize("index", [[], [0], [0, 0, 0]])
def test_multioutput_index_cannot_drop_or_ignore_outputs(index):
    model = _indexed_model()
    with pytest.raises(ValueError, match="one row index per output"):
        model.predict(np.ones((4, 2)), index=index)


@pytest.mark.parametrize("index", [0, (0, 0), [0, True], [0.0, 0]])
def test_multioutput_index_requires_integer_list(index):
    with pytest.raises(TypeError, match="index|integer"):
        _indexed_model().get_best(index=index)


@pytest.mark.parametrize("index", [[0], True, 0.5])
def test_single_output_index_requires_one_integer(index):
    with pytest.raises(TypeError, match="integer"):
        _indexed_model(False).get_best(index=index)


def test_multioutput_index_keeps_positional_and_negative_index_semantics():
    model = _indexed_model()
    X = np.arange(24.0).reshape(12, 2)
    np.testing.assert_array_equal(model.predict(X, index=[np.int64(0), -1]), X)
    assert [row.name for row in model.get_best(index=[0, -1])] == [7, 7]


@pytest.mark.parametrize("multioutput", [False, True])
@pytest.mark.parametrize("index", [None, 0])
def test_empty_frontier_reports_unavailable_model_and_preserves_evidence(
    multioutput, index
):
    model = _indexed_model(multioutput)
    if multioutput:
        model.equations_[1] = model.equations_[1].iloc[:0]
        empty = model.equations_[1]
    else:
        model.equations_ = model.equations_.iloc[:0]
        empty = model.equations_
    before = empty.copy(deep=True)
    with pytest.raises(ValueError, match="No equations.*search budget"):
        model.get_best(index=index)
    pd.testing.assert_frame_equal(empty, before)


def test_duplicate_prediction_names_fail_without_mutating_input():
    frame = pd.DataFrame(np.ones((4, 2)), columns=["a b", "a_b"])
    before = frame.copy(deep=True)
    with pytest.raises(ValueError, match="unique"):
        _indexed_model(False).predict(frame)
    pd.testing.assert_frame_equal(frame, before)
