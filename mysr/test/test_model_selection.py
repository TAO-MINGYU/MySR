"""Loss-constrained selection, ordinary modes and saved-estimator contracts."""

import pickle

import numpy as np
import pandas as pd
import pytest
import sympy
from sklearn.base import clone

from mysr import MySRRegressor
from mysr.export_numpy import sympy2numpy
from mysr.sr import idx_model_selection


def table():
    return pd.DataFrame(
        {"complexity": [1, 3, 7], "loss": [0.1, 1e-30, 1e-32],
         "score": [0., 30., .1]}, index=[10, 20, 30]
    )


def model(outputs=1):
    x = sympy.Symbol("x")
    expressions = [x, 2*x+1, 2*x+sympy.Float("1.0000000000000002")]
    frame = table()
    frame["equation"] = [str(expr) for expr in expressions]
    frame["sympy_format"] = expressions
    frame["lambda_format"] = [sympy2numpy(expr, [x]) for expr in expressions]
    estimator = MySRRegressor(model_selection="simplicity",
        model_selection_loss_tolerance=1e-20)
    estimator.feature_names_in_ = np.array(["x"])
    estimator.n_features_in_ = 1
    estimator.nout_ = outputs
    estimator.selection_mask_ = None
    estimator.equations_ = frame if outputs == 1 else [frame, frame.copy()]
    return estimator


def test_declared_loss_gap_avoids_roundoff_complexity():
    frame = table()
    before = frame.copy(deep=True)
    assert idx_model_selection(frame, "simplicity", loss_tolerance=1e-20) == 20
    assert idx_model_selection(frame, "simplicity") == 30
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("mode,expected", [("accuracy", 30), ("best", 30), ("score", 20)])
def test_existing_modes_ignore_unused_tolerance(mode, expected):
    assert idx_model_selection(table(), mode) == expected
    assert idx_model_selection(table(), mode, loss_tolerance=1e9) == expected


@pytest.mark.parametrize("score", [False, True])
@pytest.mark.parametrize("offset", [0., -12.])
def test_signed_loss_and_linear_scale_have_the_same_absolute_gap(score, offset):
    frame = pd.DataFrame({"complexity": [1, 3, 5], "loss": np.array([.8, .2, .1])+offset})
    if score:
        frame["score"] = [np.nan, np.inf, -np.inf]
    assert idx_model_selection(frame, "simplicity", loss_tolerance=.11) == 1


def test_exact_boundary_lower_loss_tie_and_nonconsecutive_labels():
    frame = pd.DataFrame({"complexity": [7, 3, 3, 5], "loss": [1., 3., 4., 2.]},
        index=[19, 4, 8, 6])
    for shuffled in (frame, frame.iloc[::-1]):
        assert idx_model_selection(shuffled, "simplicity", loss_tolerance=2.) == 4
    assert idx_model_selection(frame, "simplicity", loss_tolerance=np.nextafter(2., 0.)) == 6


def test_zero_loss_ties_choose_lowest_declared_complexity():
    frame = pd.DataFrame({"complexity": [5., 0., 3.], "loss": [0., 0., 0.]})
    assert idx_model_selection(frame, "simplicity") == 1


def test_opposite_extreme_signed_losses_do_not_overflow_into_eligibility():
    frame = pd.DataFrame({"complexity": [1., 5.], "loss": [1e308, -1e308]})
    with np.errstate(all="raise"):
        assert idx_model_selection(frame, "simplicity", loss_tolerance=1e308) == 1


def test_invalid_rows_are_not_selected_or_removed():
    frame = pd.DataFrame({"complexity": [1., np.nan, -1., 3., 7.],
        "loss": [-np.inf, 0., -.5, 2., np.nan]})
    before = frame.copy(deep=True)
    assert idx_model_selection(frame, "simplicity", loss_tolerance=100.) == 3
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("frame,pattern", [
    (pd.DataFrame({"loss": [1.]}), "requires loss and complexity"),
    (pd.DataFrame({"loss": [], "complexity": []}), "No equation"),
    (pd.DataFrame({"loss": [np.nan], "complexity": [1]}), "No equation"),
    (pd.DataFrame({"loss": [1.], "complexity": [np.inf]}), "No equation"),
    (pd.DataFrame({"loss": ["bad"], "complexity": [1]}), "numeric values"),
    (pd.DataFrame({"loss": [1., 2.], "complexity": [1, 2]}, index=[0, 0]), "unique"),
])
def test_unusable_frontiers_give_a_clear_error(frame, pattern):
    with pytest.raises(ValueError, match=pattern):
        idx_model_selection(frame, "simplicity")


@pytest.mark.parametrize("value", [True, np.bool_(False), None, "1e-5", 1j, []])
def test_nonreal_tolerance_is_rejected(value):
    with pytest.raises(TypeError, match="model_selection_loss_tolerance"):
        MySRRegressor(model_selection_loss_tolerance=value)
    with pytest.raises(TypeError, match="model_selection_loss_tolerance"):
        idx_model_selection(table(), "simplicity", loss_tolerance=value)


@pytest.mark.parametrize("value", [-1., np.inf, -np.inf, np.nan, 10**400])
def test_invalid_real_tolerance_is_rejected(value):
    with pytest.raises(ValueError, match="model_selection_loss_tolerance"):
        MySRRegressor(model_selection_loss_tolerance=value)


def test_changed_invalid_tolerance_fails_before_search_or_output(tmp_path, monkeypatch):
    estimator = MySRRegressor(output_directory=str(tmp_path / "unused"))
    estimator.set_params(model_selection_loss_tolerance=-1.)
    monkeypatch.setattr(estimator, "_run", lambda *a, **kw: pytest.fail("Invalid tolerance reached search"))
    with pytest.raises(ValueError, match="model_selection_loss_tolerance"):
        estimator.fit(np.arange(8.)[:, None], np.arange(8.))
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("value", [0, .25, np.float64(.125)])
def test_estimator_clone_and_pickle_keep_the_declared_parameter(value):
    estimator = MySRRegressor(model_selection="simplicity", model_selection_loss_tolerance=value)
    for copy in (clone(estimator), pickle.loads(pickle.dumps(estimator))):
        assert copy.model_selection == "simplicity"
        assert copy.get_params()["model_selection_loss_tolerance"] == value


def test_old_checkpoint_gets_zero_tolerance_without_changing_old_selection():
    estimator = model()
    estimator.model_selection = "best"
    state = estimator.__getstate__()
    state.pop("model_selection_loss_tolerance")
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert restored.get_params()["model_selection_loss_tolerance"] == 0.
    assert restored.get_best().name == estimator.get_best().name == 30


@pytest.mark.parametrize("outputs", [1, 2])
def test_prediction_exports_repr_and_explicit_indices_agree(outputs, tmp_path):
    frame = pd.DataFrame({"Complexity": [1, 3, 7],
        "Loss": [.1, 1e-30, 1e-32],
        "Equation": ["x", "2*x+1", "2*x+1.0000000000000002"]})
    filenames = (["hall_of_fame.csv"] if outputs == 1 else
        ["hall_of_fame_output1.csv", "hall_of_fame_output2.csv"])
    for filename in filenames:
        frame.to_csv(tmp_path / filename, index=False)
    estimator = MySRRegressor.from_file(run_directory=tmp_path,
        n_features_in=1, feature_names_in=np.array(["x"]), nout=outputs,
        binary_operators=["+", "*"], precision=64,
        model_selection="simplicity", model_selection_loss_tolerance=1e-20)
    X = np.linspace(-2., 2., 9)[:, None]
    expected = 2*X[:, 0]+1
    best = estimator.get_best()
    assert (best.name if outputs == 1 else [b.name for b in best]) == (1 if outputs == 1 else [1, 1])
    np.testing.assert_array_equal(estimator.predict(X), expected if outputs == 1 else np.column_stack([expected, expected]))
    assert str(estimator.sympy()) == ("2*x + 1" if outputs == 1 else "[2*x + 1, 2*x + 1]")
    assert "2 x" in estimator.latex() if outputs == 1 else len(estimator.latex()) == 2
    assert str(estimator).count(">>>>") == outputs
    chosen = estimator.get_best(index=0 if outputs == 1 else [0, 0])
    assert (chosen.name if outputs == 1 else [b.name for b in chosen]) == (0 if outputs == 1 else [0, 0])


def test_other_metadata_cannot_influence_simplicity_selection():
    frame = table()
    frame["validation_loss"] = [0., 10., -1e100]
    frame["test_loss"] = [0., -1e100, 10.]
    assert idx_model_selection(frame, "simplicity", loss_tolerance=1e-20) == 20


@pytest.mark.parametrize("mode", ["accuracy", "best", "score"])
def test_scoreless_legacy_fallback_remains_accuracy(mode):
    assert idx_model_selection(table().drop(columns="score"), mode) == 30
