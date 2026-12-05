import pickle

import numpy as np
import pytest

from mysr import MySRRegressor


def _small_model(tmp_path, **overrides):
    config = {
        "binary_operators": ["+", "*"],
        "niterations": 1,
        "populations": 1,
        "population_size": 8,
        "tournament_selection_n": 3,
        "ncycles_per_iteration": 3,
        "maxsize": 7,
        "parallelism": "serial",
        "deterministic": True,
        "random_state": 31,
        "progress": False,
        "verbosity": 0,
        "should_optimize_constants": False,
        "child_refinement": "none",
        "output_directory": str(tmp_path),
    }
    config.update(overrides)
    return MySRRegressor(**config)


@pytest.mark.parametrize("mode", ["mad", "mad_population", "absolute", "relative"])
def test_lexicase_modes_actual_batch_fit_and_checkpoint(tmp_path, mode):
    x = np.linspace(-1, 1, 1001, dtype=np.float32).reshape(-1, 1)
    y = x[:, 0] ** 2
    model = _small_model(
        tmp_path, epsilon_mode=mode, epsilon=0.05 if mode in ("absolute", "relative") else None
    ).fit(x, y)
    assert model.parent_selection_diagnostic_ == {
        "requested": "epsilon_lexicase",
        "effective": "epsilon_lexicase",
        "reason": "supported",
        "case_count": 128,
        "full_case_count": 1001,
        "subset": True,
        "epsilon_mode": mode,
        "weighted": False,
    }
    assert str(model.julia_options_.epsilon_mode) == mode
    prediction = model.predict(x)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.parent_selection_diagnostic_ == model.parent_selection_diagnostic_
    assert str(restored.sympy()) == str(model.sympy())
    # Pickle rebuilds NumPy callables from the equation; Float32 arithmetic
    # can differ by an ULP from the live backend evaluation.
    np.testing.assert_allclose(
        restored.predict(x), prediction, rtol=4 * np.finfo(np.float32).eps, atol=1e-7
    )
    restored.set_params(warm_start=True).fit(x, y)
    assert restored.parent_selection_diagnostic_["effective"] == "epsilon_lexicase"


def test_lexicase_multioutput_weighted_diagnostic(tmp_path):
    x = np.linspace(0.1, 1, 32, dtype=np.float32).reshape(-1, 1)
    y = np.column_stack((x[:, 0], x[:, 0] ** 2))
    weights = np.ones_like(y)
    weights[::2] = 9
    model = _small_model(tmp_path, epsilon_mode="mad_population", batching=True, batch_size=8)
    model.fit(x, y, weights=weights)
    assert model.parent_selection_diagnostic_["weighted"]
    assert model.parent_selection_diagnostic_["case_count"] == 8
    assert model.nout_ == 2
    assert model.predict(x).shape == y.shape


def test_custom_objective_reports_tournament_fallback(tmp_path):
    x = np.linspace(0, 1, 16, dtype=np.float32).reshape(-1, 1)
    model = _small_model(tmp_path, loss_function="(expression, dataset, options) -> zero(eltype(dataset.y))")
    model.fit(x, x[:, 0])
    assert model.parent_selection_diagnostic_["requested"] == "epsilon_lexicase"
    assert model.parent_selection_diagnostic_["effective"] == "tournament"
    assert model.parent_selection_diagnostic_["reason"] == "custom_expression_loss"


def test_old_checkpoint_missing_diagnostic_remains_readable():
    model = MySRRegressor()
    state = model.__getstate__()
    state.pop("parent_selection_diagnostic_", None)
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert restored.parent_selection_diagnostic_ is None
