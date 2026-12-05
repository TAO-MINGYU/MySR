import numpy as np
import pytest

from mysr import MySRRegressor
from mysr.julia_import import jl


def _fit_small_model(**overrides):
    params = {
        "niterations": 0,
        "populations": 1,
        "population_size": 8,
        "tournament_selection_n": 3,
        "maxsize": 7,
        "parallelism": "serial",
        "deterministic": True,
        "random_state": 7,
        "progress": False,
        "temp_equation_file": True,
        "should_optimize_constants": False,
    }
    params.update(overrides)
    model = MySRRegressor(**params)
    X = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(-1, 1)
    y = (2.0 * X[:, 0] + 0.5).astype(np.float32)
    model.fit(X, y)
    return model


def test_default_backend_options_are_current_contract_values():
    options = _fit_small_model().julia_options_

    assert options.populations == 1
    assert options.population_size == 8
    assert options.child_refinement == jl.Symbol("safe")
    assert options.epsilon is None
    assert options.epsilon_mode == jl.Symbol("mad")


def test_optional_backend_options_round_trip_through_bridge():
    options = _fit_small_model(
        child_refinement="none",
        epsilon=0.125,
        epsilon_mode="absolute",
    ).julia_options_

    assert options.child_refinement == jl.Symbol("none")
    assert options.epsilon == 0.125
    assert options.epsilon_mode == jl.Symbol("absolute")


@pytest.mark.parametrize("strategy", ["regularized_evolution", "age_fitness_pareto"])
@pytest.mark.parametrize("crossover_probability", [0.0, 1.0])
def test_survival_choices_run_evolution_and_resume(strategy, crossover_probability):
    model = _fit_small_model(
        survival_strategy=strategy,
        crossover_probability=crossover_probability,
        niterations=1,
        ncycles_per_iteration=2,
    )
    assert model.julia_options_.survival_strategy == jl.Symbol(strategy)
    X = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(-1, 1)
    y = 2.0 * X[:, 0] + 0.5
    assert np.isfinite(model.predict(X)).all()
    model.set_params(warm_start=True)
    model.fit(X, y)
    assert np.isfinite(model.predict(X)).all()


def test_removed_strategy_warm_start_keeps_previous_results():
    model = _fit_small_model(niterations=1, ncycles_per_iteration=2)
    X = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(-1, 1)
    prediction = model.predict(X)
    state = model.julia_state_stream_.copy()
    model.set_params(warm_start=True, survival_strategy="competitive_age_fitness")
    with pytest.raises(ValueError, match="has been removed"):
        model.fit(X, 2.0 * X[:, 0] + 0.5)
    np.testing.assert_array_equal(model.julia_state_stream_, state)
    np.testing.assert_array_equal(model.predict(X), prediction)
