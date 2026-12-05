import pickle

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor


def test_current_defaults_use_lexicase_and_age_fitness_pareto():
    model = MySRRegressor()

    assert model.parent_selection == "epsilon_lexicase"
    assert model.survival_strategy == "age_fitness_pareto"
    assert model.get_params()["parent_selection"] == "epsilon_lexicase"
    assert model.get_params()["survival_strategy"] == "age_fitness_pareto"
    assert model.child_refinement == "safe"
    assert model.epsilon is None
    assert model.epsilon_mode == "mad"
    assert model.get_params()["child_refinement"] == "safe"
    assert model.get_params()["epsilon"] is None
    assert model.get_params()["epsilon_mode"] == "mad"


@pytest.mark.parametrize(
    "strategy", ["regularized_evolution", "age_fitness_pareto"]
)
def test_supported_survival_strategies_round_trip(strategy):
    model = MySRRegressor().set_params(survival_strategy=strategy)
    restored = clone(model)
    restored._validate_and_modify_params()
    assert restored.get_params()["survival_strategy"] == strategy


@pytest.mark.parametrize("restored", [False, True])
def test_removed_survival_strategy_is_rejected_before_fitted_state_changes(
    tmp_path, monkeypatch, restored
):
    model = MySRRegressor(output_directory=str(tmp_path / "no-search-output"))
    model.set_params(survival_strategy="competitive_age_fitness")
    if restored:
        model = pickle.loads(pickle.dumps(model))
    # fit must reject before clearing existing results or starting the backend.
    previous_equations = object()
    model.equations_ = previous_equations

    def unexpected_run(*args, **kwargs):
        pytest.fail("A removed survival strategy reached the search backend")

    monkeypatch.setattr(model, "_run", unexpected_run)
    with pytest.raises(ValueError, match="competitive_age_fitness.*has been removed"):
        model._validate_and_modify_params()
    with pytest.raises(ValueError, match="warm_start=False"):
        model.fit(np.arange(4).reshape(-1, 1), np.arange(4))
    assert model.equations_ is previous_equations
    assert not (tmp_path / "no-search-output").exists()


def test_unknown_survival_strategy_is_rejected():
    model = MySRRegressor(survival_strategy="unknown")

    with pytest.raises(ValueError, match="survival_strategy"):
        model._validate_and_modify_params()


@pytest.mark.parametrize("child_refinement", ["none", "safe", "thorough"])
def test_child_refinement_values_are_accepted(child_refinement):
    model = MySRRegressor(child_refinement=child_refinement)

    model._validate_and_modify_params()


def test_unknown_child_refinement_is_rejected():
    model = MySRRegressor(child_refinement="unknown")

    with pytest.raises(ValueError, match="child_refinement"):
        model._validate_and_modify_params()


@pytest.mark.parametrize("epsilon", [-1.0, float("nan"), float("inf")])
def test_invalid_epsilon_is_rejected(epsilon):
    model = MySRRegressor(epsilon=epsilon)

    with pytest.raises(ValueError, match="epsilon"):
        model._validate_and_modify_params()


def test_non_mad_epsilon_mode_requires_epsilon():
    model = MySRRegressor(epsilon_mode="absolute")

    with pytest.raises(ValueError, match="epsilon"):
        model._validate_and_modify_params()


def test_unknown_epsilon_mode_is_rejected():
    model = MySRRegressor(epsilon=0.1, epsilon_mode="unknown")

    with pytest.raises(ValueError, match="epsilon_mode"):
        model._validate_and_modify_params()


def test_tournament_selection_must_be_strictly_smaller_than_population():
    model = MySRRegressor(population_size=4, tournament_selection_n=4)

    with pytest.raises(ValueError, match="smaller than `population_size`"):
        model._validate_and_modify_params()
