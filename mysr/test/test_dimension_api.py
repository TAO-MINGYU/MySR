"""Dimension-only frontend, checkpoint and real search contracts."""

import copy
import inspect
import pickle

import numpy as np
import pytest

from mysr import MySRRegressor
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureEngineeringConfig,
    SurrogateEngineConfig,
)
from mysr.julia_helpers import jl_array
from mysr.julia_import import jl

REMOVED = (
    "X_units",
    "y_units",
    "dimensional_constraint_penalty",
    "dimensionless_constants_only",
)
LEGACY_FIELDS = (*REMOVED, "X_units_", "y_units_")


@pytest.mark.parametrize("name", REMOVED)
@pytest.mark.parametrize("value", [None, False, True])
def test_removed_dimension_arguments_rejected_at_all_entrypoints(tmp_path, name, value):
    model = MySRRegressor()
    with pytest.raises(TypeError, match="formula_type.*X_dimensions/y_dimensions"):
        MySRRegressor(**{name: value})
    with pytest.raises(TypeError, match="formula_type.*X_dimensions/y_dimensions"):
        MySRRegressor.from_file(run_directory=tmp_path, **{name: value})
    with pytest.raises(ValueError, match=name):
        model.set_params(**{name: value})
    with pytest.raises(TypeError, match=name):
        model.fit(np.ones((8, 1)), np.ones(8), **{name: value})
    assert list(tmp_path.iterdir()) == []


def test_only_dimension_metadata_is_exposed_for_fit():
    model = MySRRegressor()
    assert len(model.get_params()) == 174
    assert len(inspect.signature(MySRRegressor.fit).parameters) - 1 == 11
    requests = model.get_metadata_routing().fit.requests
    assert {"X_dimensions", "y_dimensions"} <= requests.keys()
    assert {"X_dimensions", "y_dimensions"} <= inspect.signature(
        MySRRegressor.set_fit_request
    ).parameters.keys()
    for name in (*REMOVED, "denoise", "Xresampled"):
        assert name not in model.get_params()
        assert name not in inspect.signature(MySRRegressor.fit).parameters
        assert name not in requests
        assert name not in inspect.signature(MySRRegressor.set_fit_request).parameters
        assert not hasattr(model, name)


@pytest.mark.parametrize("name", LEGACY_FIELDS)
@pytest.mark.parametrize("value", [None, False, True])
def test_checkpoint_discards_legacy_dimension_fields_without_restoring_behavior(
    name, value
):
    state = MySRRegressor().__getstate__()
    state[name] = value
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert state[name] is value  # Loading must not mutate caller-owned state.
    assert not set(LEGACY_FIELDS).intersection(restored.__dict__)
    assert bool(getattr(restored, "_legacy_dimension_configuration_", False)) == (
        value is not None
    )
    copied = pickle.loads(pickle.dumps(restored))
    assert not set(LEGACY_FIELDS).intersection(copied.__dict__)
    assert bool(getattr(copied, "_legacy_dimension_configuration_", False)) == (
        value is not None
    )


def test_array_valued_unit_metadata_does_not_break_checkpoint_loading():
    state = MySRRegressor().__getstate__()
    state.update(X_units_=np.array(["m", "s"]), y_units_="m/s")
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert restored._legacy_dimension_configuration_
    assert not set(LEGACY_FIELDS).intersection(restored.__dict__)


@pytest.mark.parametrize("field", ["X_dimensions", "y_dimensions"])
def test_fit_rejects_unit_strings_as_modern_dimension_metadata(tmp_path, field):
    metadata = {"X_dimensions": [{"length": 1}], "y_dimensions": {"length": 1}}
    metadata[field] = ["m"] if field == "X_dimensions" else "m"
    with pytest.raises(TypeError, match="unit strings are not accepted"):
        _small_model(tmp_path, formula_type="theoretical").fit(
            np.ones((8, 1)), np.ones(8), **metadata
        )


def _small_model(directory, **overrides):
    config = {
        "binary_operators": ["+", "*", "/"],
        "unary_operators": [],
        "populations": 2,
        "population_size": 12,
        "tournament_selection_n": 3,
        "parent_selection": "tournament",
        "niterations": 1,
        "ncycles_per_iteration": 2,
        "max_evals": 3000,
        "maxsize": 12,
        "precision": 64,
        "loss_scale": "linear",
        "child_refinement": "none",
        "parallelism": "serial",
        "deterministic": True,
        "random_state": 7,
        "progress": False,
        "verbosity": 0,
        "output_directory": directory,
    }
    config.update(overrides)
    return MySRRegressor(**config)


def _assert_hof_dimensions(model, search_x, search_y):
    frames = (
        model.equations_ if isinstance(model.equations_, list) else [model.equations_]
    )
    check = jl.seval("""
        (state, output_index, X, y, x_dimensions, y_dimensions, options) -> begin
            SR = MySRCore.SymbolicRegression
            dataset = SR.Dataset(X, y; X_dimensions=x_dimensions, y_dimensions)
            hof = state[2]
            hof = hof isa AbstractVector ? hof[output_index] : hof
            hof = hasproperty(hof, :hall_of_fame) ? hof.hall_of_fame : hof
            any(hof.exists) && all(member -> SR.check_constraints(
                member.tree, dataset, options, options.maxsize), hof.members[hof.exists])
        end
    """)
    x_dimensions = jl_array([jl_array(list(d)) for d in model.X_dimensions_])
    for index, frame in enumerate(frames):
        assert len(frame) > 0
        dimensions = (
            model.y_dimensions_[index] if len(frames) > 1 else model.y_dimensions_
        )
        target = search_y[:, index] if len(frames) > 1 else search_y
        assert check(
            model.julia_state_,
            index + 1,
            jl_array(search_x.T),
            jl_array(target),
            x_dimensions,
            jl_array(list(dimensions)),
            model.julia_options_,
        )


@pytest.mark.parametrize("mode", ["empirical", "semi_theoretical", "theoretical"])
@pytest.mark.parametrize("multioutput", [False, True])
def test_real_formula_modes_consume_fit_dimensions(
    tmp_path, monkeypatch, mode, multioutput
):
    x = np.random.default_rng(8).uniform(0.5, 3.0, (48, 2))
    if mode == "empirical":
        y = x[:, 0] + x[:, 1]
        guesses = ["distance + duration"]
    elif mode == "semi_theoretical":
        y = 3 * x[:, 0] * x[:, 1]
        guesses = ["3 * (distance * duration)"]
    else:
        y = x[:, 0] / x[:, 1]
        guesses = ["distance / duration"]
    dimensions = [{"length": 1}, {"time": 1}]
    target = {"length": 1, "time": -1}
    if multioutput:
        y = np.column_stack([y, x[:, 0] * x[:, 1]])
        target = [target, {"length": 1, "time": 1}]
        guesses = [guesses, ["distance * duration"]]
    original_metadata = copy.deepcopy((dimensions, target))
    observed = []
    run = MySRRegressor._run

    def record(self, search_x, search_y, *args, **kwargs):
        observed.append((search_x.copy(), search_y.copy()))
        return run(self, search_x, search_y, *args, **kwargs)

    monkeypatch.setattr(MySRRegressor, "_run", record)
    model = _small_model(tmp_path, formula_type=mode, guesses=guesses).fit(
        x,
        y,
        variable_names=["distance", "duration"],
        X_dimensions=dimensions,
        y_dimensions=target,
    )
    assert len(observed) == 1
    assert model.X_dimensions_ == [(1.0, 0, 0, 0, 0, 0, 0), (0, 0, 1.0, 0, 0, 0, 0)]
    assert (dimensions, target) == original_metadata
    assert np.isfinite(model.predict(x)).all()
    assert str(model.julia_options_.formula_type) == mode
    _assert_hof_dimensions(model, *observed[0])


def test_dimensional_afe_and_selection_preserve_column_metadata(tmp_path, monkeypatch):
    x = np.random.RandomState(5).uniform(0.2, 2, (320, 3))
    y = x[:, 0] - x[:, 1]
    config = FeatureEngineeringConfig(
        surrogate_engine=SurrogateEngineConfig(
            candidate_operators=("sub",),
            surrogate_min_r2=0.75,
            invariance_min_score=0.86,
            max_iter=1000,
            max_generated_features=1,
            enable_structural_basis=False,
            enable_anti_invariance=False,
            enable_gradient_probes=False,
            enable_structural_unary_basis=False,
            enable_unary_composition=False,
            enable_recursive_composition=False,
            enable_power_composition=False,
            candidate_unary_operators=(),
        ),
        feat_engine=FEATEngineConfig(enabled=False),
    )
    observed = []
    run = MySRRegressor._run

    def record(self, search_x, search_y, *args, **kwargs):
        observed.append((search_x.copy(), search_y.copy()))
        return run(self, search_x, search_y, *args, **kwargs)

    monkeypatch.setattr(MySRRegressor, "_run", record)
    model = _small_model(
        tmp_path,
        formula_type="theoretical",
        select_k_features=1,
        auto_feature_engineering=True,
        feature_engineering_config=config,
        population_profiles=[{"name": "generated", "share": 1.0, "afe": True}],
    ).fit(
        x,
        y,
        variable_names=["a", "b", "c"],
        X_dimensions=[{"length": 1}, {"length": 1}, {"mass": 1}],
        y_dimensions={"length": 1},
    )
    assert model.selection_mask_.shape == (4,) and model.selection_mask_.sum() == 1
    assert model.search_feature_names_[0].startswith("afe_")
    assert model.X_dimensions_ == [(1.0, 0, 0, 0, 0, 0, 0)]
    assert model.y_dimensions_ == (1.0, 0, 0, 0, 0, 0, 0)
    assert len(observed) == 1 and observed[0][0].shape[1] == 1
    _assert_hof_dimensions(model, *observed[0])
    assert np.isfinite(model.predict(x)).all()


def test_loaded_legacy_dimension_model_replays_and_requires_fresh_search(tmp_path):
    x = np.random.default_rng(9).uniform(0.5, 2, (32, 1))
    y = 2 * x[:, 0]
    dimensions = {"X_dimensions": [{"length": 1}], "y_dimensions": {"length": 1}}
    original = _small_model(tmp_path, formula_type="theoretical", guesses=["2*x0"]).fit(
        x, y, **dimensions
    )
    state = original.__getstate__()
    state.update(X_units_=["m"], y_units_="m", dimensional_constraint_penalty=1000)
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    restored = pickle.loads(pickle.dumps(restored))
    np.testing.assert_allclose(restored.predict(x), original.predict(x))
    assert str(restored.sympy()) == str(original.sympy())
    prediction, stream = restored.predict(x), restored.julia_state_stream_
    restored.set_params(warm_start=True)
    with pytest.raises(ValueError, match="Legacy unit/soft dimensional configuration"):
        restored.fit(x, y, **dimensions)
    assert restored.julia_state_stream_ is stream
    np.testing.assert_array_equal(restored.predict(x), prediction)
    for name in (*REMOVED, "Xresampled"):
        for value in [None, False, True]:
            with pytest.raises(TypeError, match=name):
                restored.fit(x, y, **{name: value})
            assert restored.julia_state_stream_ is stream
            np.testing.assert_array_equal(restored.predict(x), prediction)
    restored.set_params(warm_start=False)
    restored.fit(x, y, **dimensions)
    assert not hasattr(restored, "_legacy_dimension_configuration_")
    assert not set(LEGACY_FIELDS).intersection(restored.__dict__)
    restored.set_params(warm_start=True)
    restored.fit(x, y, **dimensions)
    assert np.isfinite(restored.predict(x)).all()
