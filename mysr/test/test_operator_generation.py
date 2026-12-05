"""Birth priors are explicit, inherited per profile, and independent of replacement."""

import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor, SymbolicRegression as SR, jl
from mysr.afe_profile import normalize_profiles
from mysr.operator_generation import (
    attach_operator_generation,
    normalize_generation_exploration,
    normalize_generation_weights,
)
from mysr.test.test_search_controls_api import small_model


@pytest.mark.parametrize(
    "weights",
    [[], {0: [1]}, {True: [1]}, {2: [0, 0]}, {2: [-1, 1]},
     {2: [np.inf, 1]}, {2: [np.nan, 1]}, {2: [[1, 2]]},
     {2: [1j, 1]}, {2: [True, False]}, {2: [True, 1.]}, {2: ["1", "2"]}],
)
def test_invalid_birth_weights(weights):
    with pytest.raises((TypeError, ValueError), match="operator_generation_weights"):
        MySRRegressor(operator_generation_weights=weights)


@pytest.mark.parametrize("value", [True, "0.2", -0.1, 1.1, np.nan, np.inf])
def test_invalid_birth_exploration(value):
    with pytest.raises((TypeError, ValueError), match="operator_generation_exploration"):
        normalize_generation_exploration(value)


def test_vectors_are_copied_and_count_checked():
    original = {2: np.array([1., 2.])}
    normalized = normalize_generation_weights(original, {2: 2})
    normalized[2][0] = 9
    assert original[2][0] == 1
    assert normalize_generation_weights(None) is None
    assert normalize_generation_weights({}) == {}
    with pytest.raises(ValueError, match="configured operator count"):
        normalize_generation_weights(original, {2: 3})
    with pytest.raises(ValueError, match="unconfigured arity"):
        normalize_generation_weights(original, {1: 2})


def test_constructor_clone_set_params_and_legacy_restore():
    kwargs = dict(operator_generation_weights={2: [1., 4.]},
                  operator_generation_exploration=0.)
    model = MySRRegressor(**kwargs)
    for restored in (clone(model), pickle.loads(pickle.dumps(model))):
        for key, value in kwargs.items():
            assert restored.get_params()[key] == value
    model.set_params(operator_generation_exploration=0.7)
    assert model.operator_generation_exploration == 0.7
    state = MySRRegressor().__getstate__()
    state.pop("operator_generation_weights")
    state.pop("operator_generation_exploration")
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert restored.operator_generation_weights is None
    assert restored.operator_generation_exploration == 0.2


def test_profile_none_inherits_and_empty_mapping_clears():
    profiles = [dict(name="local", share=0.5, operator_generation_weights={},
                     operator_generation_exploration=0.),
                dict(name="inherited", share=0.5, operator_generation_weights=None,
                     operator_generation_exploration=None)]
    original = copy.deepcopy(profiles)
    result = normalize_profiles(profiles, 2)
    assert result[0]["operator_generation_weights"] == {}
    assert result[0]["operator_generation_exploration"] == 0.
    assert "operator_generation_weights" not in result[1]
    assert "operator_generation_exploration" not in result[1]
    assert original == profiles


def test_bridge_global_and_per_profile_priors_and_checkpoint(tmp_path):
    profiles = [dict(name="local", share=1/3, operator_generation_weights={2: [0., 1.]},
                     operator_generation_exploration=0.),
                dict(name="inherited", share=1/3),
                dict(name="uniform", share=1/3, operator_generation_weights={})]
    x = np.linspace(-1, 1, 8, dtype=np.float32).reshape(-1, 1)
    model = small_model(tmp_path, niterations=1, populations=3, population_profiles=profiles,
                        operator_generation_weights={2: [1., 0.]},
                        operator_generation_exploration=0.).fit(x, x[:, 0] ** 2)
    local, inherited, uniform = (SR.profiled_options(model.julia_options_, i) for i in (1, 2, 3))
    assert list(local.operator_generation_weights[2]) == [0., 1.]
    assert list(inherited.operator_generation_weights[2]) == [1., 0.]
    assert len(uniform.operator_generation_weights) == 0
    assert float(local.operator_generation_exploration) == 0.
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))
    restored.set_params(warm_start=True, operator_generation_exploration=0.1)
    with pytest.raises(Exception, match="operator_generation"):
        restored.fit(x, x[:, 0] ** 2)


def test_set_params_invalid_priors_fail_before_search(tmp_path):
    model = small_model(tmp_path)
    model.set_params(operator_generation_weights={2: [1.]})
    with pytest.raises(ValueError, match="configured operator count"):
        model.fit(np.ones((8, 1)), np.ones(8))


def test_uniform_model_keeps_legacy_option_layout(tmp_path):
    x = np.arange(8, dtype=np.float32).reshape(-1, 1)
    model = small_model(tmp_path).fit(x, x[:, 0])
    assert not jl.hasproperty(model.julia_options_, jl.Symbol("operator_generation_controls"))


def test_missing_candidate_backend_fails_only_for_enabled_priors():
    options = object()
    backend = SimpleNamespace()
    operators = {2: ["+", "*"]}
    assert attach_operator_generation(backend, None, options, None, .2, None, operators) is options
    assert attach_operator_generation(backend, None, options, {}, .9,
        [{"name": "local", "operator_generation_exploration": 0.}], operators) is options
    with pytest.raises(RuntimeError, match="matching candidate MySRCore"):
        attach_operator_generation(backend, None, options, {2: [1., 2.]}, .2, None, operators)
