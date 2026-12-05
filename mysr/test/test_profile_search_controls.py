"""Profile search controls inherit resolved globals without affecting siblings."""

import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor, TemplateExpressionSpec, jl
from mysr import SymbolicRegression as SR
from mysr.afe_profile import (
    PROFILE_SEARCH_FIELDS,
    PROFILE_WEIGHT_FIELDS,
    normalize_profiles,
)
from mysr.test.test_search_controls_api import mutation_table, small_model


def profiles(**fields):
    return [
        dict(name="local", share=0.5, **fields),
        {"name": "inherited", "share": 0.5},
    ]


@pytest.mark.parametrize("key", sorted(PROFILE_SEARCH_FIELDS))
def test_none_means_inherit_without_mutating_input(key):
    source = profiles(**{key: None})
    original = copy.deepcopy(source)
    normalized = normalize_profiles(source, 2)
    assert key not in normalized[0]
    assert source == original
    model = MySRRegressor(populations=2, population_profiles=source)
    assert clone(model).population_profiles == source
    assert pickle.loads(pickle.dumps(model)).population_profiles == source


NUMERIC = sorted(
    PROFILE_SEARCH_FIELDS - {"annealing", "skip_mutation_failures", "mutation_affinity"}
)


@pytest.mark.parametrize("key", NUMERIC)
@pytest.mark.parametrize("value", [True, "0.5", float("nan"), float("inf"), -0.1])
def test_invalid_numeric_values_rejected_at_constructor(key, value):
    with pytest.raises((TypeError, ValueError), match=key):
        MySRRegressor(populations=2, population_profiles=profiles(**{key: value}))


@pytest.mark.parametrize(
    "key",
    sorted(
        PROFILE_WEIGHT_FIELDS
        | {
            "perturbation_factor",
            "crossover_probability",
            "probability_negate_constant",
            "mutation_affinity_exploration",
        }
    ),
)
def test_explicit_zero_is_retained(key):
    assert normalize_profiles(profiles(**{key: 0}), 2)[0][key] == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("annealing", 0),
        ("skip_mutation_failures", "false"),
        ("mutation_affinity", "unknown"),
        ("alpha", 0),
        ("mutation_affinity_strength", 0),
        ("crossover_probability", 1.1),
        ("probability_negate_constant", 1.1),
        ("mutation_affinity_exploration", 1.1),
    ],
)
def test_invalid_ranges_and_types(key, value):
    with pytest.raises((TypeError, ValueError), match=key):
        normalize_profiles(profiles(**{key: value}), 2)


@pytest.mark.parametrize("key", sorted(PROFILE_SEARCH_FIELDS))
def test_each_local_control_reaches_effective_population(tmp_path, key):
    value = (
        False
        if key in {"annealing", "skip_mutation_failures"}
        else "none"
        if key == "mutation_affinity"
        else 2.5
        if key in {"alpha", "mutation_affinity_strength"}
        else 0.625
    )
    x = np.linspace(-1, 1, 8, dtype=np.float32).reshape(-1, 1)
    model = small_model(
        tmp_path, populations=2, population_profiles=profiles(**{key: value})
    ).fit(x, x[:, 0] ** 2)
    global_options = model.julia_options_
    local = SR.profiled_options(global_options, 1)
    inherited = SR.profiled_options(global_options, 2)
    if key in PROFILE_WEIGHT_FIELDS:
        names = {
            "mutate_constant": "Constant",
            "mutate_operator": "Operator",
            "mutate_feature": "Feature",
        }
        suffix = key.removeprefix("weight_")
        name = (
            names.get(suffix, "".join(part.title() for part in suffix.split("_")))
            + "Mutation"
        )
        local_table, sibling_table, global_table = map(
            mutation_table, (local, inherited, global_options)
        )
        assert local_table.pop(name) == value
        sibling_table.pop(name, None)
        global_table.pop(name, None)
        assert local_table == sibling_table == global_table
    else:
        actual = getattr(local, key)
        assert (str(actual) if key == "mutation_affinity" else actual) == value
        inherited_value, global_value = (
            getattr(inherited, key),
            getattr(global_options, key),
        )
        if key == "mutation_affinity":
            assert str(inherited_value) == str(global_value)
        else:
            assert inherited_value == global_value
    assert {k: v for k, v in mutation_table(global_options).items() if v} == {
        k: v for k, v in mutation_table(global_options.base).items() if v
    }


@pytest.mark.parametrize("parallelism", ["serial", "multithreading", "multiprocessing"])
@pytest.mark.parametrize("template", [False, True])
def test_profile_search_checkpoint_and_continuation(tmp_path, parallelism, template):
    source = profiles(
        annealing=True,
        alpha=0.7,
        weight_backsolve=0.2,
        crossover_probability=0.0,
        mutation_affinity="none",
    )
    source[1].update(annealing=False, crossover_probability=1.0)
    extra = {"procs": 2} if parallelism == "multiprocessing" else {}
    if template:
        extra["expression_spec"] = TemplateExpressionSpec(
            expressions=["f"], variable_names=["x1"], combine="f(x1)"
        )
    x = np.linspace(-1, 1, 12, dtype=np.float32).reshape(-1, 1)
    model = small_model(
        tmp_path,
        niterations=2,
        populations=2,
        population_profiles=source,
        annealing=False,
        deterministic=parallelism == "serial",
        parallelism=parallelism,
        warm_start=True,
        **extra,
    ).fit(x, x[:, 0] + 1)
    assert np.isfinite(model.predict(x)).all()
    path = tmp_path / "local-profile.pkl"
    path.write_bytes(pickle.dumps(model))
    script = """
import pickle, sys, numpy as np
from mysr import SymbolicRegression as SR
m=pickle.load(open(sys.argv[1],'rb'))
x=np.linspace(-1,1,12,dtype=np.float32).reshape(-1,1)
assert SR.profiled_options(m.julia_options_,1).alpha == 0.7
assert SR.profiled_options(m.julia_options_,1).annealing
assert not SR.profiled_options(m.julia_options_,2).annealing
assert np.isfinite(m.predict(x)).all()
m.niterations=1
m.fit(x,x[:,0]+1)
assert np.isfinite(m.predict(x)).all()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    prediction = model.predict(x).copy()
    original_stream = model.julia_options_stream_.copy()
    model.population_profiles[0]["alpha"] = 0.8
    with pytest.raises(Exception, match="profile_search_controls"):
        model.fit(x, x[:, 0] + 1)
    np.testing.assert_array_equal(model.predict(x), prediction)
    np.testing.assert_array_equal(model.julia_options_stream_, original_stream)


@pytest.mark.parametrize("explicit_global", [False, True])
def test_local_weight_uses_resolved_global_default_family(tmp_path, explicit_global):
    x = np.linspace(-1, 1, 8, dtype=np.float32).reshape(-1, 1)
    kwargs = {"weight_add_node": 0.9} if explicit_global else {}
    model = small_model(
        tmp_path,
        populations=2,
        population_profiles=profiles(weight_backsolve=0.6),
        **kwargs,
    ).fit(x, x[:, 0])
    local, sibling = (SR.profiled_options(model.julia_options_, i) for i in (1, 2))
    reference = SR.Options(
        mutation_weights=jl.seval("(add_node=0.9,)") if explicit_global else None,
        perturbation_factor=model.perturbation_factor,
        probability_negate_constant=model.probability_negate_constant,
    )
    expected = mutation_table(reference)
    local_values, sibling_values = mutation_table(local), mutation_table(sibling)
    assert local_values.pop("BacksolveMutation") == 0.6
    expected.pop("BacksolveMutation", None)
    sibling_values.pop("BacksolveMutation", None)
    assert {k: v for k, v in local_values.items() if v} == {
        k: v for k, v in expected.items() if v
    }
    assert {k: v for k, v in sibling_values.items() if v} == {
        k: v for k, v in expected.items() if v
    }


def test_invalid_profile_update_does_not_reset_fitted_model(tmp_path):
    x = np.linspace(-1, 1, 8, dtype=np.float32).reshape(-1, 1)
    model = small_model(
        tmp_path, niterations=1, populations=2, population_profiles=profiles()
    ).fit(x, x[:, 0])
    prediction = model.predict(x).copy()
    model.population_profiles[0]["annealing"] = 1
    with pytest.raises(TypeError, match="annealing"):
        model.fit(x, x[:, 0])
    np.testing.assert_array_equal(model.predict(x), prediction)
