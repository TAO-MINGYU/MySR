"""Retain scalar search controls while removing object-configuration options."""

import inspect
import itertools
import pickle
from unittest import mock

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor, SymbolicRegression, TemplateExpressionSpec, jl
from mysr.mutations import _LEGACY_MUTATION_PARAMETERS

REMOVED = ("default_mutations", "mutations", "default_plugins", "plugins")


def small_model(tmp_path, **overrides):
    options = {
        "binary_operators": ["+", "*"],
        "unary_operators": [],
        "niterations": 0,
        "populations": 1,
        "population_size": 8,
        "ncycles_per_iteration": 3,
        "tournament_selection_n": 3,
        "maxsize": 7,
        "parallelism": "serial",
        "deterministic": True,
        "random_state": 19,
        "progress": False,
        "verbosity": 0,
        "output_directory": str(tmp_path),
    }
    options.update(overrides)
    return MySRRegressor(**options)


def mutation_table(options):
    describe = jl.seval("pair -> (string(nameof(typeof(first(pair)))), last(pair))")
    return {
        str(name): float(weight) for name, weight in map(describe, options.mutations)
    }


def plugin_table(options):
    name = jl.seval("plugin -> string(nameof(typeof(plugin)))")
    return {str(name(plugin)): plugin for plugin in options.plugins}


@pytest.mark.parametrize("name", REMOVED)
@pytest.mark.parametrize("value", [None, {}, []])
def test_removed_object_options_rejected_on_all_public_routes(tmp_path, name, value):
    assert name not in inspect.signature(MySRRegressor).parameters
    model = MySRRegressor()
    assert name not in model.get_params()
    assert not hasattr(model, name)
    with pytest.raises(TypeError, match=name):
        MySRRegressor(**{name: value})
    with pytest.raises(ValueError, match=name):
        model.set_params(**{name: value})
    with pytest.raises(TypeError, match=name):
        MySRRegressor.from_file(run_directory=tmp_path, **{name: value})


def test_native_controls_still_clone_and_pickle():
    model = MySRRegressor(
        weight_add_node=0.8,
        weight_backsolve=0.1,
        perturbation_factor=0.2,
        probability_negate_constant=0.3,
        annealing=False,
        alpha=0.7,
        use_frequency=False,
        use_frequency_in_tournament=True,
        adaptive_parsimony_scaling=12.0,
    )
    assert clone(model).get_params() == model.get_params()
    assert pickle.loads(pickle.dumps(model)).get_params() == model.get_params()


def test_automatic_mutations_and_plugins_match_native_backend(tmp_path):
    x = np.linspace(-1, 1, 8, dtype=np.float32).reshape(-1, 1)
    model = small_model(tmp_path).fit(x, x[:, 0] ** 2)
    expected = SymbolicRegression.Options(
        annealing=model.annealing,
        alpha=model.alpha,
        use_frequency=model.use_frequency,
        use_frequency_in_tournament=model.use_frequency_in_tournament,
        perturbation_factor=model.perturbation_factor,
        probability_negate_constant=model.probability_negate_constant,
    )
    assert mutation_table(model.julia_options_) == mutation_table(expected)
    actual_plugins, expected_plugins = (
        plugin_table(model.julia_options_),
        plugin_table(expected),
    )
    assert set(actual_plugins) == set(expected_plugins)
    assert actual_plugins["SimulatedAnnealingPlugin"].alpha == model.alpha
    assert (
        actual_plugins["AdaptiveMutationWeightsPlugin"].smoothing
        == expected_plugins["AdaptiveMutationWeightsPlugin"].smoothing
    )


@pytest.mark.parametrize("parameter", _LEGACY_MUTATION_PARAMETERS)
def test_every_native_mutation_weight_reaches_backend(tmp_path, parameter):
    x = np.linspace(-1, 1, 8, dtype=np.float32).reshape(-1, 1)
    model = small_model(tmp_path, **{parameter: 0.625}).fit(x, x[:, 0] ** 2)
    mutation_names = {
        "add_node": "AddNodeMutation",
        "insert_node": "InsertNodeMutation",
        "delete_node": "DeleteNodeMutation",
        "do_nothing": "DoNothingMutation",
        "mutate_constant": "ConstantMutation",
        "mutate_operator": "OperatorMutation",
        "mutate_feature": "FeatureMutation",
        "swap_operands": "SwapOperandsMutation",
        "rotate_tree": "RotateTreeMutation",
        "randomize": "RandomizeMutation",
        "simplify": "SimplifyMutation",
        "optimize": "OptimizeMutation",
        "backsolve": "BacksolveMutation",
    }
    name = mutation_names[parameter.removeprefix("weight_")]
    actual = mutation_table(model.julia_options_)
    # Explicit scalar weights use the backend's mutation-weight defaults;
    # Options() has a separate compatibility-default path. Preserve both.
    describe = jl.seval("pair -> (string(nameof(typeof(first(pair)))), last(pair))")
    expected = {
        str(name): float(weight)
        for name, weight in map(describe, SymbolicRegression.default_mutations())
    }
    expected[name] = 0.625
    assert actual[name] == 0.625
    assert actual == {key: value for key, value in expected.items() if key in actual}
    assert all(value == 0 for key, value in expected.items() if key not in actual)


@pytest.mark.parametrize(
    "annealing,frequency,tournament", list(itertools.product([False, True], repeat=3))
)
def test_native_flags_control_default_plugins(
    tmp_path, annealing, frequency, tournament
):
    x = np.linspace(-1, 1, 8, dtype=np.float32).reshape(-1, 1)
    model = small_model(
        tmp_path,
        annealing=annealing,
        alpha=0.7,
        use_frequency=frequency,
        use_frequency_in_tournament=tournament,
        adaptive_parsimony_scaling=12.0,
    ).fit(x, x[:, 0] ** 2)
    plugins = plugin_table(model.julia_options_)
    expected = {"AdaptiveMutationWeightsPlugin"}
    if annealing:
        expected.add("SimulatedAnnealingPlugin")
        assert plugins["SimulatedAnnealingPlugin"].alpha == 0.7
    if frequency or tournament:
        expected.add("AdaptiveParsimonyPlugin")
        assert plugins["AdaptiveParsimonyPlugin"].mutation_acceptance == frequency
        assert plugins["AdaptiveParsimonyPlugin"].tournament == tournament
    assert set(plugins) == expected
    assert model.julia_options_.adaptive_parsimony_scaling == 12.0


@pytest.mark.parametrize(
    "parallelism,template,multioutput",
    [
        ("serial", False, False),
        ("multithreading", True, False),
        ("multiprocessing", False, True),
    ],
)
def test_native_controls_actual_weighted_search_and_replay(
    tmp_path, parallelism, template, multioutput
):
    x = np.linspace(-1, 1, 16, dtype=np.float32).reshape(-1, 1)
    y = np.column_stack([x[:, 0], x[:, 0] ** 2]) if multioutput else x[:, 0] ** 2
    weights = np.ones_like(y)
    weights[::2] = 4
    spec = (
        TemplateExpressionSpec(
            expressions=["f"],
            variable_names=["x"],
            parameters={"p": 1},
            combine="f(x)+p[1]",
        )
        if template
        else None
    )
    model = small_model(
        tmp_path,
        niterations=2,
        populations=2,
        parallelism=parallelism,
        procs=2 if parallelism == "multiprocessing" else None,
        deterministic=parallelism == "serial",
        expression_spec=spec,
        weight_add_node=0.8,
        weight_mutate_constant=0.4,
        weight_optimize=0.1,
        perturbation_factor=0.2,
        probability_negate_constant=0.3,
        annealing=True,
        alpha=0.7,
    ).fit(x, y, weights=weights)
    assert np.isfinite(model.predict(x)).all()
    assert mutation_table(model.julia_options_)["OptimizeMutation"] == 0.1
    constant = next(
        jl.first(p)
        for p in model.julia_options_.mutations
        if str(jl.seval("m -> nameof(typeof(m))")(jl.first(p))) == "ConstantMutation"
    )
    assert constant.perturbation_factor == 0.2
    assert constant.probability_negate == 0.3
    restored = pickle.loads(pickle.dumps(model))
    assert not set(REMOVED).intersection(restored.__dict__)
    np.testing.assert_allclose(
        restored.predict(x), model.predict(x), rtol=2e-5, atol=2e-6
    )


@pytest.mark.parametrize(
    "overrides",
    [
        dict.fromkeys(REMOVED),
        {"mutations": {}},
        {"plugins": []},
    ],
)
def test_legacy_default_states_strip_obsolete_attributes(overrides):
    state = MySRRegressor().__getstate__()
    state.update(overrides)
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert not set(REMOVED).intersection(restored.__dict__)
    assert not getattr(restored, "_legacy_search_extensions_", False)
    assert clone(restored).get_params() == restored.get_params()


@pytest.mark.parametrize(
    "name,value",
    [
        ("default_mutations", {}),
        ("default_plugins", []),
        ("mutations", {"legacy": 1.0}),
        ("plugins", ["legacy"]),
    ],
)
def test_legacy_custom_objects_fail_before_resetting_or_creating_output(name, value):
    state = MySRRegressor(warm_start=True).__getstate__()
    state[name] = value
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert restored._legacy_search_extensions_
    restored = pickle.loads(pickle.dumps(restored))
    with mock.patch.object(restored, "_setup_equation_file") as setup:
        with pytest.raises(
            ValueError,
            match="Legacy mutation/plugin object configuration cannot resume",
        ):
            restored.fit([[0.0], [1.0]], [0.0, 1.0])
        setup.assert_not_called()
    assert restored._legacy_search_extensions_


def test_replay_legacy_custom_state_then_start_new_native_search(tmp_path):
    x = np.linspace(-1, 1, 8, dtype=np.float32).reshape(-1, 1)
    model = small_model(tmp_path, niterations=1).fit(x, x[:, 0] ** 2)
    state = model.__getstate__()
    state["default_plugins"] = []
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    np.testing.assert_allclose(
        restored.predict(x), model.predict(x), rtol=2e-5, atol=2e-6
    )
    restored.set_params(warm_start=True)
    with pytest.raises(ValueError, match="cannot resume"):
        restored.fit(x, x[:, 0] ** 2)
    restored.set_params(warm_start=False, weight_add_node=0.8).fit(x, x[:, 0] ** 2)
    assert not getattr(restored, "_legacy_search_extensions_", False)
    assert mutation_table(restored.julia_options_)["AddNodeMutation"] == 0.8
    restored.set_params(warm_start=True).fit(x, x[:, 0] ** 2)
