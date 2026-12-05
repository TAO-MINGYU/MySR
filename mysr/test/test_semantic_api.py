"""Public semantic configuration and actual per-profile execution."""

import copy
import inspect
import pickle
import subprocess
import sys

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor, jl
from mysr import SymbolicRegression as SR
from mysr.afe_profile import normalize_profiles
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureEngineeringConfig,
    SurrogateEngineConfig,
)
from mysr.semantic import SEMANTIC_DEFAULTS, normalize_semantic_config
from mysr.test.test_search_controls_api import mutation_table, small_model


def profiles(**fields):
    return [
        dict(name="local", share=0.5, **fields),
        {"name": "inherited", "share": 0.5},
    ]


@pytest.mark.parametrize("key", sorted(SEMANTIC_DEFAULTS))
@pytest.mark.parametrize("value", [None])
def test_optional_config_fields_inherit_without_mutation(key, value):
    source = {key: value}
    assert normalize_semantic_config(source) == {}
    assert source == {key: value}


@pytest.mark.parametrize("key", ["max_library_size", "top_k", "max_iter"])
@pytest.mark.parametrize("value", [True, -1, 0.5, "2", float("inf")])
def test_bad_integer_config_rejected_before_fit(key, value):
    with pytest.raises(ValueError, match=key):
        MySRRegressor(semantic_backprop={key: value})


@pytest.mark.parametrize("key", ["fitter", "library_builder"])
@pytest.mark.parametrize("value", [0, False, [], lambda: None, ""])
def test_callbacks_use_julia_source(key, value):
    with pytest.raises(TypeError, match=key):
        MySRRegressor(semantic_backprop={key: value})


@pytest.mark.parametrize(
    "key", ["weight_semantic_backprop", "weight_semantic_crossover"]
)
@pytest.mark.parametrize("value", [-1, True, "0.5", float("nan"), float("inf"), None])
def test_bad_weights_rejected_globally(key, value):
    with pytest.raises((TypeError, ValueError), match=key):
        MySRRegressor(**{key: value})


@pytest.mark.parametrize(
    "key", ["weight_semantic_backprop", "weight_semantic_crossover"]
)
@pytest.mark.parametrize("value", [-1, True, "0.5", float("nan"), float("inf")])
def test_bad_profile_weights_rejected(key, value):
    with pytest.raises((TypeError, ValueError), match=key):
        MySRRegressor(populations=2, population_profiles=profiles(**{key: value}))


@pytest.mark.parametrize("value", [[], True, "library", 1])
def test_config_must_be_mapping(value):
    with pytest.raises(TypeError, match="semantic_backprop"):
        MySRRegressor(semantic_backprop=value)


@pytest.mark.parametrize("value", ["x0", [""], [0], np.eye(2)])
def test_library_requires_expression_strings(value):
    with pytest.raises((TypeError, ValueError), match="library"):
        MySRRegressor(semantic_backprop={"library": value})


@pytest.mark.parametrize("value", [-1, True, "0.01", float("inf"), float("nan")])
def test_invalid_sparsity_threshold(value):
    with pytest.raises((TypeError, ValueError), match="lambda_"):
        MySRRegressor(semantic_backprop={"lambda_": value})


@pytest.mark.parametrize(
    "key,value",
    [
        ("unknown", 1),
        ("mutation_strategy", "other"),
        ("library_mode", "other"),
        ("max_library_size", 0),
        ("max_iter", 0),
    ],
)
def test_invalid_semantic_config_fields(key, value):
    with pytest.raises(ValueError, match=key):
        MySRRegressor(semantic_backprop={key: value})


@pytest.mark.parametrize(
    "key",
    ["semantic_backprop", "weight_semantic_backprop", "weight_semantic_crossover"],
)
def test_profile_none_is_inheritance(key):
    assert key not in normalize_profiles(profiles(**{key: None}), 2)[0]


@pytest.mark.parametrize("key", sorted(SEMANTIC_DEFAULTS))
def test_nested_profile_none_inherits_and_keeps_original_mapping(key):
    source = profiles(semantic_backprop={key: None})
    original = copy.deepcopy(source)
    assert normalize_profiles(source, 2)[0]["semantic_backprop"] == {}
    assert source == original


def test_clone_pickle_and_sklearn_routes():
    source = {"library": ["x0*x0"], "max_iter": 4, "library_mode": "replace"}
    model = MySRRegressor(
        semantic_backprop=source,
        weight_semantic_backprop=0.1,
        weight_semantic_crossover=0.2,
        populations=2,
        population_profiles=profiles(semantic_backprop={"lambda_": 0.2}),
    )
    expected = copy.deepcopy(model.get_params())
    assert clone(model).get_params() == expected
    assert pickle.loads(pickle.dumps(model)).get_params() == expected
    assert source == expected["semantic_backprop"]
    assert len(inspect.signature(MySRRegressor).parameters) - 1 == 174


@pytest.mark.parametrize("config", [None, {}, {"max_iter": None}])
def test_default_configuration_preserves_legacy_options(tmp_path, config):
    x = np.arange(8, dtype=np.float32).reshape(-1, 1)
    model = small_model(tmp_path, semantic_backprop=config).fit(x, x[:, 0])
    assert not jl.seval("o -> hasproperty(o,:semantic_backprop)")(model.julia_options_)
    assert mutation_table(model.julia_options_) == mutation_table(SR.Options())


@pytest.mark.parametrize("key,value", list(SEMANTIC_DEFAULTS.items()))
def test_config_fields_merge_per_profile(tmp_path, key, value):
    overrides = {
        "mutation_strategy": "library",
        "library": ["x0*x0"],
        "library_mode": "replace",
        "library_builder": 'ctx -> ["x0"]',
        "fitter": "(target, library, ctx) -> nothing",
        "max_library_size": 12,
        "top_k": 0,
        "lambda_": 0.2,
        "max_iter": 2,
    }
    x = np.arange(8, dtype=np.float32).reshape(-1, 1)
    model = small_model(
        tmp_path,
        populations=2,
        semantic_backprop={"max_iter": 7, "library": ["x0"]},
        population_profiles=profiles(semantic_backprop={key: overrides[key]}),
    ).fit(x, x[:, 0])
    local, inherited = [
        SR.profiled_options(model.julia_options_, i).semantic_backprop for i in (1, 2)
    ]
    expected = overrides[key]
    actual = getattr(local, key)
    if key in {"mutation_strategy", "library_mode"}:
        actual = str(actual)
    elif key == "library":
        actual = list(actual)
    assert actual == expected
    assert inherited.max_iter == 7
    assert list(inherited.library) == ["x0"]
    if key != "max_iter":
        assert local.max_iter == 7


@pytest.mark.parametrize("key", ["fitter", "library_builder"])
@pytest.mark.parametrize("override", [None, "builtin"])
def test_profile_can_inherit_or_reset_a_callback(tmp_path, key, override):
    source = (
        "ctx -> []" if key == "library_builder" else "(target, library, ctx) -> nothing"
    )
    x = np.arange(8, dtype=np.float32).reshape(-1, 1)
    model = small_model(
        tmp_path,
        populations=2,
        semantic_backprop={key: source},
        population_profiles=profiles(semantic_backprop={key: override}),
    ).fit(x, x[:, 0])
    actual = getattr(
        SR.profiled_options(model.julia_options_, 1).semantic_backprop, key
    )
    assert actual == (source if override is None else None)


@pytest.mark.parametrize("parallelism", ["serial", "multithreading", "multiprocessing"])
def test_actual_semantic_search_fresh_process_and_warm_start(tmp_path, parallelism):
    x = np.linspace(-1, 1, 20, dtype=np.float32).reshape(-1, 1)
    source = {
        "mutation_strategy": "library",
        "library": ["x0", "x0*x0"],
        "library_builder": 'ctx -> [string(ctx.variable_names[1], " + 1")]',
        "fitter": "(target, library, ctx) -> isempty(library.terms) ? nothing : copy(library.terms[argmin([sum(abs2, library.evaluated_terms[:,i] .- target) for i in axes(library.evaluated_terms,2)])])",
    }
    model = small_model(
        tmp_path,
        niterations=2,
        populations=2,
        semantic_backprop=source,
        weight_semantic_backprop=10.0,
        weight_semantic_crossover=10.0,
        population_profiles=profiles(
            semantic_backprop={"library": ["x0*x0 + 1"]}, weight_semantic_backprop=0.0
        ),
        parallelism=parallelism,
        deterministic=parallelism == "serial",
        procs=2 if parallelism == "multiprocessing" else None,
        warm_start=True,
    ).fit(x, x[:, 0] ** 2 + 1)
    assert np.isfinite(model.predict(x)).all()
    local, inherited = [SR.profiled_options(model.julia_options_, i) for i in (1, 2)]
    assert (
        local.weight_semantic_backprop == 0.0
        and inherited.weight_semantic_backprop == 10.0
    )
    assert (
        local.semantic_backprop.max_iter == inherited.semantic_backprop.max_iter == 10
    )
    path = tmp_path / "semantic.pkl"
    path.write_bytes(pickle.dumps(model))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pickle,sys,numpy as np
from mysr import SymbolicRegression as SR
m=pickle.load(open(sys.argv[1],'rb'));x=np.linspace(-1,1,20,dtype=np.float32).reshape(-1,1)
assert np.isfinite(m.predict(x)).all()
m.niterations=1;m.fit(x,x[:,0]**2+1)
assert SR.profiled_options(m.julia_options_,2).weight_semantic_backprop==10.0
assert np.isfinite(m.predict(x)).all()
""",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    prediction = model.predict(x).copy()
    stream = model.julia_options_stream_.copy()
    model.population_profiles[0]["semantic_backprop"]["max_iter"] = 11
    with pytest.raises(Exception, match="semantic_backprop"):
        model.fit(x, x[:, 0] ** 2 + 1)
    np.testing.assert_array_equal(model.predict(x), prediction)
    np.testing.assert_array_equal(model.julia_options_stream_, stream)


@pytest.mark.parametrize("precision", [32, 64])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("multioutput", [False, True])
def test_semantic_controls_with_precision_weights_and_expression_loss(
    tmp_path, precision, weighted, multioutput
):
    dtype = np.float32 if precision == 32 else np.float64
    x = np.linspace(-1, 1, 12, dtype=dtype).reshape(-1, 1)
    y = (
        np.column_stack([x[:, 0] ** 2 + 1, 2 * x[:, 0] + 1])
        if multioutput
        else x[:, 0] ** 2 + 1
    )
    weights = np.arange(1, 13, dtype=dtype) if weighted else None
    if weighted and multioutput:
        weights = np.column_stack([weights, weights[::-1]])
    model = small_model(
        tmp_path,
        niterations=1,
        populations=2,
        precision=precision,
        semantic_backprop={
            "mutation_strategy": "library",
            "max_library_size": 16,
            "top_k": 2,
        },
        weight_semantic_backprop=0.5,
        weight_semantic_crossover=0.5,
        loss_function="""function semantic_api_expression_loss(expr, data, options)
                            p, valid = eval_tree_array(expr, data.X, options)
                            valid || return Inf
                            residual = (p .- data.y).^2
                            data.weights === nothing && return sum(residual)/length(residual)
                            return sum(residual .* data.weights)/sum(data.weights)
                        end""",
    ).fit(x, y, weights=weights)
    prediction = model.predict(x)
    assert prediction.shape == y.shape
    assert np.isfinite(prediction).all()
    selected = model.get_best()
    if multioutput:
        for i, row in enumerate(selected):
            expected = np.average(
                (prediction[:, i] - y[:, i]) ** 2,
                weights=weights[:, i] if weighted else None,
            )
            np.testing.assert_allclose(row.loss, expected, rtol=2e-5, atol=2e-5)
    else:
        expected = np.average((prediction - y) ** 2, weights=weights)
        np.testing.assert_allclose(selected.loss, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("parallelism", ["serial", "multiprocessing"])
def test_semantic_libraries_obey_afe_profile_visibility(tmp_path, parallelism):
    rng = np.random.RandomState(41)
    x = rng.uniform(-2, 2, (320, 3))
    y = np.sin(x[:, 0]) + x[:, 1] ** 2
    entries = [
        {"name": "raw", "share": 0.5, "forbidden_features": ["noise"]},
        {"name": "generated", "share": 0.5, "afe": True},
    ]
    model = small_model(
        tmp_path,
        niterations=2,
        populations=2,
        unary_operators=["sin"],
        population_profiles=entries,
        auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(
            surrogate_engine=SurrogateEngineConfig(enabled=False),
            feat_engine=FEATEngineConfig(
                enabled=True,
                population_size=16,
                generations=4,
                max_evaluations=100,
                max_depth=2,
                max_bundle_size=3,
                max_seed_nodes=48,
            ),
        ),
        semantic_backprop={
            "library_builder": "ctx -> copy(ctx.variable_names)",
            "mutation_strategy": "library",
            "max_library_size": 32,
            "top_k": 2,
        },
        weight_semantic_backprop=1.0,
        weight_semantic_crossover=1.0,
        parallelism=parallelism,
        deterministic=parallelism == "serial",
        procs=2 if parallelism == "multiprocessing" else None,
        random_state=41,
    ).fit(x, y, variable_names=["a", "b", "noise"])
    assert model.engineered_feature_names_
    assert np.isfinite(model.predict(x[:12])).all()
    assert jl.seval("""(state, options) -> all(enumerate(state[1][1])) do (i,pop)
        local_options=MySRCore.profiled_options(options,i)
        all(m -> MySRCore.SymbolicRegression.CoreModule.OptionsStructModule.feature_scope_valid(m.tree,local_options),pop.members)
    end""")(model.julia_state_, model.julia_options_)
