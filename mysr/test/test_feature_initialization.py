"""Training-only sparse initialization, native legality and opt-in boundaries."""
from dataclasses import fields
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.utils import check_random_state

from mysr import MySRRegressor
from mysr._feature_initialization import build_seed, native_seed_guesses, predict_affine, sparse_head
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import FEATEngineConfig, FeatureEngineeringConfig, SurrogateEngineConfig
from mysr.julia_helpers import jl_array
from mysr.julia_import import jl


@pytest.mark.parametrize("scale", [1.0, 1e-160, 1e160])
def test_affine_head_preserves_units_and_intercept(scale):
    rng = np.random.default_rng(19101)
    X = rng.normal(size=(80, 4)) + [3, -2, 1, 4]
    V = rng.normal(size=(48, 4)) + [3, -2, 1, 4]
    coefficients = np.array([1.4, -2.1, 0, .3])
    y, target = 4.2 + X @ coefficients, 4.2 + V @ coefficients
    head = sparse_head(X*scale, y, V*scale, target, complexities=[1]*4)
    np.testing.assert_allclose(predict_affine(head["selected"], V*scale), target, rtol=1e-12, atol=1e-12)
    assert set(head["selected"]["indices"]) == {0, 1, 3}
    assert head["linear_solve_calls"] <= 3


@pytest.mark.parametrize("separation", [.01, .0001])
def test_conditional_gain_finds_nearly_collinear_terms(separation):
    rng = np.random.default_rng(19102)
    X, V = rng.normal(size=(120, 4)), rng.normal(size=(64, 4))
    X[:, 1] = X[:, 0] + separation*X[:, 1]
    V[:, 1] = V[:, 0] + separation*V[:, 1]
    y, target = 2*X[:, 0]-3*X[:, 1]+.7, 2*V[:, 0]-3*V[:, 1]+.7
    head = sparse_head(X, y, V, target, complexities=[1]*4, max_terms=2)
    assert set(head["selected"]["indices"]) == {0, 1}
    np.testing.assert_allclose(predict_affine(head["selected"], V), target, rtol=1e-10, atol=1e-10)


def test_duplicate_constant_and_size_guards():
    rng = np.random.default_rng(19103)
    x = rng.normal(size=80)
    X = np.column_stack([x, x, np.ones(len(x))])
    head = sparse_head(X, 2*x+1, X, 2*x+1, complexities=[1]*3)
    assert head["selected"]["indices"] == [0]
    assert sparse_head(X, np.ones(len(x)), X, np.ones(len(x)), complexities=[1]*3)["selected"] is None
    assert sparse_head(X, x, X, x, complexities=[30]*3)["selected"] is None
    custom = sparse_head(X, x, X, x, complexities=[2]*3,
                         max_complexity=12, constant_cost=2, mul_cost=3, add_cost=4)
    assert custom["selected"] is None  # One coefficient term plus intercept costs 13.


@pytest.mark.parametrize("kind", ["nan", "few_rows", "shape", "negative_cost", "infinite_cost"])
def test_invalid_component_inputs_are_rejected(kind):
    X, y, costs = np.ones((8, 2)), np.arange(8, dtype=float), [1, 1]
    if kind == "nan":
        X[0, 0] = np.nan
    elif kind == "few_rows":
        X, y = X[:2], y[:2]
    elif kind == "shape":
        y = y[:, None]
    elif kind == "negative_cost":
        costs = [-1, 1]
    else:
        costs = [np.inf, 1]
    with pytest.raises(ValueError):
        sparse_head(X, y, np.ones((8, 2)), np.arange(8), complexities=costs)


def _partitions():
    rng = np.random.default_rng(19104)
    X = rng.normal(size=(100, 3))
    y = 2*X[:, 0]+.3*X[:, 1]+1.2
    engine = SimpleNamespace(
        _values_train=X[:60], _target_train=y[:60],
        _values_construction=X[60:80], _target_construction=y[60:80],
        _values_validation=X[80:], _target_validation=y[80:],
        _nmse=FEATLikeFeatureEngineer._nmse,
        report_={"baseline_validation_nmse": 1.0}, config=FEATEngineConfig(),
    )
    return X, y, engine, SimpleNamespace(transform=lambda data: data)


def test_training_only_build_refits_in_original_units_and_preserves_state():
    X, y, engine, ensemble = _partitions()
    before = X.copy(), y.copy(), pickle.dumps(np.random.get_state())
    report = build_seed(ensemble, engine, X, y, ["a", "b", "c"], [1]*3, max_terms=3, maxsize=18)
    assert report["status"] == "proposed"
    assert report["linear_solve_calls"] <= 4
    np.testing.assert_allclose(predict_affine(report["head"], X), y, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(X, before[0])
    np.testing.assert_array_equal(y, before[1])
    assert pickle.dumps(np.random.get_state()) == before[2]
    assert pickle.loads(pickle.dumps(report)) == report


def test_validation_rejection_happens_before_full_training_refit():
    X, y, engine, ensemble = _partitions()
    engine._target_validation = np.full(20, 100.)
    report = build_seed(ensemble, engine, None, None, ["a", "b", "c"], [1]*3, max_terms=3, maxsize=18)
    assert report["status"] == "skipped"
    assert report["reason"] == "insufficient_internal_validation_improvement"
    assert report["formulas"] == [] and report["linear_solve_calls"] <= 3


@pytest.mark.parametrize("field,value", [
    ("seed_search", 1), ("seed_search", "yes"), ("seed_search", None),
    ("seed_max_terms", True), ("seed_max_terms", 1.5),
])
def test_initialization_configuration_requires_correct_types(field, value):
    with pytest.raises(TypeError, match=field):
        FEATLikeFeatureEngineer._validate_config(FEATEngineConfig(**{field: value}))


@pytest.mark.parametrize("value", [0, -1])
def test_initialization_configuration_requires_positive_budget(value):
    with pytest.raises(ValueError, match="seed_max_terms"):
        FEATLikeFeatureEngineer._validate_config(FEATEngineConfig(seed_max_terms=value))


def test_old_configuration_pickles_retain_disabled_defaults():
    config = FEATEngineConfig()
    config.__dict__.pop("seed_search")
    config.__dict__.pop("seed_max_terms")
    restored = pickle.loads(pickle.dumps(config))
    assert restored.seed_search is False and restored.seed_max_terms == 3
    FEATLikeFeatureEngineer._validate_config(restored)
    names = [f.name for f in fields(FEATEngineConfig)]
    start = names.index("seed_search")
    assert names[start:start + 3] == [
        "seed_search", "seed_max_terms", "seed_layout"
    ]


@pytest.mark.parametrize("mode", ["off", "on", "guesses", "rnn", "profiles", "no_features"])
def test_public_afe_preparation_respects_initialization_controls(mode):
    rng = np.random.default_rng(19105)
    X = rng.uniform(-1.5, 1.5, (128, 3))
    y = 2.1*np.sin(X[:, 0])+.7*X[:, 1]**2
    if mode == "no_features":
        y = 2*X[:, 0]+1
    feat = FEATEngineConfig(enabled=True, population_size=4, generations=1,
                           max_evaluations=24, max_seed_nodes=16, max_depth=2,
                           max_bundle_size=2, max_generated_features=2,
                           unary_operators=("sin", "square"), binary_operators=("add", "mul"),
                           seed_search=mode != "off")
    controls = {}
    if mode == "guesses":
        controls["guesses"] = ["a"]
    elif mode == "rnn":
        controls["rnn_gpsr_seeding"] = True
    elif mode == "profiles":
        controls["population_profiles"] = [{"name": "generated", "share": 1., "afe": True}]
    model = MySRRegressor(auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(
            surrogate_engine=SurrogateEngineConfig(enabled=False), feat_engine=feat), **controls)
    model.nout_ = 1
    names = np.array(["a", "b", "c"])
    model._fit_auto_feature_engineering(X, y, names, None, None, None, check_random_state(19106))
    initialization = model.feature_engineering_report_.get("search_initialization")
    if mode == "off":
        assert initialization is None
    elif mode == "on":
        assert initialization["status"] == "proposed"
        assert initialization["linear_solve_calls"] <= 4
        assert model.guesses is None
    else:
        reason = {"guesses": "explicit_user_guesses", "rnn": "rnn_seeding_enabled",
                  "profiles": "population_profiles_enabled",
                  "no_features": "no_accepted_feat_features"}[mode]
        assert initialization["status"] == "skipped" and initialization["reason"] == reason
        assert initialization["linear_solve_calls"] == 0
        assert model.guesses == controls.get("guesses")


def _report():
    return dict(status="proposed", required_features=["a", "b"],
                formulas=["(2.0*a)+(3.0*b)+(0.5)"], native_preview_evaluations=0)


@pytest.mark.parametrize("precision", [32, 64])
def test_native_preview_accepts_real_precision_and_charges_expanded_cost(precision):
    options = jl.seval("MySRCore.Options(binary_operators=(+,*), maxsize=18, complexity_of_variables=[1,2])")
    values = jl_array(np.array([[1, 2, 3], [2, 3, 4]], dtype=f"float{precision}"))
    report = _report()
    guesses = native_seed_guesses(jl, jl_array, values, np.array(["a", "b"]), options, {2: ["+", "*"]}, report)
    assert guesses == report["formulas"] and guesses is not report["formulas"]
    assert report["status"] == "accepted" and report["native_complexity"] == 10
    assert report["native_preview_evaluations"] == 1


def test_native_preview_rejects_illegal_expanded_cost():
    options = jl.seval("MySRCore.Options(binary_operators=(+,*), maxsize=18, complexity_of_variables=[100,2])")
    report = _report()
    result = native_seed_guesses(jl, jl_array, jl_array(np.ones((2, 8))), ["a", "b"], options,
                                 {2: ["+", "*"]}, report)
    assert result is None and report["reason"] == "native_constraints_or_domain"
    assert report["native_preview_evaluations"] == 1


@pytest.mark.parametrize("mode", ["removed_feature", "grammar", "already_skipped"])
def test_unusable_seed_is_not_forwarded_without_native_evaluation(mode):
    report = _report()
    names, operators = ["a", "b"], {2: ["+", "*"]}
    if mode == "removed_feature":
        names = ["a"]
    elif mode == "grammar":
        operators = {2: ["+"]}
    else:
        report["status"] = "skipped"
    assert native_seed_guesses(None, None, None, names, None, operators, report) is None
    assert report["native_preview_evaluations"] == 0
