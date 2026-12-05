"""Sparse proxy losses, residual reuse, raw initialization and compatibility."""

import copy
import pickle
from dataclasses import fields, replace

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.utils import check_random_state

import mysr._feature_initialization as initialization
from mysr import MySRRegressor
from mysr._feat_sparse_proxy import score
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureComplexitySpec,
    FeatureDimensionSpec,
    FeatureNode,
    coerce_feature_engineering_config,
)
from mysr.julia_helpers import jl_array
from mysr.julia_import import jl


def config(**changes):
    return replace(
        FEATEngineConfig(
            enabled=True,
            proxy_model="sparse_affine",
            population_size=4,
            generations=2,
            max_evaluations=48,
            max_seed_nodes=24,
            max_bundle_size=3,
            max_generated_features=3,
            max_depth=2,
            unary_operators=("sin", "square"),
            binary_operators=("add", "mul"),
            evolution_reserve=8,
        ),
        **changes,
    )


def private_engine(scale=1.0):
    X = np.random.default_rng(19771).normal(size=(100, 8))
    y = 0.4 * X[:, 0] - 0.3 * X[:, 1] + 0.2
    X = X * scale
    engine = FEATLikeFeatureEngineer(config(), random_state=19773)
    engine.n_features_in_ = 8
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(8)
    engine.dimension_spec_ = None
    for name, indices in (
        ("train", slice(0, 60)),
        ("construction", slice(60, 80)),
        ("validation", slice(80, 100)),
    ):
        setattr(engine, "_values_" + name, X[indices])
        setattr(engine, "_target_" + name, y[indices])
    engine._evaluation_cache = {}
    engine._evaluations = 0
    return engine, X, y


def forbid(*args, **kwargs):
    raise AssertionError("Unexpected regression fit or prediction")


@pytest.mark.parametrize(
    "name,value",
    [
        ("proxy_model", True),
        ("proxy_model", None),
        ("proxy_max_terms", True),
        ("proxy_max_terms", 1.5),
        ("proxy_max_complexity", True),
        ("proxy_max_complexity", None),
    ],
)
def test_proxy_configuration_types(name, value):
    with pytest.raises(TypeError, match=name):
        FEATLikeFeatureEngineer._validate_config(config(**{name: value}))


@pytest.mark.parametrize(
    "name,value",
    [
        ("proxy_model", "unknown"),
        ("proxy_max_terms", 0),
        ("proxy_max_terms", -1),
        ("proxy_max_complexity", 0),
        ("proxy_max_complexity", -1),
    ],
)
def test_proxy_configuration_values(name, value):
    with pytest.raises(ValueError, match=name):
        FEATLikeFeatureEngineer._validate_config(config(**{name: value}))


def test_new_fields_append_and_legacy_pickle_defaults_to_ridge():
    names = [f.name for f in fields(FEATEngineConfig)]
    start = names.index("proxy_model")
    assert names[start:start + 3] == ["proxy_model", "proxy_max_terms", "proxy_max_complexity"]
    assert names.index("parameterized_trig_budget") > start + 2
    old = FEATEngineConfig()
    args = [getattr(old, name) for name in names[:-3]]
    assert FEATEngineConfig(*args).proxy_model == "ridge"
    for name in names[-3:]:
        old.__dict__.pop(name)
    restored = pickle.loads(pickle.dumps(old))
    assert (
        restored.proxy_model,
        restored.proxy_max_terms,
        restored.proxy_max_complexity,
    ) == ("ridge", 3, 18)
    FEATLikeFeatureEngineer._validate_config(restored)
    nested = coerce_feature_engineering_config(
        {"feat_engine": {"proxy_model": "sparse_affine"}}
    )
    assert nested.feat_engine.proxy_model == "sparse_affine"


@pytest.mark.parametrize("scale", [1.0, 1e-160, 1e160])
def test_proxy_predictions_losses_coefficients_and_private_residual(scale, monkeypatch):
    monkeypatch.setattr(Ridge, "fit", forbid)
    monkeypatch.setattr(Pipeline, "fit", forbid)
    engine, _, _ = private_engine(scale)
    original = pickle.dumps(np.random.get_state())
    cnmse, vnmse, coefficients, errors = score(
        engine,
        (),
        engine._values_train,
        engine._values_construction,
        engine._values_validation,
        capture_training_residual=True,
    )
    assert cnmse < 1e-24 and vnmse < 1e-24 and np.isfinite(coefficients).all()
    cached = engine._sparse_proxy_models_[()]["model"]
    prediction = initialization.predict_affine(cached, engine._values_construction)
    expected = (prediction - engine._target_construction) ** 2 / np.var(
        engine._target_construction
    )
    np.testing.assert_array_equal(errors, expected)
    np.testing.assert_allclose(engine._screen_training_residual_, 0, atol=1e-13)
    assert engine._sparse_proxy_work_["small_affine_solves"] <= 3
    assert pickle.dumps(np.random.get_state()) == original


def test_validation_targets_do_not_select_the_head():
    a, _, _ = private_engine()
    b = copy.deepcopy(a)
    b._target_validation = np.full(20, 100.0)
    for engine in (a, b):
        engine._raw_baseline()
    assert a._sparse_proxy_models_[()]["model"] == b._sparse_proxy_models_[()]["model"]
    assert (
        a._sparse_proxy_models_[()]["validation_nmse"]
        != b._sparse_proxy_models_[()]["validation_nmse"]
    )


def test_constant_training_target_has_an_intercept_fallback():
    engine, _, _ = private_engine()
    engine._target_train = np.ones(60)
    engine._raw_baseline()
    cached = engine._sparse_proxy_models_[()]["model"]
    assert cached == {"indices": [], "coefficients": [], "intercept": 1.0}
    assert engine._sparse_proxy_work_["intercept_fallbacks"] == 1
    assert engine._sparse_proxy_work_["small_affine_solves"] == 0


def test_evaluated_bundle_residual_is_reused_without_refitting(monkeypatch):
    engine, _, _ = private_engine()
    engine._raw_baseline()
    base = engine._evaluate_nodes((FeatureNode("sin", (FeatureNode.variable(0),)),), 0)
    assert base.rejection_reason is None
    before = engine._sparse_proxy_work_["small_affine_solves"]
    monkeypatch.setattr(initialization, "fit_affine", forbid)
    candidates = [
        FeatureNode("sin", (FeatureNode.variable(2),)),
        FeatureNode("square", (FeatureNode.variable(3),)),
    ]
    ordered = engine._residual_candidate_order(base, candidates)
    assert len(ordered) == 2 and engine._sparse_proxy_work_["residual_cache_hits"] == 1
    assert engine._sparse_proxy_work_["small_affine_solves"] == before
    engine._sparse_proxy_models_.pop(base.signature)
    assert engine._residual_candidate_order(base, candidates) is candidates
    assert engine._sparse_proxy_work_["residual_cache_misses"] == 1


@pytest.mark.parametrize("seed", [19781, 19783])
def test_complete_three_feature_search_uses_cached_sparse_residuals(seed, monkeypatch):
    monkeypatch.setattr(Ridge, "fit", forbid)
    monkeypatch.setattr(Pipeline, "fit", forbid)
    X = np.random.default_rng(seed).uniform(-2, 2, (100, 4))
    y = np.sin(X[:, 0]) + 0.4 * X[:, 1] ** 2 + 0.2 * np.sin(X[:, 2])
    engine = FEATLikeFeatureEngineer(config(), random_state=seed + 1).fit(X, y)
    work = engine.report_["proxy_work"]
    assert work["residual_cache_hits"] > 0 and work["residual_cache_misses"] == 0
    grouped = work.get("preferred_group_work", {})
    # Generated bundles add at most one bounded alternative per proxy call;
    # keep the original greedy-prefix limit separately accountable.
    assert work["small_affine_solves"]-grouped.get("successful_solves", 0) <= 3 * (engine.report_["evaluations"] + 1)
    assert grouped.get("attempts", 0) <= work["proxy_calls"]
    assert grouped.get("successful_solves", 0)+grouped.get("failed_solves", 0) == grouped.get("attempts", 0)
    assert not hasattr(engine, "_node_support_cache_")
    assert np.isfinite(engine.transform(X)).all()
    restored = pickle.loads(pickle.dumps(engine))
    np.testing.assert_array_equal(restored.transform(X), engine.transform(X))


def test_dimension_rejection_happens_before_sparse_solving():
    engine, _, _ = private_engine()
    engine.dimension_spec_ = FeatureDimensionSpec(
        input_dimensions=((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),) + ((0.0,) * 7,) * 7,
        target_dimension=None,
        policy="compatible",
    )
    engine._raw_baseline()
    before = engine._sparse_proxy_work_["small_affine_solves"]
    item = engine._evaluate_nodes((FeatureNode("sin", (FeatureNode.variable(0),)),), 0)
    assert item.rejection_reason == "dimension_constraint"
    assert engine._sparse_proxy_work_["small_affine_solves"] == before


def test_disabled_sparse_engine_performs_no_proxy_work():
    engine = FEATLikeFeatureEngineer(config(enabled=False)).fit(None, None)
    assert engine.report_["status"] == "disabled"
    assert engine.report_["proxy_work"]["small_affine_solves"] == 0


def raw_report(engine):
    c, v = engine._raw_baseline()
    engine.report_ = {"baseline_construction_nmse": c, "baseline_validation_nmse": v}


def test_raw_seed_reuses_private_head_and_refits_full_training_once(monkeypatch):
    engine, X, y = private_engine()
    raw_report(engine)
    cached = copy.deepcopy(engine._sparse_proxy_models_[()])
    monkeypatch.setattr(initialization, "sparse_head", forbid)
    report = initialization.build_raw_seed(
        engine, X, y, [f"x{i}" for i in range(8)], [1.0] * 8, max_terms=3, maxsize=18
    )
    assert report["status"] == "proposed" and report["reused_sparse_proxy_head"]
    assert report["linear_solve_calls"] == 1
    assert report["reused_proxy_linear_solve_calls"] <= 3
    assert report["validation_reference"] == "training_mean_constant"
    assert engine._sparse_proxy_models_[()] == cached
    np.testing.assert_allclose(
        initialization.predict_affine(report["head"], X), y, atol=1e-12
    )


def test_raw_seed_validation_gate_precedes_full_refit(monkeypatch):
    engine, _, _ = private_engine()
    raw_report(engine)
    engine._target_validation = np.full(20, np.mean(engine._target_train))
    monkeypatch.setattr(initialization, "fit_affine", forbid)
    report = initialization.build_raw_seed(
        engine,
        None,
        None,
        [f"x{i}" for i in range(8)],
        [1.0] * 8,
        max_terms=3,
        maxsize=18,
    )
    assert report["status"] == "skipped"
    assert report["reason"] == "insufficient_constant_baseline_validation_improvement"
    assert report["linear_solve_calls"] == 0


@pytest.mark.parametrize("max_terms,maxsize", [(1, 18), (3, 5)])
def test_raw_seed_cache_respects_native_limits(max_terms, maxsize):
    engine, X, y = private_engine()
    raw_report(engine)
    report = initialization.build_raw_seed(
        engine,
        X,
        y,
        [f"x{i}" for i in range(8)],
        [1.0] * 8,
        max_terms=max_terms,
        maxsize=maxsize,
    )
    assert not report["reused_sparse_proxy_head"]
    if report["status"] == "proposed":
        assert len(report["head"]["indices"]) <= max_terms
        assert report["proposed_complexity"] <= maxsize


def test_raw_sparse_seed_passes_actual_native_preview():
    engine, X, y = private_engine()
    raw_report(engine)
    names = [f"x{i}" for i in range(8)]
    report = initialization.build_raw_seed(
        engine, X, y, names, [1.0] * 8, max_terms=3, maxsize=18
    )
    options = jl.seval("MySRCore.Options(binary_operators=(+,*), maxsize=18)")
    guesses = initialization.native_seed_guesses(
        jl, jl_array, jl_array(X.T), names, options, {2: ["+", "*"]}, report
    )
    assert guesses == report["formulas"] and report["status"] == "accepted"
    assert (
        report["native_complexity"] <= 18 and report["native_preview_evaluations"] == 1
    )


@pytest.mark.parametrize("mode", ["on", "off", "ridge", "guesses", "rnn", "profiles"])
def test_public_raw_initialization_preserves_explicit_controls(mode):
    X = np.random.default_rng(19791).uniform(-2, 2, (128, 6))
    y = 1.2 * X[:, 0] - 0.4 * X[:, 1] + 0.7
    feat = config(
        max_bundle_size=2,
        max_generated_features=2,
        generations=1,
        max_evaluations=16,
        max_seed_nodes=12,
        evolution_reserve=0,
        seed_search=mode != "off",
        proxy_model="ridge" if mode == "ridge" else "sparse_affine",
    )
    controls = (
        {"guesses": ["a"]}
        if mode == "guesses"
        else (
            {"rnn_gpsr_seeding": True}
            if mode == "rnn"
            else (
                {
                    "population_profiles": [
                        {"name": "generated", "share": 1.0, "afe": True}
                    ]
                }
                if mode == "profiles"
                else {}
            )
        )
    )
    model = MySRRegressor(
        auto_feature_engineering=True,
        feature_engineering_config={
            "surrogate_engine": {"enabled": False},
            "feat_engine": feat,
        },
        **controls,
    )
    model.nout_ = 1
    model._fit_auto_feature_engineering(
        X, y, np.array(list("abcdef")), None, None, None, check_random_state(19793)
    )
    report = model.feature_engineering_report_.get("search_initialization")
    assert model.engineered_feature_names_ == []
    if mode == "off":
        assert report is None
    elif mode == "on":
        assert report["status"] == "proposed" and report["source"] == "raw_sparse_proxy"
        assert report["reused_sparse_proxy_head"] and report["linear_solve_calls"] == 1
    else:
        expected = {
            "ridge": "no_accepted_feat_features",
            "guesses": "explicit_user_guesses",
            "rnn": "rnn_seeding_enabled",
            "profiles": "population_profiles_enabled",
        }
        assert report["status"] == "skipped" and report["reason"] == expected[mode]
