"""Optional early access to screened products under a small seed budget."""

import pickle
from dataclasses import replace

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureComplexitySpec,
    coerce_feature_engineering_config,
)

MODE = "screened_interleaved"


def _config(**changes):
    return replace(
        FEATEngineConfig(
            enabled=True,
            population_size=4,
            generations=2,
            max_evaluations=32,
            max_seed_nodes=24,
            max_depth=2,
            max_bundle_size=2,
            max_generated_features=2,
            unary_operators=("sin", "square"),
            binary_operators=("add", "mul"),
            seed_layout=MODE,
            seed_screen_budget=64,
            evolution_reserve=8,
        ),
        **changes,
    )


def _data(width=64):
    return np.random.default_rng(19671).uniform(-2, 2, (96, width))


def _engine(values, **changes):
    engine = FEATLikeFeatureEngineer(_config(**changes), random_state=19261)
    engine.n_features_in_ = values.shape[1]
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(values.shape[1])
    engine.dimension_spec_ = None
    engine._values_train = values[:64]
    engine._screen_training_residual_ = np.sin(values[:64, 0]) * values[:64, 1]
    return engine


@pytest.mark.parametrize(
    "mode", ["legacy", "balanced", "round_robin", "screened", MODE]
)
def test_supported_modes_validate_without_changing_the_default(mode):
    FEATLikeFeatureEngineer._validate_config(_config(seed_layout=mode))
    assert FEATEngineConfig().seed_layout == "legacy"


def test_nested_configuration_and_pickle_preserve_the_new_mode():
    nested = coerce_feature_engineering_config({"feat_engine": {"seed_layout": MODE}})
    assert pickle.loads(pickle.dumps(nested.feat_engine)).seed_layout == MODE
    FEATLikeFeatureEngineer._validate_config(nested.feat_engine)
    with pytest.raises(ValueError, match="seed_layout"):
        FEATLikeFeatureEngineer._validate_config(_config(seed_layout=MODE + "_bad"))


def test_disabled_engine_reports_that_the_explicit_layout_did_not_run():
    engine = FEATLikeFeatureEngineer(_config(enabled=False)).fit(None, None)
    assert engine.report_["status"] == "disabled"
    assert engine.report_["seed_layout"] == {
        "requested": MODE,
        "effective": "not_run",
    }
    assert not hasattr(engine, "_node_support_cache_")


@pytest.mark.parametrize("width", [8, 64, 256])
@pytest.mark.parametrize("budget", [1, 8, 64])
def test_products_reach_the_singleton_prefix_with_bounded_proxy_work(width, budget):
    values = _data(width)
    engine = _engine(values, seed_screen_budget=budget)
    a, b = np.random.RandomState(19261), np.random.RandomState(19261)
    engine._make_legacy_seed_nodes(values, a)
    nodes = engine._make_seed_nodes(values, b)
    assert pickle.dumps(a.get_state()) == pickle.dumps(b.get_state())
    report = engine._seed_layout_info_
    assert report["effective"] == MODE and report["mixed_seed_count"] > 0
    assert report["screening"]["considered"] <= budget
    assert report["screening"]["additional_regression_fits"] == 0
    assert len(nodes) == len({n.signature for n in nodes}) <= 24
    assert any(n.operator == "mul" for n in nodes[:4])
    assert all(n.depth <= 2 for n in nodes)
    if budget == 64:
        expected = np.sin(values[:64, 0]) * values[:64, 1]
        assert any(
            np.array_equal(node.evaluate(values[:64]), expected) for node in nodes[:12]
        )


@pytest.mark.parametrize("slots", [1, 2, 4, 12, 24])
def test_library_limit_and_single_slot_fallback(slots):
    values = _data()
    engine = _engine(values, max_seed_nodes=slots)
    a, b = np.random.RandomState(19261), np.random.RandomState(19261)
    base = engine._make_legacy_seed_nodes(values, a)
    nodes = engine._make_seed_nodes(values, b)
    assert len(nodes) <= slots
    assert pickle.dumps(a.get_state()) == pickle.dumps(b.get_state())
    if slots == 1:
        assert nodes == base and engine._seed_layout_info_["effective"] == "legacy"
    else:
        assert engine._seed_layout_info_["mixed_seed_count"] > 0


def test_ranking_does_not_read_holdout_arrays_or_targets():
    values = _data()
    engine = _engine(values)
    expected = engine._make_seed_nodes(values, np.random.RandomState(19261))
    engine._values_construction = engine._values_validation = object()
    engine._target_construction = engine._target_validation = object()
    actual = engine._make_seed_nodes(values, np.random.RandomState(19261))
    assert actual == expected
    assert (
        engine._seed_layout_info_["screening"]["target_source"]
        == "private_training_residual"
    )


@pytest.mark.parametrize("kind", ["missing", "nonfinite", "zero", "constant"])
def test_unusable_training_residual_returns_the_original_library(kind):
    values = _data()
    engine = _engine(values)
    if kind == "missing":
        del engine._screen_training_residual_
    else:
        engine._screen_training_residual_ = np.full(
            64, {"nonfinite": np.nan, "zero": 0, "constant": 1}[kind]
        )
    a, b = np.random.RandomState(19261), np.random.RandomState(19261)
    assert engine._make_seed_nodes(values, a) == engine._make_legacy_seed_nodes(
        values, b
    )
    assert engine._seed_layout_info_["effective"] == "legacy"


@pytest.mark.parametrize(
    "changes",
    [{"binary_operators": ("add",)}, {"max_depth": 1}, {"unary_operators": ()}],
)
def test_unavailable_grammar_falls_back(changes):
    values = _data()
    engine = _engine(values, **changes)
    a, b = np.random.RandomState(19261), np.random.RandomState(19261)
    assert engine._make_seed_nodes(values, a) == engine._make_legacy_seed_nodes(
        values, b
    )
    assert engine._seed_layout_info_["effective"] == "legacy"


def test_raw_baseline_reuses_one_fit_and_one_extra_training_prediction(monkeypatch):
    values = _data()
    engine = _engine(values)
    target = np.sin(values[:, 0]) * values[:, 1]
    engine._values_construction, engine._values_validation = values[64:80], values[80:]
    engine._target_train, engine._target_construction, engine._target_validation = (
        target[:64],
        target[64:80],
        target[80:],
    )
    original_fit, original_predict = Pipeline.fit, Pipeline.predict
    counters = {"fit": 0, "predict": 0}

    def fit(self, *args, **kwargs):
        counters["fit"] += 1
        return original_fit(self, *args, **kwargs)

    def predict(self, *args, **kwargs):
        counters["predict"] += 1
        return original_predict(self, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", fit)
    monkeypatch.setattr(Pipeline, "predict", predict)
    engine._raw_baseline()
    assert counters == {"fit": 1, "predict": 3}
    assert engine._screen_training_predictions_ == 1


@pytest.mark.parametrize("rejection", ["dimension", "numeric"])
def test_rejected_products_do_not_enter_the_library(monkeypatch, rejection):
    values = _data()
    engine = _engine(values)
    base = engine._make_legacy_seed_nodes(values, np.random.RandomState(19261))
    if rejection == "dimension":
        monkeypatch.setattr(
            engine, "_dimension_check", lambda node: (False, "constraint")
        )
    else:
        engine.config = replace(engine.config, max_abs_value=1e-20)
    assert engine._screen_seed_nodes(base, values) == base
    assert engine._seed_layout_info_["screening"]["supported"] == 0


@pytest.mark.parametrize("seed", [19261, 19262, 19263])
def test_complete_fit_preserves_budgets_raw_columns_and_rng(seed):
    values = _data(16)
    target = np.sin(values[:, 0]) * values[:, 1] + 0.3 * values[:, 2]
    before = pickle.dumps(np.random.get_state())
    engine = FEATLikeFeatureEngineer(_config(), random_state=seed).fit(values, target)
    transformed = engine.transform(values)
    assert np.array_equal(transformed[:, :16], values)
    assert engine.report_["evaluations"] <= 32
    assert engine.report_["seed_layout"]["effective"] == MODE
    assert engine.report_["seed_layout"]["screening"]["considered"] <= 64
    assert not hasattr(engine, "_node_support_cache_")
    assert pickle.dumps(np.random.get_state()) == before
