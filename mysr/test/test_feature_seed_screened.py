"""Training-only product screening, bounded work and old configuration behavior."""

from dataclasses import fields, replace
import json
import pickle

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from mysr import MySRRegressor
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureComplexitySpec,
    FeatureNode,
    coerce_feature_engineering_config,
)


def _config(**changes):
    return replace(
        FEATEngineConfig(
            enabled=True,
            population_size=4,
            generations=4,
            max_evaluations=64,
            max_seed_nodes=24,
            max_depth=2,
            max_bundle_size=2,
            max_generated_features=2,
            unary_operators=("sin", "square"),
            binary_operators=("add", "mul"),
            seed_layout="screened",
        ),
        **changes,
    )


def _data(nfeatures=3):
    return np.random.default_rng(19500).uniform(-1.4, 1.4, (64, nfeatures))


def _engine(X, **changes):
    e = FEATLikeFeatureEngineer(_config(**changes), random_state=19212)
    e.n_features_in_ = X.shape[1]
    e.complexity_spec_ = FeatureComplexitySpec.from_user(X.shape[1])
    e.dimension_spec_ = None
    e._values_train = X[:32]
    e._screen_training_residual_ = np.sin(X[:32, -1]) * X[:32, -1]
    return e


@pytest.mark.parametrize("value", [None, True, False, 1.5, "16"])
def test_proxy_budget_rejects_non_integer_values(value):
    with pytest.raises(TypeError, match="seed_screen_budget"):
        FEATLikeFeatureEngineer._validate_config(_config(seed_screen_budget=value))


@pytest.mark.parametrize("value", [-1, 0])
def test_proxy_budget_must_be_positive(value):
    with pytest.raises(ValueError, match="seed_screen_budget"):
        FEATLikeFeatureEngineer._validate_config(_config(seed_screen_budget=value))


def test_appended_configuration_supports_old_positional_and_pickle_instances():
    config = FEATEngineConfig()
    names = [f.name for f in fields(config)]
    index = names.index("seed_screen_budget")
    assert names[index - 1] == "evolution_reserve"
    previous = [getattr(config, name) for name in names[:index]]
    assert FEATEngineConfig(*previous).seed_screen_budget == 256
    config.__dict__.pop("seed_screen_budget")
    restored = pickle.loads(pickle.dumps(config))
    assert restored.seed_screen_budget == 256
    FEATLikeFeatureEngineer._validate_config(restored)
    nested = coerce_feature_engineering_config(
        {"feat_engine": {"seed_layout": "screened", "seed_screen_budget": 8}}
    )
    FEATLikeFeatureEngineer._validate_config(nested.feat_engine)
    assert nested.feat_engine.seed_screen_budget == 8


@pytest.mark.parametrize("shift", range(6))
def test_diagonal_product_is_ranked_after_column_rotation(shift):
    X = np.roll(_data(6), shift, axis=1)
    e = _engine(X)
    nodes = e._make_seed_nodes(X, np.random.RandomState(19212))
    expected = FeatureNode(
        "mul", (FeatureNode("sin", (FeatureNode.variable(5),)), FeatureNode.variable(5))
    )
    products = [
        n for n in nodes if n.operator == "mul" and n.children[0].operator == "sin"
    ]
    assert expected in products and products[0] == expected
    assert len(nodes) == len({n.signature for n in nodes}) <= 24


def test_library_does_not_access_either_holdout_targets_or_inputs():
    X = _data()
    e = _engine(X)
    before = e._make_seed_nodes(X, np.random.RandomState(19212))
    e._target_construction = np.full(3, np.nan)
    e._target_validation = np.full(5, np.inf)
    e._values_construction = object()
    e._values_validation = object()
    after = e._make_seed_nodes(X, np.random.RandomState(19212))
    assert before == after
    assert (
        e._seed_layout_info_["screening"]["target_source"]
        == "private_training_residual"
    )


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("missing", "training_residual_unavailable"),
        ("nonfinite", "nonfinite_training_residual"),
        ("zero", "inactive_training_residual"),
        ("constant", "inactive_training_residual"),
    ],
)
def test_inactive_residual_retains_exact_legacy_library_and_rng(kind, reason):
    X = _data()
    e = _engine(X)
    if kind == "missing":
        del e._screen_training_residual_
    else:
        e._screen_training_residual_ = np.full(
            32, {"nonfinite": np.nan, "zero": 0, "constant": 1}[kind]
        )
    a, b = np.random.RandomState(19212), np.random.RandomState(19212)
    expected = e._make_legacy_seed_nodes(X, a)
    assert e._make_seed_nodes(X, b) == expected
    assert pickle.dumps(a.get_state()) == pickle.dumps(b.get_state())
    assert e._seed_layout_info_["reason"] == reason


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"binary_operators": ("add",)}, "mixing_grammar_unavailable"),
        ({"max_depth": 1}, "mixing_grammar_unavailable"),
        ({"max_seed_nodes": 4}, "atomic_budget_fills_library"),
    ],
)
def test_unavailable_grammar_or_slots_preserve_the_base(changes, reason):
    X = _data()
    e = _engine(X, **changes)
    a, b = np.random.RandomState(19212), np.random.RandomState(19212)
    assert e._make_seed_nodes(X, a) == e._make_legacy_seed_nodes(X, b)
    assert e._seed_layout_info_["reason"] == reason


@pytest.mark.parametrize("budget", [1, 8, 16])
def test_wide_inputs_construct_only_the_proxy_budget(monkeypatch, budget):
    X = _data(1024)
    e = _engine(X, seed_screen_budget=budget, max_seed_nodes=12)
    base = [FeatureNode("sin", (FeatureNode.variable(0),))]
    original, calls = FeatureNode.variable, []

    def variable(index):
        calls.append(index)
        return original(index)

    monkeypatch.setattr(FeatureNode, "variable", variable)
    nodes = e._screen_seed_nodes(base, X)
    report = e._seed_layout_info_["screening"]
    assert len(calls) == report["considered"] == budget
    assert report["possible_products"] == 1024
    assert report["proxy_scores"] <= budget and len(nodes) <= 12
    assert not report["physical_work_complete"]


def test_deeper_unary_products_respect_depth_and_expanded_complexity():
    X = _data()
    e = _engine(X, max_depth=3)
    unary = FeatureNode(
        "sin", (FeatureNode("add", (FeatureNode.variable(0), FeatureNode.variable(1))),)
    )
    expected = FeatureNode("mul", (unary, FeatureNode.variable(2)))
    e._screen_training_residual_ = expected.evaluate(e._values_train)
    nodes = e._screen_seed_nodes([unary], X)
    assert expected in nodes and expected.depth == 3
    assert e._node_complexity(expected) == 6
    e.config = replace(e.config, max_depth=2)
    assert expected not in e._screen_seed_nodes([unary], X)


def test_dimensional_and_numeric_rejections_survive_proxy_ranking():
    X = _data()
    e = _engine(X)
    e.dimension_spec_ = MySRRegressor()._make_feature_dimension_spec(
        "theoretical",
        [[0] * 7, [1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]],
        [1, 0, 0, 0, 0, 0, 0],
    )
    base = [FeatureNode("sin", (FeatureNode.variable(i),)) for i in range(3)]
    nodes = e._screen_seed_nodes(base, X)
    new = [n for n in nodes if n.operator == "mul"]
    assert new and all(e._dimension_check(n)[0] for n in new)
    assert all(n.children[0].input_indices == (0,) for n in new)
    e.config = replace(e.config, max_abs_value=1e-20)
    assert e._screen_seed_nodes(base, X) == base
    assert e._seed_layout_info_["reason"] == "no_supported_mixed_seeds"


@pytest.mark.parametrize(
    "layout,expected_predictions", [("legacy", 2), ("screened", 3)]
)
def test_raw_baseline_reuses_one_regression_fit(
    monkeypatch, layout, expected_predictions
):
    X = _data()
    e = _engine(X, seed_layout=layout)
    del e._screen_training_residual_
    e._values_construction, e._values_validation = X[32:48], X[48:]
    y = np.sin(X[:, 2]) * X[:, 2]
    e._target_train, e._target_construction, e._target_validation = (
        y[:32],
        y[32:48],
        y[48:],
    )
    fit, predict = Pipeline.fit, Pipeline.predict
    calls = {"fit": 0, "predict": 0}

    def counted_fit(self, *args, **kwargs):
        calls["fit"] += 1
        return fit(self, *args, **kwargs)

    def counted_predict(self, *args, **kwargs):
        calls["predict"] += 1
        return predict(self, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", counted_fit)
    monkeypatch.setattr(Pipeline, "predict", counted_predict)
    assert np.isfinite(e._raw_baseline()).all()
    assert calls == {"fit": 1, "predict": expected_predictions}
    assert hasattr(e, "_screen_training_residual_") == (layout == "screened")


def test_repeated_fit_clears_residual_reporting_and_preserves_user_data_rng():
    X = _data()
    y = np.sin(X[:, 2]) * X[:, 2] + 0.3 * X[:, 0]
    originals, rng = (X.copy(), y.copy()), pickle.dumps(np.random.get_state())
    e = FEATLikeFeatureEngineer(_config(), random_state=19212).fit(X, y)
    report = e.report_["seed_layout"]
    assert report["effective"] == "screened"
    assert report["screening"]["additional_training_predictions"] == 1
    assert report["screening"]["additional_regression_fits"] == 0
    json.dumps(report, allow_nan=False)
    e.config = replace(e.config, enabled=False)
    e.fit(X, y)
    assert e.report_["seed_layout"] == {"requested": "screened", "effective": "not_run"}
    assert not hasattr(e, "_screen_training_residual_")
    e.config = replace(e.config, seed_layout="legacy")
    e.fit(X, y)
    assert "seed_layout" not in e.report_
    assert not hasattr(e, "_screen_training_predictions_")
    assert pickle.dumps(np.random.get_state()) == rng
    assert np.array_equal(X, originals[0]) and np.array_equal(y, originals[1])
