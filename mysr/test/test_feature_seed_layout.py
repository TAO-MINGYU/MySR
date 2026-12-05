"""Input-only seed coverage, legacy compatibility and bounded extra work."""
from dataclasses import fields, replace
import itertools
import json
import pickle

import numpy as np
import pytest

from mysr import MySRRegressor
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import (
    FEATEngineConfig, FeatureComplexitySpec, FeatureEngineeringConfig, FeatureNode,
    coerce_feature_engineering_config,
)


def _config(**changes):
    return FEATEngineConfig(**dict(dict(
        enabled=True, population_size=4, generations=4, max_evaluations=64,
        max_depth=2, max_bundle_size=2, max_generated_features=2,
        max_seed_nodes=24, unary_operators=("sin", "square"),
        binary_operators=("add", "mul"), seed_layout="balanced",
    ), **changes))


def _engine(X, **changes):
    engine = FEATLikeFeatureEngineer(_config(**changes), random_state=19301)
    engine.n_features_in_ = X.shape[1]
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(X.shape[1])
    engine.dimension_spec_ = None
    return engine


def _data():
    return np.random.default_rng(19300).uniform(-1.4, 1.4, (64, 3))


@pytest.mark.parametrize("order", [("sin", "square"), ("square", "sin")])
@pytest.mark.parametrize("permutation", list(itertools.permutations(range(3))))
def test_balanced_cross_coverage_is_independent_of_column_order(order, permutation):
    original = _data()
    X = original[:, permutation]
    engine = _engine(X, unary_operators=order)
    nodes = engine._make_seed_nodes(X, np.random.RandomState(19301))
    signatures = {node.signature for node in nodes}
    expected = [FeatureNode("mul", (
        FeatureNode(op, (FeatureNode.variable(i),)), FeatureNode.variable(j),
    )) for op in order for i in range(3) for j in range(3) if i != j]
    assert len(nodes) == len(signatures) == 24
    assert all(node.signature in signatures for node in expected)
    assert all(node.depth <= 2 and node.operator != "variable" for node in nodes)
    i, j = permutation.index(0), permutation.index(1)
    witness = FeatureNode("mul", (
        FeatureNode("sin", (FeatureNode.variable(i),)), FeatureNode.variable(j),
    ))
    actual = next(node for node in nodes if node.signature == witness.signature)
    np.testing.assert_allclose(actual.evaluate(X), np.sin(original[:, 0])*original[:, 1])
    # Keep useful old compounds as well as the new products.
    assert any(n.depth == 2 and n.operator in order for n in nodes)
    assert engine._seed_layout_info_["mixed_seed_count"] == 12


@pytest.mark.parametrize("changes,reason", [
    ({"binary_operators": ("add",)}, "multiplication_unavailable"),
    ({"unary_operators": ()}, "no_atomic_unary_seeds"),
    ({"max_depth": 1}, "no_mixed_depth_or_inputs"),
    ({"max_seed_nodes": 4}, "atomic_budget_fills_library"),
])
def test_unavailable_mixing_preserves_exact_legacy_library_and_rng(changes, reason):
    X = _data()
    old, new = _engine(X, seed_layout="legacy", **changes), _engine(X, **changes)
    a, b = np.random.RandomState(19301), np.random.RandomState(19301)
    expected, actual = old._make_seed_nodes(X, a), new._make_seed_nodes(X, b)
    assert [n.signature for n in actual] == [n.signature for n in expected]
    assert pickle.dumps(a.get_state()) == pickle.dumps(b.get_state())
    assert new._seed_layout_info_["reason"] == reason


def test_constant_and_single_column_fallbacks_preserve_legacy():
    for X, reason in [(np.zeros((64, 3)), "empty_library"),
                      (_data()[:, :1], "no_mixed_depth_or_inputs")]:
        old, new = _engine(X, seed_layout="legacy"), _engine(X)
        assert [n.signature for n in new._make_seed_nodes(X, np.random.RandomState(19301))] == [
            n.signature for n in old._make_seed_nodes(X, np.random.RandomState(19301))]
        assert new._seed_layout_info_["reason"] == reason


def test_repeated_unary_names_do_not_starve_cross_coverage():
    X = _data()
    new = _engine(X, unary_operators=("sin", "sin", "square"))
    clean = _engine(X)
    assert [n.signature for n in new._make_seed_nodes(X, np.random.RandomState(19301))] == [
        n.signature for n in clean._make_seed_nodes(X, np.random.RandomState(19301))]
    assert new._seed_layout_info_["mixed_seed_count"] == 12


@pytest.mark.parametrize("capacity", [1, 4, 8, 12, 24, 40])
def test_layout_respects_capacity_and_preserves_global_rng_and_inputs(capacity):
    X = _data(); original = X.copy()
    before = pickle.dumps(np.random.get_state())
    engine = _engine(X, max_seed_nodes=capacity)
    nodes = engine._make_seed_nodes(X, np.random.RandomState(19301))
    assert len(nodes) <= capacity and len({n.signature for n in nodes}) == len(nodes)
    assert all(n.depth <= 2 and np.isfinite(n.evaluate(X)).all() for n in nodes)
    assert before == pickle.dumps(np.random.get_state())
    assert np.array_equal(X, original)


def test_extra_product_pool_is_lazy_for_wide_input(monkeypatch):
    X = np.random.default_rng(19302).uniform(.2, 1.2, (16, 512))
    engine = _engine(X, max_seed_nodes=12)
    unary = [FeatureNode("sin", (FeatureNode.variable(0),))]
    original = FeatureNode.variable
    calls = []
    def variable(index):
        calls.append(index)
        return original(index)
    monkeypatch.setattr(FeatureNode, "variable", variable)
    nodes = engine._balance_seed_nodes(unary, X)
    assert len(nodes) == 12 and len(calls) <= 12
    assert len(calls) < X.shape[1]  # Do not enumerate the unused raw pool.


def test_numeric_support_and_existing_dimension_gate_still_apply():
    X = _data()
    engine = _engine(X)
    dimension = MySRRegressor()._make_feature_dimension_spec("theoretical",
        [[0]*7, [1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]],
        [1, 0, 0, 0, 0, 0, 0])
    engine.dimension_spec_ = dimension
    nodes = engine._make_seed_nodes(X, np.random.RandomState(19301))
    good = FeatureNode("mul", (FeatureNode("sin", (FeatureNode.variable(0),)), FeatureNode.variable(1)))
    bad = FeatureNode("mul", (FeatureNode("sin", (FeatureNode.variable(1),)), FeatureNode.variable(0)))
    assert good.signature in {n.signature for n in nodes}
    assert engine._dimension_check(good)[0] and not engine._dimension_check(bad)[0]
    engine._evaluation_cache = {}; engine._evaluations = 0
    assert engine._evaluate_nodes((bad,), generation=0).rejection_reason == "dimension_constraint"
    assert engine._node_complexity(good) == 4  # Raw/unary costs are not hidden.
    huge = np.column_stack([np.linspace(.5, 1., 32), np.full(32, 1e11)])
    numeric = _engine(huge, max_abs_value=2.)
    base = [FeatureNode("sin", (FeatureNode.variable(0),))]
    assert numeric._balance_seed_nodes(base, huge) is base
    assert numeric._seed_layout_info_["reason"] == "no_supported_mixed_seeds"


@pytest.mark.parametrize("value", [None, True, 2, ["balanced"]])
def test_layout_type_errors(value):
    with pytest.raises(TypeError, match="seed_layout"):
        FEATLikeFeatureEngineer._validate_config(_config(seed_layout=value))


@pytest.mark.parametrize("value", ["", "BALANCED", "unknown"])
def test_layout_value_errors(value):
    with pytest.raises(ValueError, match="seed_layout"):
        FEATLikeFeatureEngineer._validate_config(_config(seed_layout=value))


def test_nested_config_old_pickle_and_positional_compatibility():
    names = [f.name for f in fields(FEATEngineConfig)]
    start = names.index("seed_search")
    assert names[start:start + 3] == ["seed_search", "seed_max_terms", "seed_layout"]
    default = FEATEngineConfig(); positional = [getattr(default, name) for name in names[:names.index("seed_layout")]]
    assert FEATEngineConfig(*positional).seed_layout == "legacy"
    default.__dict__.pop("seed_layout")
    restored = pickle.loads(pickle.dumps(default))
    assert restored.seed_layout == "legacy"
    FEATLikeFeatureEngineer._validate_config(restored)
    config = coerce_feature_engineering_config({"feat_engine": {"seed_layout": "balanced"}})
    assert isinstance(config, FeatureEngineeringConfig) and config.feat_engine.seed_layout == "balanced"


def test_legacy_fit_and_rng_exact_with_balanced_report_reset():
    class Legacy(FEATLikeFeatureEngineer):
        def _make_seed_nodes(self, values, rng):
            return self._make_legacy_seed_nodes(values, rng)
    X = _data(); y = 1.1*np.sin(X[:, 0])*X[:, 1]+.3*X[:, 2]
    before = pickle.dumps(np.random.get_state())
    old_rng, new_rng = np.random.RandomState(19303), np.random.RandomState(19303)
    config = _config(seed_layout="legacy")
    old = Legacy(config, random_state=old_rng).fit(X, y)
    new = FEATLikeFeatureEngineer(config, random_state=new_rng).fit(X, y)
    assert old.report_ == new.report_ and "seed_layout" not in new.report_
    assert pickle.dumps(old_rng.get_state()) == pickle.dumps(new_rng.get_state())
    assert np.array_equal(old.transform(X), new.transform(X))
    new.config = replace(config, seed_layout="balanced")
    new.fit(X, y)
    assert new.report_["seed_layout"]["effective"] == "balanced"
    json.dumps(new.report_["seed_layout"], allow_nan=False)
    new.config = replace(new.config, enabled=False)
    new.fit(X, y)
    assert new.report_["seed_layout"] == {"requested": "balanced", "effective": "not_run"}
    new.config = config
    new.fit(X, y)
    assert "seed_layout" not in new.report_ and not hasattr(new, "_seed_layout_info_")
    assert before == pickle.dumps(np.random.get_state())


def test_empty_library_failure_retains_layout_diagnostic():
    X = np.zeros((64, 3)); y = np.arange(64, dtype=float)
    engine = FEATLikeFeatureEngineer(_config(), random_state=19301).fit(X, y)
    assert engine.report_["status"] == "no_valid_seed_nodes"
    assert engine.report_["seed_layout"]["reason"] == "empty_library"
