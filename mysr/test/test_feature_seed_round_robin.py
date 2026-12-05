"""Input coverage, exact fallback and public reporting for round-robin seeds."""

from dataclasses import replace
import json
import pickle

import numpy as np
import pytest

from mysr import MySRRegressor
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureComplexitySpec,
    FeatureNode,
    coerce_feature_engineering_config,
)


def _config(**changes):
    return FEATEngineConfig(
        **dict(
            dict(
                enabled=True,
                population_size=4,
                generations=4,
                max_evaluations=64,
                max_depth=2,
                max_bundle_size=2,
                max_generated_features=2,
                max_seed_nodes=24,
                unary_operators=("sin", "square"),
                binary_operators=("add", "mul"),
                seed_layout="round_robin",
            ),
            **changes,
        )
    )


def _data(nfeatures=6):
    return np.random.default_rng(19360).uniform(-1.4, 1.4, (64, nfeatures))


def _engine(X, **changes):
    e = FEATLikeFeatureEngineer(_config(**changes), random_state=19361)
    e.n_features_in_ = X.shape[1]
    e.complexity_spec_ = FeatureComplexitySpec.from_user(X.shape[1])
    e.dimension_spec_ = None
    return e


def _mixed(nodes):
    return [
        n
        for n in nodes
        if n.operator == "mul"
        and n.children[0].depth == 1
        and n.children[0].children[0].operator == "variable"
        and n.children[1].operator == "variable"
    ]


@pytest.mark.parametrize("shift", range(6))
@pytest.mark.parametrize("order", [("sin", "square"), ("square", "sin")])
def test_short_prefix_visits_all_unary_inputs_after_column_rotation(shift, order):
    original = _data()
    permutation = np.roll(np.arange(6), shift)
    X = original[:, permutation]
    e = _engine(X, unary_operators=order)
    nodes = e._make_seed_nodes(X, np.random.RandomState(19361))
    mixed = _mixed(nodes)
    assert len(nodes) == len({n.signature for n in nodes}) == 24
    assert len(mixed) == 8
    assert {n.children[0].children[0].index for n in mixed} == set(range(6))
    assert {n.children[0].operator for n in mixed} == set(order)
    for node in mixed:
        unary, raw = node.children
        i, j = unary.children[0].index, raw.index
        assert i != j and j == (i + 1) % 6
        values = original[:, permutation[i]]
        transformed = np.sin(values) if unary.operator == "sin" else values**2
        np.testing.assert_allclose(
            node.evaluate(X),
            transformed * original[:, permutation[j]],
            rtol=1e-14,
            atol=1e-14,
        )
    assert e._seed_layout_info_["requested"] == "round_robin"
    assert e._seed_layout_info_["effective"] == "round_robin"


def test_full_three_column_library_keeps_all_existing_terms():
    X = _data(3)
    old, new = _engine(X, seed_layout="balanced"), _engine(X)
    a = old._make_seed_nodes(X, np.random.RandomState(19361))
    b = new._make_seed_nodes(X, np.random.RandomState(19361))
    assert {n.signature for n in a} == {n.signature for n in b}
    assert len(_mixed(b)) == 12 and any(
        n.depth == 2 and n.operator == "square" for n in b
    )


@pytest.mark.parametrize(
    "kind,changes",
    [
        ("ordinary", {"binary_operators": ("add",)}),
        ("ordinary", {"unary_operators": ()}),
        ("ordinary", {"max_depth": 1}),
        ("ordinary", {"max_seed_nodes": 4}),
        ("constant", {}),
        ("single_column", {}),
    ],
)
def test_incompatible_mixing_retains_exact_legacy_fallback(kind, changes):
    X = _data()
    if kind == "constant":
        X[:] = 0
    if kind == "single_column":
        X = X[:, :1]
    old, new = _engine(X, seed_layout="legacy", **changes), _engine(X, **changes)
    a, b = np.random.RandomState(19361), np.random.RandomState(19361)
    assert old._make_seed_nodes(X, a) == new._make_seed_nodes(X, b)
    assert pickle.dumps(a.get_state()) == pickle.dumps(b.get_state())
    assert new._seed_layout_info_["effective"] == "legacy"
    assert new._seed_layout_info_["requested"] == "round_robin"


def test_duplicate_operator_names_preserve_the_unique_round_robin_sequence():
    X = _data()
    old, new = _engine(X), _engine(X, unary_operators=("sin", "sin", "square"))
    assert old._make_seed_nodes(
        X, np.random.RandomState(19361)
    ) == new._make_seed_nodes(X, np.random.RandomState(19361))


@pytest.mark.parametrize("capacity", [4, 12, 24, 96])
def test_round_robin_preserves_capacity_inputs_and_base_rng(capacity):
    X = _data(3)
    original = X.copy()
    before = pickle.dumps(np.random.get_state())
    old, new = _engine(X, seed_layout="balanced", max_seed_nodes=capacity), _engine(
        X, max_seed_nodes=capacity
    )
    a, b = np.random.RandomState(19361), np.random.RandomState(19361)
    old._make_seed_nodes(X, a)
    nodes = new._make_seed_nodes(X, b)
    assert len(nodes) <= capacity and len({n.signature for n in nodes}) == len(nodes)
    assert pickle.dumps(a.get_state()) == pickle.dumps(b.get_state())
    assert before == pickle.dumps(np.random.get_state()) and np.array_equal(X, original)


def test_extra_products_are_generated_lazily_for_many_raw_inputs(monkeypatch):
    X = _data(512)
    e = _engine(X, max_seed_nodes=12)
    base = [FeatureNode(op, (FeatureNode.variable(0),)) for op in ("sin", "square")]
    original, calls = FeatureNode.variable, []

    def variable(index):
        calls.append(index)
        return original(index)

    monkeypatch.setattr(FeatureNode, "variable", variable)
    nodes = e._balance_seed_nodes(base, X)
    assert len(nodes) == 12 and len(calls) <= 12


def test_dimensional_rejection_and_expanded_cost_remain_in_force():
    X = _data(3)
    e = _engine(X)
    e.dimension_spec_ = MySRRegressor()._make_feature_dimension_spec(
        "theoretical",
        [[0] * 7, [1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]],
        [1, 0, 0, 0, 0, 0, 0],
    )
    nodes = e._make_seed_nodes(X, np.random.RandomState(19361))
    good = FeatureNode(
        "mul", (FeatureNode("sin", (FeatureNode.variable(0),)), FeatureNode.variable(1))
    )
    bad = FeatureNode(
        "mul", (FeatureNode("sin", (FeatureNode.variable(1),)), FeatureNode.variable(0))
    )
    assert good in nodes and bad in nodes and e._node_complexity(good) == 4
    assert e._dimension_check(good)[0]
    e._evaluation_cache = {}
    e._evaluations = 0
    assert (
        e._evaluate_nodes((bad,), generation=0).rejection_reason
        == "dimension_constraint"
    )


def test_public_fit_reports_and_clears_the_actual_requested_layout():
    X = _data()
    y = np.sin(X[:, 4]) * X[:, 5] + 0.3 * X[:, 2]
    config = _config()
    e = FEATLikeFeatureEngineer(config, random_state=19361).fit(X, y)
    assert (
        e.report_["seed_layout"]["requested"]
        == e.report_["seed_layout"]["effective"]
        == "round_robin"
    )
    json.dumps(e.report_["seed_layout"], allow_nan=False)
    e.config = replace(config, enabled=False)
    e.fit(X, y)
    assert e.report_["seed_layout"] == {
        "requested": "round_robin",
        "effective": "not_run",
    }
    e.config = replace(config, seed_layout="legacy", enabled=False)
    e.fit(X, y)
    assert "seed_layout" not in e.report_ and not hasattr(e, "_seed_layout_info_")


def test_round_robin_is_a_nested_typed_configuration_choice():
    config = coerce_feature_engineering_config(
        {"feat_engine": {"seed_layout": "round_robin"}}
    )
    FEATLikeFeatureEngineer._validate_config(config.feat_engine)
    assert config.feat_engine.seed_layout == "round_robin"
