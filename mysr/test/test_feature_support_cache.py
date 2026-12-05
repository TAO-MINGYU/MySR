"""Exact numerical support, bounded storage and per-fit cache lifetime."""

from dataclasses import replace
import pickle

import numpy as np
import pytest

from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import FEATEngineConfig, FeatureNode


def _node(operator):
    a, b = FeatureNode.variable(0), FeatureNode.variable(1)
    if operator == "positive_power":
        return FeatureNode.power(a, 0.5)
    if operator == "negative_power":
        return FeatureNode.power(a, -1)
    binary = {
        "add",
        "sub",
        "mul",
        "div",
        "normalized_sub",
        "hypot",
        "log_ratio",
        "exp_ratio",
        "sin_ratio",
        "cos_ratio",
    }
    return FeatureNode(operator, (a, b) if operator in binary else (a,))


def _engine():
    e = FEATLikeFeatureEngineer()
    X = np.array(
        [
            [-1.0, 0.0],
            [0.0, 0.0],
            [1.0, -1.0],
            [1e-14, 2.0],
            [1000.0, 1.0],
            [-1000.0, -1.0],
        ]
    )
    e._values_train = X.copy()
    e._values_construction = X.copy()
    e._values_validation = X.copy()
    e._node_support_cache_ = {}
    e._node_support_cache_bytes_ = 0
    return e


def _same(actual, expected):
    assert actual[0].tobytes() == expected[0].tobytes()
    assert np.array_equal(actual[1], expected[1])


@pytest.mark.parametrize(
    "operator",
    [
        "add",
        "sub",
        "mul",
        "div",
        "normalized_sub",
        "hypot",
        "log_ratio",
        "exp_ratio",
        "sin_ratio",
        "cos_ratio",
        "square",
        "cube",
        "sqrt_abs",
        "reciprocal",
        "abs",
        "log_abs",
        "exp",
        "sin",
        "cos",
        "positive_power",
        "negative_power",
    ],
)
def test_every_operator_preserves_exact_values_and_intermediate_support(operator):
    e = _engine()
    node = _node(operator)
    expected = e._compute_node_support(node, e._values_train)
    first = e._node_support(node, e._values_train)
    _same(first, expected)
    _same(e._node_support(node, e._values_train), expected)
    assert e._node_support(node, e._values_train) is first
    assert 0 < e._node_support_cache_bytes_ <= e._NODE_SUPPORT_CACHE_MAX_BYTES


def test_nested_invalid_intermediate_support_is_cached_with_the_values():
    e = _engine()
    node = FeatureNode("exp", (FeatureNode("log_abs", (FeatureNode.variable(0),)),))
    expected = e._compute_node_support(node, e._values_train)
    actual = e._node_support(node, e._values_train)
    _same(actual, expected)
    assert not actual[1][1]
    assert actual[0][1] == 0  # Finite final value does not repair log(0).


@pytest.mark.parametrize("kind", ["close_constants", "signed_zero", "close_exponents"])
def test_keys_preserve_values_that_signature_rounding_or_float_equality_can_merge(kind):
    e = _engine()
    x = FeatureNode.variable(0)
    if kind == "close_exponents":
        a, b = FeatureNode.power(x, 1.00000000001), FeatureNode.power(x, 1.00000000002)
    else:
        v, w = (
            (1.00000000001, 1.00000000002) if kind == "close_constants" else (0.0, -0.0)
        )
        a = FeatureNode("mul", (FeatureNode.constant(v), x))
        b = FeatureNode("mul", (FeatureNode.constant(w), x))
    assert a.signature != b.signature
    if kind == "signed_zero":
        assert a == b
    expected_a = e._compute_node_support(a, e._values_train)
    expected_b = e._compute_node_support(b, e._values_train)
    for node, expected in (
        (a, expected_a),
        (b, expected_b),
        (a, expected_a),
        (b, expected_b),
    ):
        _same(e._node_support(node, e._values_train), expected)
    assert expected_a[0].tobytes() != expected_b[0].tobytes()


def test_three_private_arrays_are_distinct_and_external_inputs_are_never_cached():
    e = _engine()
    node = _node("square")
    a = e._node_support(node, e._values_train)
    b = e._node_support(node, e._values_construction)
    c = e._node_support(node, e._values_validation)
    assert a is not b and b is not c
    count = len(e._node_support_cache_)
    external = e._values_train.copy()
    first = e._node_support(node, external)
    external *= 2
    second = e._node_support(node, external)
    assert first[0].tobytes() != second[0].tobytes()
    assert len(e._node_support_cache_) == count


@pytest.mark.parametrize("limit", [0, 1, 54, 108])
def test_payload_limit_does_not_change_outputs_and_retains_exact_objects(limit):
    e = _engine()
    e._NODE_SUPPORT_CACHE_MAX_BYTES = limit
    for op in ("sin", "square", "reciprocal", "div", "cos"):
        node = _node(op)
        expected = e._compute_node_support(node, e._values_train)
        _same(e._node_support(node, e._values_train), expected)
        _same(e._node_support(node, e._values_train), expected)
        assert e._node_support_cache_bytes_ <= limit
    assert (
        sum(v[2][0].nbytes + v[2][1].nbytes for v in e._node_support_cache_.values())
        == e._node_support_cache_bytes_
    )
    for (array_id, node_id), (node, values, _) in e._node_support_cache_.items():
        assert id(values) == array_id and id(node) == node_id


def _config():
    return FEATEngineConfig(
        enabled=True,
        population_size=4,
        generations=2,
        max_evaluations=16,
        max_seed_nodes=12,
        max_depth=2,
        unary_operators=("sin", "square"),
        binary_operators=("add", "mul"),
    )


def _data():
    X = np.random.default_rng(19540).uniform(-1, 1, (64, 3))
    return X, np.sin(X[:, 0]) + 0.3 * X[:, 1]


@pytest.mark.parametrize("mode", ["success", "disabled", "exception"])
def test_every_fit_exit_clears_cache_and_serialization_retains_no_cache(mode):
    X, y = _data()
    config = _config()
    if mode == "disabled":
        config = replace(config, enabled=False)
    e = FEATLikeFeatureEngineer(config, random_state=19541)
    if mode == "exception":
        with pytest.raises(ValueError, match="constant"):
            e.fit(X, np.zeros_like(y))
    else:
        e.fit(X, y)
        restored = pickle.loads(pickle.dumps(e))
        assert not hasattr(restored, "_node_support_cache_")
    assert not hasattr(e, "_node_support_cache_")
    assert not hasattr(e, "_node_support_cache_bytes_")


def test_repeated_fit_matches_uncached_reports_and_preserves_input_rng():
    class Uncached(FEATLikeFeatureEngineer):
        _NODE_SUPPORT_CACHE_MAX_BYTES = 0

    X, y = _data()
    original, state = (X.copy(), y.copy()), pickle.dumps(np.random.get_state())
    e = FEATLikeFeatureEngineer(_config(), random_state=19541)
    for target in (y, y + 0.2 * X[:, 2]):
        reference = Uncached(_config(), random_state=19541).fit(X, target)
        e.fit(X, target)
        assert e.report_ == reference.report_
        assert not hasattr(e, "_node_support_cache_")
    assert np.array_equal(X, original[0]) and np.array_equal(y, original[1])
    assert pickle.dumps(np.random.get_state()) == state


def test_postfit_numeric_calls_observe_changed_input_values():
    X, y = _data()
    e = FEATLikeFeatureEngineer(_config(), random_state=19541).fit(X, y)
    node = _node("square")
    before = e._node_support(node, e._values_train)[0]
    e._values_train *= 2
    after = e._node_support(node, e._values_train)[0]
    np.testing.assert_array_equal(after, before * 4)
