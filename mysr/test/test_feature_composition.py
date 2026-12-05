"""Generated-feature budgets and raw genetic operands serve distinct roles."""
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from mysr._feature_initialization import build_seed
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import FEATEngineConfig, FeatureNode


class Draws:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = []

    def randint(self, high):
        value = next(self.values)
        assert 0 <= value < high
        self.calls.append((high, value))
        return value


def _engine(operator, *, nfeatures=3, depth=2):
    engine = FEATLikeFeatureEngineer(FEATEngineConfig(
        binary_operators=(operator,), unary_operators=("sin", "square"), max_depth=depth,
    ))
    engine.n_features_in_ = nfeatures
    return engine


@pytest.mark.parametrize("operator", ["add", "mul"])
@pytest.mark.parametrize("feature", [0, 1, 2])
def test_all_raw_columns_can_combine_with_a_generated_subtree(operator, feature):
    node = FeatureNode("sin", (FeatureNode.variable(0),))
    library = [node]
    rng = Draws([3, 0, 0, len(library)+feature])
    result = _engine(operator)._mutate_nodes((node,), library, rng)
    X = np.random.default_rng(19220).uniform(.2, 1.2, (32, 3))
    expected = np.sin(X[:, 0])+X[:, feature] if operator == "add" else np.sin(X[:, 0])*X[:, feature]
    np.testing.assert_allclose(result[0].evaluate(X), expected, rtol=1e-14, atol=1e-14)
    assert result[0].depth == 2
    assert library == [node] and node.operator == "sin"
    assert len(rng.calls) == 4


@pytest.mark.parametrize("operator", ["sub", "div", "normalized_sub"])
@pytest.mark.parametrize("reverse", [0, 1])
def test_raw_operands_have_both_noncommutative_positions(operator, reverse):
    node = FeatureNode("sin", (FeatureNode.variable(0),))
    rng = Draws([3, 0, 0, 2, reverse])  # One library entry, then raw column 1.
    # normalized_sub expands to a difference, a sum and a division.
    depth = 3 if operator == "normalized_sub" else 2
    result = _engine(operator, depth=depth)._mutate_nodes((node,), [node], rng)
    X = np.random.default_rng(19221).uniform(.3, 1.2, (24, 3))
    left, right = (X[:, 1], np.sin(X[:, 0])) if reverse else (np.sin(X[:, 0]), X[:, 1])
    expected = left-right if operator == "sub" else left/right if operator == "div" else (left-right)/(left+right)
    np.testing.assert_allclose(result[0].evaluate(X), expected, rtol=1e-13, atol=1e-13)
    assert len(rng.calls) == 5


def test_generated_operand_keeps_its_existing_combination_and_draw_count():
    node = FeatureNode("sin", (FeatureNode.variable(0),))
    other = FeatureNode("square", (FeatureNode.variable(1),))
    rng = Draws([3, 0, 0, 1])
    result = _engine("mul")._mutate_nodes((node,), [node, other], rng)
    X = np.random.default_rng(19222).normal(size=(24, 3))
    np.testing.assert_allclose(result[0].evaluate(X), np.sin(X[:, 0])*X[:, 1]**2)
    assert len(rng.calls) == 4


def test_raw_operand_does_not_bypass_depth_or_domain_guards():
    node = FeatureNode("sin", (FeatureNode.variable(0),))
    assert _engine("mul", depth=1)._mutate_nodes((node,), [node], Draws([3, 0, 0, 2])) == (node,)
    assert _engine("normalized_sub", depth=2)._mutate_nodes(
        (node,), [node], Draws([3, 0, 0, 2, 0])
    ) == (node,)
    engine = _engine("div")
    result = engine._mutate_nodes((node,), [node], Draws([3, 0, 0, 2, 0]))
    X = np.ones((24, 3)); X[:, 1] = 0
    assert engine._feature_matrix(result, X, include_raw=True) is None


def test_large_raw_domain_does_not_require_materializing_an_operand_library():
    node = FeatureNode("sin", (FeatureNode.variable(0),))
    library = [node]
    result = _engine("mul", nfeatures=100_000)._mutate_nodes((node,), library,
        Draws([3, 0, 0, 100_000]))
    assert result[0].children[1] == FeatureNode.variable(99_999)
    assert library == [node]


@pytest.mark.parametrize("mode", ["nonfinite_prediction", "nan_metric", "infinite_metric", "infinite_baseline", "nan_baseline"])
def test_nonfinite_internal_metric_fails_closed_with_strict_json(mode):
    rng = np.random.default_rng(19223)
    X = rng.normal(size=(80, 2)); y = 2*X[:, 0]+.3*X[:, 1]+.7
    engine = SimpleNamespace(_values_train=X[:40], _target_train=y[:40],
        _values_construction=X[40:60], _target_construction=y[40:60],
        _values_validation=X[60:], _target_validation=y[60:],
        _nmse=FEATLikeFeatureEngineer._nmse, config=FEATEngineConfig(),
        report_={"baseline_validation_nmse": 1.0})
    if mode == "nonfinite_prediction":
        engine._values_validation = np.full((20, 2), 1e308)
    elif mode in ("nan_metric", "infinite_metric"):
        engine._nmse = lambda a, b: float("nan") if mode == "nan_metric" else float("inf")
    else:
        engine.report_["baseline_validation_nmse"] = float("nan") if mode == "nan_baseline" else float("inf")
    before = pickle.dumps(np.random.get_state())
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # Sentinels ensure an invalid gate cannot proceed to the full-data refit.
        report = build_seed(SimpleNamespace(transform=lambda data: data), engine,
            None, None, ["a", "b"], [1, 1], max_terms=3, maxsize=18)
    assert report["status"] == "skipped"
    assert report["reason"] == "nonfinite_internal_validation_metric"
    assert report["formulas"] == [] and report["linear_solve_calls"] <= 3
    assert report["internal_validation_nmse"] is None or report["raw_baseline_validation_nmse"] is None
    json.dumps(report, allow_nan=False)
    assert pickle.dumps(np.random.get_state()) == before
