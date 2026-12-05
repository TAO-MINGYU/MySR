"""Small FEAT budgets must evaluate generated columns, retaining raw inputs."""
import pickle

import numpy as np
import pytest

from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import FEATEngineConfig


def _data(seed=18170):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.5, 1.5, (128, 12))
    y = 0.8 * X[:, 0] ** 2 + 0.4 * np.sin(X[:, 1]) + rng.normal(0, 0.001, len(X))
    return X, y


def _config(**kwargs):
    values = dict(
        enabled=True, population_size=4, generations=1, max_evaluations=16,
        max_seed_nodes=8, max_depth=2, max_bundle_size=2,
        max_generated_features=2, unary_operators=("square", "sin"),
        binary_operators=("add", "mul"),
    )
    values.update(kwargs)
    return FEATEngineConfig(**values)


@pytest.mark.parametrize("cap", [8, 32])
@pytest.mark.parametrize("seed", [18171, 18172])
def test_tight_budget_evaluates_useful_generated_features(cap, seed):
    X, y = _data()
    engineer = FEATLikeFeatureEngineer(_config(max_seed_nodes=cap), random_state=seed).fit(X, y)
    assert engineer.report_["status"] == "ok"
    assert engineer.report_["evaluations"] <= 16
    assert {p.expression for p in engineer.accepted_proposals_} == {"(x0)^2", "sin(x1)"}
    bundle = engineer.report_["bundles"][0]
    assert bundle["validation_nmse"] < 1e-3
    assert bundle["validation_nmse"] < bundle["baseline_validation_nmse"] * 1e-3


def test_raw_dominant_target_preserves_validation_gate_and_raw_inputs():
    X, _ = _data()
    y = 3 * X[:, 11] + 0.8 * X[:, 0] ** 2
    engineer = FEATLikeFeatureEngineer(_config(unary_operators=("square",)), random_state=18171).fit(X, y)
    # The raw high-index term already explains most variance. The small
    # nonlinear gain must still meet the existing independent-validation gate.
    assert engineer.report_["status"] == "no_validated_improvement"
    assert engineer.accepted_proposals_ == []
    transformed = engineer.transform(X)
    np.testing.assert_array_equal(transformed[:, :X.shape[1]], X)
    assert engineer.get_feature_names_out()[:X.shape[1]] == [f"x{i}" for i in range(X.shape[1])]
    assert engineer.bundle_proposals_[0].validation_nmse < 1e-6
    assert not engineer.bundle_proposals_[0].accepted
    assert engineer.bundle_proposals_[0].improvement_score < engineer.config.min_validation_improvement


def test_constant_generated_columns_remain_rejected():
    X = np.zeros((64, 12))
    y = np.linspace(-1, 1, len(X))
    engineer = FEATLikeFeatureEngineer(_config(), random_state=18171).fit(X, y)
    assert engineer.report_["status"] == "no_valid_seed_nodes"
    assert engineer.accepted_proposals_ == []
    np.testing.assert_array_equal(engineer.transform(X), X)


def test_raw_only_grammar_returns_original_columns():
    X, y = _data()
    engineer = FEATLikeFeatureEngineer(
        _config(unary_operators=(), binary_operators=()), random_state=18171
    ).fit(X, y)
    assert engineer.report_["status"] == "no_valid_seed_nodes"
    assert engineer.accepted_proposals_ == []
    np.testing.assert_array_equal(engineer.transform(X), X)


def test_fixed_seed_preserves_inputs_and_global_random_state():
    X, y = _data()
    before_X, before_y = X.copy(), y.copy()
    before_rng = pickle.dumps(np.random.get_state())
    first = FEATLikeFeatureEngineer(_config(), random_state=18171).fit(X, y)
    second = FEATLikeFeatureEngineer(_config(), random_state=18171).fit(X, y)
    assert first.report_ == second.report_
    np.testing.assert_array_equal(first.transform(X), second.transform(X))
    np.testing.assert_array_equal(X, before_X)
    np.testing.assert_array_equal(y, before_y)
    assert pickle.dumps(np.random.get_state()) == before_rng


def test_generated_feature_pickle_replays_on_new_rows():
    X, y = _data()
    V, _ = _data(18173)
    engineer = FEATLikeFeatureEngineer(_config(), random_state=18171).fit(X, y)
    restored = pickle.loads(pickle.dumps(engineer))
    np.testing.assert_array_equal(restored.transform(V), engineer.transform(V))
    assert restored.report_ == engineer.report_
