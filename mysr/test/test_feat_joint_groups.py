"""Bounded joint features must survive greedy suppression and keep honest costs."""
import pickle

import numpy as np
import pytest

from mysr import _feature_initialization as initialization
from mysr._feature_initialization import predict_affine, sparse_head


def _suppressed_pair():
    def partition(seed, size):
        values = np.random.default_rng(seed).normal(size=(size, 4))
        values -= values.mean(axis=0)
        basis, _ = np.linalg.qr(values)
        nuisance, target, other = basis[:, :3].T
        matrix = np.column_stack([
            nuisance+.1*target, nuisance-.1*target, .8*target+.6*other,
        ])
        return matrix, target+.2
    X, y = partition(33851, 64)
    C, cy = partition(33853, 48)
    return X, y, C, cy


def _head(*, groups=None, **kwargs):
    return sparse_head(*_suppressed_pair(), complexities=[1]*3,
                       preferred_groups=groups, **{"max_terms": 2, **kwargs})


def test_joint_pair_recovers_a_model_missed_by_greedy_selection():
    X, y, C, cy = _suppressed_pair()
    greedy = _head()
    joint = _head(groups=((0, 1),))
    assert 2 in greedy["selected"]["indices"]
    assert np.mean((predict_affine(greedy["selected"], C)-cy)**2) > 1e-4
    assert joint["selected"]["indices"] == [0, 1]
    design = np.column_stack([np.ones(len(X)), X[:, :2]])
    q, r = np.linalg.qr(design, mode="reduced")
    independent_beta = np.linalg.solve(r, q.T@y)
    oracle = np.column_stack([np.ones(len(C)), C[:, :2]]) @ independent_beta
    np.testing.assert_allclose(predict_affine(joint["selected"], C), oracle, atol=1e-13)
    np.testing.assert_allclose(oracle, cy, atol=1e-13)
    assert joint["selected"]["complexity"] == 9
    assert joint["linear_solve_calls"] == greedy["linear_solve_calls"]+1


def test_absent_groups_preserve_legacy_result_and_report():
    X, y, C, cy = _suppressed_pair()
    implicit = sparse_head(X, y, C, cy, complexities=[1]*3, max_terms=2)
    assert implicit == _head(groups=None) == _head(groups=()) == _head(groups=[])
    assert "preferred_group_work" not in implicit


def test_duplicate_groups_and_existing_greedy_prefix_are_not_refitted():
    greedy = _head()
    prefix = tuple(greedy["prefixes"][0]["indices"])
    result = _head(groups=((0, 1), (1, 0), (0, 1), prefix))
    stats = result["preferred_group_work"]
    assert stats["attempts"] == stats["successful_solves"] == 1
    assert stats["duplicate_groups"] == 2 and stats["reused_prefixes"] == 1
    assert result["linear_solve_calls"] == greedy["linear_solve_calls"]+1


def test_existing_prefix_is_reused_when_its_column_order_differs():
    greedy = _head()
    group = tuple(reversed(greedy["prefixes"][-1]["indices"]))
    assert group != tuple(greedy["prefixes"][-1]["indices"])
    result = _head(groups=(group,))
    assert result["selected"] == greedy["selected"]
    assert result["prefixes"] == greedy["prefixes"]
    assert result["linear_solve_calls"] == greedy["linear_solve_calls"]
    assert result["preferred_group_work"]["reused_prefixes"] == 1
    assert result["preferred_group_work"]["attempts"] == 0


@pytest.mark.parametrize("limits", [{"max_terms": 1}, {"max_complexity": 8}])
def test_group_respects_term_and_expanded_complexity_limits(limits):
    X, y, C, cy = _suppressed_pair()
    options = {"max_terms": 2, **limits}
    old = sparse_head(X, y, C, cy, complexities=[1]*3, **options)
    result = sparse_head(X, y, C, cy, complexities=[1]*3,
                         preferred_groups=((0, 1),), **options)
    assert result["selected"] == old["selected"]
    assert result["linear_solve_calls"] == old["linear_solve_calls"]
    assert result["preferred_group_work"]["groups_skipped"] == 1
    assert result["preferred_group_work"]["attempts"] == 0


@pytest.mark.parametrize("groups", [
    "all", np.array([[0, 1]]), ((0, 1),)*33, ((),), ((0, 0),),
    ((True, 1),), ((np.bool_(False), 1),), ((.5, 1),), ((-1, 1),), ((0, 3),),
])
def test_invalid_groups_are_rejected_before_any_affine_solve(groups, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("invalid group must be rejected before fitting")
    monkeypatch.setattr(initialization, "fit_affine", forbidden)
    with pytest.raises((ValueError, TypeError), match="group"):
        _head(groups=groups)


def test_failed_extra_solve_is_retained_without_losing_the_greedy_model(monkeypatch):
    greedy = _head()
    original = initialization.fit_affine
    def fail_pair(X, y, indices):
        if indices == [0, 1]:
            raise np.linalg.LinAlgError("registered joint failure")
        return original(X, y, indices)
    monkeypatch.setattr(initialization, "fit_affine", fail_pair)
    result = _head(groups=((0, 1),))
    assert result["selected"] == greedy["selected"]
    assert result["linear_solve_calls"] == greedy["linear_solve_calls"]
    stats = result["preferred_group_work"]
    assert stats["attempts"] == stats["failed_solves"] == 1
    assert stats["successful_solves"] == 0


def test_nonfinite_prediction_still_counts_the_completed_solve(monkeypatch):
    greedy = _head()
    original = initialization.predict_affine
    def invalid_pair(model, X):
        if model["indices"] == [0, 1]:
            return np.full(len(X), np.inf)
        return original(model, X)
    monkeypatch.setattr(initialization, "predict_affine", invalid_pair)
    result = _head(groups=((0, 1),))
    assert result["selected"] == greedy["selected"]
    assert result["linear_solve_calls"] == greedy["linear_solve_calls"]+1
    stats = result["preferred_group_work"]
    assert stats["attempts"] == stats["successful_solves"] == stats["nonfinite_predictions"] == 1
    assert stats["failed_solves"] == 0


def test_construction_selection_never_refits_coefficients_to_construction_targets():
    X, y, C, _ = _suppressed_pair()
    greedy = _head()
    preferred_target = predict_affine(greedy["prefixes"][0], C)
    result = sparse_head(X, y, C, preferred_target, complexities=[1]*3,
                         max_terms=2, preferred_groups=((0, 1),))
    assert result["selected"]["indices"] == greedy["prefixes"][0]["indices"]
    pair = next(model for model in result["prefixes"] if model["indices"] == [0, 1])
    np.testing.assert_allclose(predict_affine(pair, X), y, atol=1e-13)


def test_public_training_preparation_retains_the_known_joint_log_bundle():
    from mysr import MySRRegressor
    from mysr.feature_engineering import (
        FEATEngineConfig, FeatureEngineeringConfig, SurrogateEngineConfig,
    )
    X = np.random.default_rng(33713).uniform(-.7, 1.6, (128, 5))
    y = (1.15+.21*X[:, 1])*np.log(2.3+.45*X[:, 4])+.085*X[:, 0]*X[:, 2]+.17
    untouched = X.tobytes(), y.tobytes()
    config = FEATEngineConfig(enabled=True, population_size=8, generations=2,
        max_evaluations=32, max_seed_nodes=24, max_depth=4, max_bundle_size=3,
        max_generated_features=3, unary_operators=("log_abs",),
        binary_operators=("add", "mul", "div"), seed_layout="screened_global",
        seed_screen_budget=32, evolution_reserve=8, proxy_model="sparse_affine",
        proxy_max_terms=3, proxy_max_complexity=30, min_validation_improvement=.03,
        seed_search=True, seed_max_terms=3, parameterized_curve_budget=512,
        parameterized_trig_budget=0, parameterized_trig_pair_budget=0,
        complexity_tiebreak=0., parameterized_curve_interactions=True,
        parameterized_curve_families=("log_abs",))
    model = MySRRegressor(maxsize=30, auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(max_generated_features=3,
            surrogate_engine=SurrogateEngineConfig(enabled=False), feat_engine=config))
    matrix, names, complexities, _ = model._fit_auto_feature_engineering(
        X, y, np.asarray([f"x{i}" for i in range(5)]), None, None, None,
        np.random.RandomState(33703))
    report = model.feature_engineering_report_
    head = report["search_initialization"]
    assert head["status"] == "proposed"
    prediction = predict_affine(head["head"], matrix)
    assert np.sqrt(np.mean((prediction-y)**2)/np.var(y)) < 1e-5
    np.testing.assert_array_equal(matrix, model.feature_engineer_.transform(X))
    restored = pickle.loads(pickle.dumps(model.feature_engineer_))
    np.testing.assert_array_equal(matrix, restored.transform(X))
    assert X.tobytes() == untouched[0] and y.tobytes() == untouched[1]
    assert list(names) == restored.get_feature_names_out()
    for i, proposal in enumerate(model.feature_engineer_.accepted_proposals_):
        assert complexities[5+i] == proposal.complexity
        assert model.engineered_feature_expressions_[proposal.name] == proposal.expression
        assert report["accepted_features"][i]["expression"] == proposal.expression
        np.testing.assert_array_equal(matrix[:, 5+i], proposal.node.evaluate(X))
    feat = next(engine for name, engine in model.feature_engineer_.engines_ if name == "feat")
    assert feat.report_["evaluations"] <= 32
    curve = feat.report_["curve_parameter_search"]
    assert curve["small_projection_solves"] == 207
    assert curve["preferred_group_work"]["successful_solves"] > 0
    assert feat.report_["proxy_work"]["preferred_group_work"]["successful_solves"] > 0
    # This public RNG produces engine seed189304242, whereas the earlier
    # private component used903577129. Here the initializer itself needs the
    # joint solve; the reversed-prefix test separately requires reuse.
    assert head["preferred_group_work"]["attempts"] == 1
    assert head["preferred_group_work"]["successful_solves"] == 1
    assert head["preferred_group_work"]["failed_solves"] == 0
