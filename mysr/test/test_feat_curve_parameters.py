"""Bounded nonperiodic atoms, private splits and unchanged disabled behavior."""
from dataclasses import replace
import pickle

import numpy as np
import pytest

from mysr._feat_curve_parameters import discover_curve_atoms
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureComplexitySpec,
    FeatureDimensionSpec,
    FeatureNode,
)
from mysr.julia_import import jl


def config(**changes):
    return replace(FEATEngineConfig(enabled=True, population_size=4, generations=1,
        max_evaluations=8, max_seed_nodes=8, max_depth=3, max_bundle_size=2,
        max_generated_features=2, unary_operators=("exp", "reciprocal"),
        binary_operators=("add", "mul", "div"), proxy_model="sparse_affine",
        proxy_max_terms=3, proxy_max_complexity=30, complexity_tiebreak=0.,
        parameterized_curve_budget=512), **changes)


def data():
    X = np.random.default_rng(20941).uniform(.2, 2.7, (112, 3))
    y = 1.4*np.exp(-1.3*X[:, 0]) + .8*np.exp(.7*X[:, 1]) + .13*X[:, 2] + .2
    return X, y


@pytest.mark.parametrize("value", [True, 1.5, None, "32"])
def test_curve_budget_requires_integer(value):
    with pytest.raises(TypeError, match="parameterized_curve_budget"):
        FEATLikeFeatureEngineer._validate_config(config(parameterized_curve_budget=value))


def test_negative_curve_budget_rejected():
    with pytest.raises(ValueError, match="parameterized_curve_budget"):
        FEATLikeFeatureEngineer._validate_config(config(parameterized_curve_budget=-1))


def test_old_config_pickle_uses_disabled_default():
    cfg = FEATEngineConfig()
    assert cfg.parameterized_curve_budget == 0
    cfg.__dict__.pop("parameterized_curve_budget")
    restored = pickle.loads(pickle.dumps(cfg))
    assert restored.parameterized_curve_budget == 0
    FEATLikeFeatureEngineer._validate_config(restored)


def test_two_exponentials_keep_their_family_until_joint_refinement():
    X, y = data()
    before = X.tobytes(), y.tobytes(), pickle.dumps(np.random.get_state())
    nodes, report = discover_curve_atoms(X[:76], y[:76], X[76:], y[76:])
    assert len(nodes) == 2
    assert all(item["family"] == "exp" for item in report["selected"])
    assert report["final_train_mse"] < 1e-18
    assert report["final_construction_mse"] < 1e-18
    assert any(tuple(sorted(a[0] for a in row["atoms"])) == ("exp", "exp")
               for row in report["refinement_candidates"])
    assert before == (X.tobytes(), y.tobytes(), pickle.dumps(np.random.get_state()))
    assert report["small_projection_solves"] <= 512


def test_reciprocal_and_exp_atoms_have_native_expanded_complexity():
    X, y = data()
    y = 1.1*np.exp(-.6*X[:, 0]) + .7/(X[:, 1]+.9) + .2*X[:, 2]
    nodes, report = discover_curve_atoms(X[:76], y[:76], X[76:], y[76:])
    assert {r["family"] for r in report["selected"]} == {"exp", "reciprocal"}
    assert report["final_construction_mse"] < 1e-18
    native = jl.seval('''text -> begin
        SR=MySRCore.SymbolicRegression
        o=SR.Options(;binary_operators=[+,*,/],unary_operators=[exp],define_helper_functions=false)
        t=SR.parse_expression(text;operators=o.operators,variable_names=["a","b","c"],node_type=SR.Node{Float64,2})
        @assert SR.check_constraints(t,o,30)
        SR.compute_complexity(t,o)
    end''')
    for node, item in zip(nodes, report["selected"]):
        argument = item["slope"]*X[:, item["column"]]+item["intercept"]
        expected = np.exp(argument) if item["family"] == "exp" else 1./argument
        np.testing.assert_allclose(node.evaluate(X), expected, rtol=2e-14, atol=2e-14)
        assert native(node.expression(["a", "b", "c"])) == node.ast_complexity(FeatureComplexitySpec.from_user(3))


@pytest.mark.parametrize("budget", [0, 1, 7, 64])
def test_budget_counts_every_actual_projection(monkeypatch, budget):
    X, y = data()
    original = np.linalg.lstsq
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", counted)
    _, report = discover_curve_atoms(X[:76], y[:76], X[76:], y[76:], budget=budget)
    assert len(calls) == report["small_projection_solves"] <= budget
    assert report["validation_target_access"] is False


def test_affine_and_constant_targets_do_not_create_atoms():
    X, _ = data()
    for y in (1.2*X[:, 0]-.3*X[:, 2]+.2, np.full(len(X), 1.5)):
        nodes, report = discover_curve_atoms(X[:76], y[:76], X[76:], y[76:])
        assert not nodes
        assert report["small_projection_solves"] <= 1


@pytest.mark.parametrize("change", [dict(max_depth=2), dict(binary_operators=("add",)),
                                   dict(unary_operators=("sin",))])
def test_unsupported_grammar_skips_without_projections(change):
    X, y = data()
    engine = FEATLikeFeatureEngineer(config(**change), random_state=20943).fit(X, y)
    assert engine.report_["curve_parameter_search"]["small_projection_solves"] == 0


def test_dimensionful_offsets_are_not_invented():
    X, y = data()
    length = (1., 0., 0., 0., 0., 0., 0.)
    engine = FEATLikeFeatureEngineer(config(), random_state=20943,
        dimension_spec=FeatureDimensionSpec((length,)*3, None, "compatible")).fit(X, y)
    report = engine.report_["curve_parameter_search"]
    assert report["reason"] == "no_dimensionally_eligible_columns"
    assert report["small_projection_solves"] == 0


def test_disabled_default_preserves_legacy_config_results():
    X, y = data()
    cfg = config(parameterized_curve_budget=0)
    legacy = replace(cfg)
    legacy.__dict__.pop("parameterized_curve_budget")
    first = FEATLikeFeatureEngineer(cfg, random_state=20943).fit(X, y)
    second = FEATLikeFeatureEngineer(legacy, random_state=20943).fit(X, y)
    assert first.report_ == second.report_
    np.testing.assert_array_equal(first.transform(X), second.transform(X))
    assert "curve_parameter_search" not in first.report_


def test_enabled_report_is_cleared_on_disabled_refit():
    X, y = data()
    engine = FEATLikeFeatureEngineer(config(), random_state=20943).fit(X, y)
    report = engine.report_["curve_parameter_search"]
    assert report["supported_nodes"] == 2
    assert report["small_projection_solves"] <= 512
    assert engine.report_["evaluations"] <= 8
    engine.config = replace(engine.config, parameterized_curve_budget=0)
    engine.fit(X, y)
    assert "curve_parameter_search" not in engine.report_


def test_full_training_support_rejects_a_proposed_pole(monkeypatch):
    import mysr._feat_curve_parameters as module
    X, y = data()
    node = FeatureNode("reciprocal", (FeatureNode("add", (
        FeatureNode.variable(0), FeatureNode.constant(-X[-1, 0]))),))

    def proposed(*args, **kwargs):
        return [node], dict(status="completed", solve_budget=512,
            small_projection_solves=1, optimizer_calls=0, validation_target_access=False)

    monkeypatch.setattr(module, "discover_curve_atoms", proposed)
    engine = FEATLikeFeatureEngineer(config(), random_state=20943).fit(X, y)
    assert engine.report_["curve_parameter_search"]["supported_nodes"] == 0


def test_failed_projection_is_counted_and_keeps_a_reason(monkeypatch):
    X, y = data()

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("projection unavailable")

    monkeypatch.setattr(np.linalg, "lstsq", fail)
    nodes, report = discover_curve_atoms(X[:76], y[:76], X[76:], y[76:])
    assert not nodes
    assert report["reason"] == "numerical_baseline_failure"
    assert report["small_projection_solves"] == report["failed_projection_attempts"] == 1


@pytest.mark.parametrize("family", ["exp", "reciprocal"])
def test_joint_curve_features_reach_the_actual_search_seed(family):
    from mysr._feature_initialization import build_seed, predict_affine
    from mysr.feat_engine import FeatureEngineeringEnsemble

    X, y = data()
    if family == "reciprocal":
        y = 1.1*np.exp(-.6*X[:, 0]) + .7/(X[:, 1]+.9) + .2*X[:, 2]
    engine = FEATLikeFeatureEngineer(config(population_size=8,
        max_evaluations=32, max_seed_nodes=24, max_depth=4,
        evolution_reserve=8, seed_layout="screened_global"),
        random_state=20943).fit(X, y)
    assert engine.report_["curve_parameter_search"]["joint_seed_evaluation"]["status"] == "scored"
    assert len(engine.accepted_proposals_) == 2
    ensemble = FeatureEngineeringEnsemble([("feat", engine)],
        ["x0", "x1", "x2"], max_generated_features=2)
    proposals = ensemble.accepted_proposals_
    names = ["x0", "x1", "x2"]+[p.name for p in proposals]
    costs = [1., 1., 1.]+[p.complexity for p in proposals]
    seed = build_seed(ensemble, engine, X, y, names, costs, max_terms=3, maxsize=30)
    assert seed["status"] == "proposed"
    assert set(seed["required_features"]) == {"x2", *(p.name for p in proposals)}
    prediction = predict_affine(seed["head"], ensemble.transform(X))
    assert np.mean((prediction-y)**2)/np.var(y) < 1e-12
    assert engine.report_["evaluations"] <= 32
    assert engine.report_["evaluation_allocation"]["initialization_evaluations"] <= 24
    assert not hasattr(engine, "_curve_seed_bundle_")


@pytest.mark.parametrize("budget", [4, 8, 16])
def test_joint_proposal_uses_one_existing_evaluation_slot(budget):
    X, y = data()
    engine = FEATLikeFeatureEngineer(config(max_evaluations=budget),
        random_state=20943).fit(X, y)
    assert engine.report_["evaluations"] <= budget
    assert engine.report_["curve_parameter_search"]["joint_seed_evaluation"]["evaluations"] == 1
    assert engine.report_["status"] == "ok"
    assert engine.accepted_bundles_
    assert not hasattr(engine, "_curve_seed_bundle_")


@pytest.mark.parametrize("truncate,duplicate", [(True, False), (False, True)])
def test_only_distinct_retained_atoms_form_a_joint_seed(monkeypatch, truncate, duplicate):
    import mysr._feat_curve_parameters as module

    X, y = data()
    nodes, report = discover_curve_atoms(X[:76], y[:76], X[76:], y[76:])
    assert len(nodes) == 2
    if duplicate:
        nodes = [nodes[0], nodes[0]]
    monkeypatch.setattr(module, "discover_curve_atoms", lambda *a, **kw: (nodes, dict(report)))
    engine = FEATLikeFeatureEngineer(config(max_seed_nodes=1 if truncate else 8),
        random_state=20943).fit(X, y)
    actual = engine.report_["curve_parameter_search"]
    assert actual["retained_seed_nodes"] == 1
    assert "joint_seed_evaluation" not in actual
    assert not hasattr(engine, "_curve_seed_bundle_")


def test_failed_fit_clears_prepared_joint_state(monkeypatch):
    X, y = data()
    original = FEATLikeFeatureEngineer._make_seed_nodes

    def fail(self, *args):
        original(self, *args)
        assert len(self._curve_seed_bundle_) == 2
        raise RuntimeError("injected initialization failure")

    monkeypatch.setattr(FEATLikeFeatureEngineer, "_make_seed_nodes", fail)
    engine = FEATLikeFeatureEngineer(config(), random_state=20943)
    with pytest.raises(RuntimeError, match="injected initialization failure"):
        engine.fit(X, y)
    assert not hasattr(engine, "_curve_seed_bundle_")
