"""Pole refinement must preserve graph identity, budgets and failure evidence."""
import copy
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mysr import _feat_reciprocal_pole as module
from mysr._feat_reciprocal_pole import refit_reciprocal_pole_initialization
from dataclasses import replace
from mysr.feat_engine import FeatureEngineeringEnsemble
from mysr.feature_engineering import FeatureNode
from mysr._feature_initialization import fit_affine, formula, predict_affine
from mysr.test.test_feat_log_refit import _fixture as gauge_fixture


def _fixture():
    X, _, old, engine, report, costs = gauge_fixture()
    names = list(old.variable_names_in_)
    atom = module._reciprocal_atom(.6, -2.8, 3)
    nodes = (atom, FeatureNode("mul", (FeatureNode.variable(2), atom)),
             FeatureNode("mul", (FeatureNode.variable(0), FeatureNode.variable(4))))
    proposals = [replace(p, node=node, expression=node.expression(names),
        complexity=node.ast_complexity(costs), depth=node.depth)
        for p, node in zip(old.accepted_proposals_, nodes)]
    bundles = [replace(bundle, nodes=nodes, expressions=tuple(node.expression(names) for node in nodes))
        for bundle in old.accepted_bundles_]
    engine.accepted_proposals_ = engine.proposals_ = proposals
    engine.accepted_bundles_ = bundles
    engine.config = SimpleNamespace(parameterized_curve_families=("reciprocal",), parameterized_curve_budget=512)
    engine.report_["curve_parameter_search"] = dict(selected_shape=dict(family="reciprocal", column=3,
        modulator=2, slope=.6, intercept=-2.8), small_projection_solves=200,
        failed_projection_attempts=0, optimizer_calls=2)
    ensemble = FeatureEngineeringEnsemble([("feat", engine)], names, max_generated_features=3)
    y = (.95-.2*X[:, 2])/(X[:, 3]-3.8)+.1*X[:, 0]*X[:, 4]+.15
    y += np.random.default_rng(33929).normal(0, .001, len(y))
    head = fit_affine(ensemble.transform(X), y, [5, 6, 7])
    report.update(head=head, formulas=[formula(head, ensemble.get_feature_names_out())])
    return X, y, ensemble, engine, report, costs


def test_pole_refit_is_transactional_and_matches_independent_linear_oracle():
    X, y, ensemble, engine, report, costs = _fixture()
    original = pickle.dumps((ensemble, report, engine))
    result, head = refit_reciprocal_pole_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    receipt = head["reciprocal_pole_refit"]
    assert receipt["status"] == "accepted" and receipt["fixed_structure"]
    assert pickle.dumps((ensemble, report, engine)) == original
    old = predict_affine(report["head"], ensemble.transform(X))
    new = predict_affine(head["head"], result.transform(X))
    assert np.mean((new-y)**2) < np.mean((old-y)**2)
    design = np.column_stack([result.transform(X)[:, 5:8], np.ones(len(X))])
    q, r = np.linalg.qr(design, mode="reduced")
    oracle = design@np.linalg.solve(r, q.T@y)
    np.testing.assert_allclose(new, oracle, rtol=2e-11, atol=2e-12)
    assert 0 < receipt["projection_attempts"] <= 32
    assert receipt["projection_attempts"] == len(receipt["profiles"])
    assert head["linear_solve_calls"] == report["linear_solve_calls"]+receipt["linear_solve_calls"]
    assert receipt["candidate_pole"] > X[:, 3].max()
    curve = result.report_["engine_reports"]["feat"]["curve_parameter_search"]
    assert curve["small_projection_solves"] == 200+receipt["projection_attempts"] <= 512
    assert head["internal_validation_nmse"] == report["internal_validation_nmse"]
    assert head["internal_validation_scope"] == "before_full_training_parameter_refit"
    for proposal, record in zip(result.accepted_proposals_, result.report_["accepted_features"]):
        assert proposal.expression == proposal.node.expression(result.variable_names_in_) == record["expression"]
        assert proposal.complexity == proposal.node.ast_complexity(costs)
    for bundle, record in zip(result.accepted_bundles_, result.report_["accepted_bundles"]):
        assert list(bundle.expressions) == record["expressions"]
        assert bundle.expressions == tuple(node.expression(result.variable_names_in_) for node in bundle.nodes)


@pytest.mark.parametrize("operation", ["deepcopy", "pickle"])
def test_pole_graph_survives_copy_and_serialization(operation):
    X, y, ensemble, engine, report, costs = _fixture()
    pair = refit_reciprocal_pole_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    restored = copy.deepcopy(pair) if operation == "deepcopy" else pickle.loads(pickle.dumps(pair))
    np.testing.assert_array_equal(restored[0].transform(X), pair[0].transform(X))
    assert restored[1] == pair[1]


def test_fresh_process_replays_pole_graph_without_julia(tmp_path):
    X, y, ensemble, engine, report, costs = _fixture()
    pair = refit_reciprocal_pole_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    (tmp_path/"state.pkl").write_bytes(pickle.dumps(pair))
    np.savez(tmp_path/"inputs.npz", X=X, expected=pair[0].transform(X))
    script = '''import pickle,sys,types
from pathlib import Path
package=types.ModuleType('mysr');package.__path__=[sys.argv[1]];sys.modules['mysr']=package
import numpy as np
folder=Path(sys.argv[2])
ensemble,head=pickle.loads((folder/'state.pkl').read_bytes())
with np.load(folder/'inputs.npz') as arrays:
    np.testing.assert_array_equal(ensemble.transform(arrays['X']),arrays['expected'])
assert head['reciprocal_pole_refit']['status']=='accepted'
assert 'juliacall' not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve().parents[1]), str(tmp_path)],
        check=False, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("kind", ["disabled", "not_proposed", "no_modulator", "budget", "raw_column", "nonfinite"])
def test_unsupported_or_unbudgeted_head_declines_without_work(kind):
    X, y, ensemble, engine, report, costs = _fixture()
    if kind == "disabled":
        engine.config.parameterized_curve_families = ("exp",)
    elif kind == "not_proposed":
        report["status"] = "skipped"
    elif kind == "no_modulator":
        engine.report_["curve_parameter_search"]["selected_shape"]["modulator"] = None
    elif kind == "budget":
        ensemble.report_["engine_reports"]["feat"]["curve_parameter_search"]["small_projection_solves"] = 510
    elif kind == "raw_column":
        report["head"]["indices"][0] = 0
    else:
        X[0, 0] = np.nan
    original = pickle.dumps((ensemble, report, engine))
    result, head = refit_reciprocal_pole_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    assert result is ensemble and head["reciprocal_pole_refit"]["status"] == "declined"
    assert head["reciprocal_pole_refit"]["projection_attempts"] == 0
    assert pickle.dumps((ensemble, report, engine)) == original


@pytest.mark.parametrize("kind", ["solver", "representation", "cost", "worse"])
def test_failed_refit_preserves_the_graph_and_records_attempted_work(kind, monkeypatch):
    X, y, ensemble, engine, report, costs = _fixture()
    original = pickle.dumps((ensemble, report, engine))
    expected = ensemble.transform(X)
    if kind == "solver":
        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("registered projection failure")
        monkeypatch.setattr(module.np.linalg, "lstsq", fail)
    elif kind == "representation":
        atom = module._reciprocal_atom
        monkeypatch.setattr(module, "_reciprocal_atom", lambda slope, intercept, column:
            atom(slope, intercept+.2 if slope == 1. else intercept, column))
    elif kind == "cost":
        monkeypatch.setattr(module.FeatureNode, "ast_complexity", lambda *args: 0.)
    else:
        solve = module.np.linalg.lstsq
        def perturb(*args, **kwargs):
            fitted = solve(*args, **kwargs)
            beta = fitted[0].copy(); beta[-1] += 100.
            return (beta, *fitted[1:])
        monkeypatch.setattr(module.np.linalg, "lstsq", perturb)
    with np.errstate(invalid="ignore"):
        result, head = refit_reciprocal_pole_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    receipt = head["reciprocal_pole_refit"]
    assert receipt["status"] == "declined" and 0 < receipt["projection_attempts"] <= 32
    assert head["head"] == report["head"] and head["formulas"] == report["formulas"]
    np.testing.assert_array_equal(result.transform(X), expected)
    assert pickle.dumps((ensemble, report, engine)) == original
    assert result.report_["engine_reports"]["feat"]["curve_parameter_search"]["small_projection_solves"] == 200+receipt["projection_attempts"]
    if kind == "solver":
        assert receipt["failed_projection_attempts"] == receipt["projection_attempts"]
        assert receipt["linear_solve_calls"] == 0


def test_small_remaining_budget_is_a_hard_cap():
    X, y, ensemble, engine, report, costs = _fixture()
    ensemble.report_["engine_reports"]["feat"]["curve_parameter_search"]["small_projection_solves"] = 509
    result, head = refit_reciprocal_pole_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    assert head["reciprocal_pole_refit"]["solve_budget"] == 3
    assert head["reciprocal_pole_refit"]["projection_attempts"] <= 3
    assert result.report_["engine_reports"]["feat"]["curve_parameter_search"]["small_projection_solves"] <= 512


def test_automatic_reciprocal_family_uses_the_same_guarded_refit():
    X, y, ensemble, engine, report, costs = _fixture()
    engine.config.parameterized_curve_families = None
    result, head = refit_reciprocal_pole_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    assert head["reciprocal_pole_refit"]["status"] == "accepted"
    assert head["reciprocal_pole_refit"]["projection_attempts"] <= 32
    assert np.isfinite(result.transform(X)).all()
