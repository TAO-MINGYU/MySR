"""Non-log bundles need the same bounded affine grouping as logarithms."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mysr._feat_sparse_proxy import score
from mysr._feature_initialization import build_seed, predict_affine
from mysr.feat_engine import FEATLikeFeatureEngineer, FeatureEngineeringEnsemble
from mysr.feature_engineering import FEATEngineConfig, FeatureComplexitySpec, FeatureNode, FeatureProposal


def _fixture():
    rng = np.random.default_rng(34019)
    X = rng.normal(size=(120, 3))
    X[:, 1] = rng.uniform(-np.pi, np.pi, len(X))
    target = np.sin(X[:, 1])
    X[:, 2] = .8*target+.6*np.cos(X[:, 1])
    nodes = tuple(FeatureNode("add", (FeatureNode.variable(0),
        FeatureNode("mul", (FeatureNode.constant(sign*.1),
                            FeatureNode("sin", (FeatureNode.variable(1),))))))
        for sign in (1., -1.))
    costs = FeatureComplexitySpec.from_user(3)
    names = ["x0", "x1", "x2"]
    proposals = [FeatureProposal(operator="feat_evolved", left_index=0, right_index=0,
        name=f"feat_v1_{i}", expression=node.expression(names), node=node,
        feature_kind="feat_evolved", complexity=node.ast_complexity(costs), depth=node.depth,
        invariance_score=0., relevance_score=1., support_fraction=1., accepted=True)
        for i, node in enumerate(nodes)]
    engine = SimpleNamespace(config=FEATEngineConfig(proxy_model="sparse_affine",
        proxy_max_terms=2, proxy_max_complexity=30, min_validation_improvement=.001),
        n_features_in_=3, complexity_spec_=costs, accepted_proposals_=proposals,
        proposals_=proposals, accepted_bundles_=[], report_={"baseline_validation_nmse": 1.},
        _node_complexity=lambda node: node.ast_complexity(costs), _nmse=FEATLikeFeatureEngineer._nmse)
    for stage, sl in (("train",slice(0,72)),("construction",slice(72,96)),("validation",slice(96,120))):
        setattr(engine,"_values_"+stage,X[sl]);setattr(engine,"_target_"+stage,target[sl])
    ensemble = FeatureEngineeringEnsemble([("feat",engine)],names,max_generated_features=2)
    nodes = tuple(proposal.node for proposal in ensemble.accepted_proposals_)
    return X,target,engine,ensemble,nodes


def test_nonlog_sparse_proxy_scores_a_supplied_periodic_bundle_jointly():
    X,y,engine,ensemble,nodes = _fixture()
    assert engine.config.parameterized_curve_families is None
    matrix = ensemble.transform(X)
    cnmse,vnmse,_,_ = score(engine,nodes,matrix[:72],matrix[72:96],matrix[96:])
    assert cnmse < 1e-20 and vnmse < 1e-20
    work = engine._sparse_proxy_work_["preferred_group_work"]
    assert work["attempts"] == work["successful_solves"] == 1
    assert work["failed_solves"] == 0
    selected = engine._sparse_proxy_models_[tuple(node.signature for node in nodes)]["model"]
    assert selected["indices"] == [3,4]


def test_nonlog_initializer_uses_the_same_joint_sparse_objective():
    X,y,engine,ensemble,_ = _fixture()
    names=ensemble.get_feature_names_out();costs=[1.]*3+[p.complexity for p in ensemble.accepted_proposals_]
    result=build_seed(ensemble,engine,X,y,names,costs,max_terms=2,maxsize=30)
    assert result["status"] == "proposed" and result["head"]["indices"] == [3,4]
    np.testing.assert_allclose(predict_affine(result["head"],ensemble.transform(X)),y,rtol=2e-12,atol=2e-12)
    assert result["preferred_group_work"]["attempts"] == 1
    assert result["linear_solve_calls"] <= 4  # Two greedy prefixes, one group, one refit.


def test_ridge_initializer_preserves_the_legacy_no_group_path():
    X,y,engine,ensemble,_ = _fixture()
    engine.config=replace(engine.config,proxy_model="ridge")
    result=build_seed(ensemble,engine,X,y,ensemble.get_feature_names_out(),
        [1.]*3+[p.complexity for p in ensemble.accepted_proposals_],max_terms=2,maxsize=30)
    assert "preferred_group_work" not in result
    assert result["linear_solve_calls"] <= 3


@pytest.mark.parametrize("restriction", ["terms","expanded_cost"])
def test_generic_proxy_cannot_bypass_term_or_expanded_cost_limits(restriction):
    X,_,engine,ensemble,nodes = _fixture()
    if restriction == "terms":engine.config=replace(engine.config,proxy_max_terms=1)
    else:engine.config=replace(engine.config,proxy_max_complexity=10)
    matrix=ensemble.transform(X)
    cnmse,_,_,_=score(engine,nodes,matrix[:72],matrix[72:96],matrix[96:])
    work=engine._sparse_proxy_work_["preferred_group_work"]
    assert work["attempts"] == 0 and work["groups_skipped"] == 1
    assert cnmse > 1e-5
