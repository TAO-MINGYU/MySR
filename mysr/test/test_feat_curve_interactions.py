"""Conditional curve proposals: real recovery, bounded work and public guards."""
from dataclasses import replace
import pickle

import numpy as np
import pytest

from mysr import _feat_curve_interactions as kernel
from mysr._feature_initialization import build_seed, predict_affine
from mysr.feat_engine import FEATLikeFeatureEngineer, FeatureEngineeringEnsemble
from mysr.feature_engineering import FEATEngineConfig, FeatureComplexitySpec
from mysr.julia_import import jl


def config(**kw):
    return replace(FEATEngineConfig(enabled=True,population_size=8,generations=2,
        max_evaluations=32,max_seed_nodes=24,max_depth=4,max_bundle_size=3,
        max_generated_features=3,unary_operators=("exp","reciprocal"),
        binary_operators=("add","mul","div"),seed_layout="screened_global",
        seed_screen_budget=32,evolution_reserve=8,proxy_model="sparse_affine",
        proxy_max_terms=3,proxy_max_complexity=30,min_validation_improvement=.03,
        seed_search=True,seed_max_terms=3,parameterized_curve_budget=512,
        parameterized_curve_interactions=True,complexity_tiebreak=0.),**kw)


def data():
    X=np.random.default_rng(20971).uniform(.2,2.2,(256,4))
    y=(1.2+.4*X[:,0])*np.exp(-.7*X[:,2])+.15*X[:,0]+.21
    return X,y


@pytest.mark.parametrize("value",[None,0,1,"true",np.bool_(True)])
def test_interaction_option_requires_real_boolean(value):
    with pytest.raises(TypeError,match="parameterized_curve_interactions"):
        FEATLikeFeatureEngineer._validate_config(config(parameterized_curve_interactions=value))


def test_old_config_pickle_keeps_original_curve_mode():
    cfg=FEATEngineConfig()
    cfg.__dict__.pop("parameterized_curve_interactions",None)
    restored=pickle.loads(pickle.dumps(cfg))
    assert restored.parameterized_curve_interactions is False
    FEATLikeFeatureEngineer._validate_config(restored)


@pytest.mark.parametrize("budget",[0,1,2,3,7,64,512])
def test_projection_factorizations_never_exceed_budget(monkeypatch,budget):
    X,y=data();calls=[]
    original=np.linalg.lstsq
    def counted(*a,**kw):
        calls.append(1)
        return original(*a,**kw)
    monkeypatch.setattr(np.linalg,"lstsq",counted)
    monkeypatch.setattr(kernel,"sparse_head",lambda *a,**kw:dict(selected=None,linear_solve_calls=0))
    _,report=kernel.discover_modulated_curve(X[:76],y[:76],X[76:102],y[76:102],budget=budget)
    assert len(calls)==report["small_projection_solves"]<=budget
    assert report["physical_work_complete"] is False
    assert report["validation_target_access"] is False


@pytest.mark.parametrize("budget",[-1,True,1.5])
def test_invalid_numeric_budget_is_rejected(budget):
    X,y=data()
    with pytest.raises((TypeError,ValueError)):
        kernel.discover_modulated_curve(X[:76],y[:76],X[76:102],y[76:102],budget=budget)


@pytest.mark.parametrize("control",["constant","affine","nonfinite","wide"])
def test_safe_fallbacks_do_not_generate_curve_nodes(control):
    X,y=data()
    if control=="constant":y[:]=1.7
    if control=="affine":y=1.4*X[:,0]-.35*X[:,2]+.3
    if control=="nonfinite":X[0,0]=np.inf
    if control=="wide":X=np.zeros((256,2000))
    nodes,report=kernel.discover_modulated_curve(X[:76],y[:76],X[76:102],y[76:102])
    assert not nodes
    assert report["small_projection_solves"]<=1
    assert report["reason"]


def test_numerical_projection_failure_is_a_reported_fallback(monkeypatch):
    X,y=data()
    def fail(*a,**kw):raise np.linalg.LinAlgError("injected failure")
    monkeypatch.setattr(np.linalg,"lstsq",fail)
    nodes,report=kernel.discover_modulated_curve(X[:76],y[:76],X[76:102],y[76:102])
    assert not nodes
    assert report["small_projection_solves"]==report["failed_projection_attempts"]==1
    assert report["reason"]=="numerical_projection_unavailable"


def test_sparse_numerical_failure_is_a_reported_fallback(monkeypatch):
    X,y=data()
    def fail(*a,**kw):raise np.linalg.LinAlgError("injected sparse failure")
    monkeypatch.setattr(kernel,"sparse_head",fail)
    nodes,report=kernel.discover_modulated_curve(X[:76],y[:76],X[76:102],y[76:102])
    assert not nodes and report["failed_sparse_heads"]>0
    assert report["reason"]=="no_sparse_projection"


def test_dimensionally_eligible_columns_restrict_shape_search():
    X,y=data()
    _,report=kernel.discover_modulated_curve(X[:76],y[:76],X[76:102],y[76:102],eligible_columns=[2])
    assert report["selected_shape"]["column"]==2
    nodes,report=kernel.discover_modulated_curve(X[:76],y[:76],X[76:102],y[76:102],eligible_columns=[])
    assert not nodes and report["small_projection_solves"]==0


def test_custom_costs_reach_sparse_selection_and_native_ast(monkeypatch):
    X,y=data()
    costs=FeatureComplexitySpec.from_user(4,[2.,3.,4.,5.],2.,{"+":2.,"*":3.,"/":4.,"exp":5.})
    original=kernel.sparse_head;records=[]
    def recorded(*a,**kw):
        records.append(kw)
        return original(*a,**kw)
    monkeypatch.setattr(kernel,"sparse_head",recorded)
    nodes,report=kernel.discover_modulated_curve(X[:76],y[:76],X[76:102],y[76:102],
        complexity_spec=costs,max_complexity=100)
    assert nodes and report["small_projection_solves"]<=512
    assert all(r["complexities"][:4]==[2.,3.,4.,5.] and r["constant_cost"]==2.
        and r["mul_cost"]==3. and r["add_cost"]==2. for r in records)
    native=jl.seval('''text -> begin
        SR=MySRCore.SymbolicRegression
        o=SR.Options(;binary_operators=[+,*,/],unary_operators=[exp],
            complexity_of_variables=[2.,3.,4.,5.],complexity_of_constants=2.,
            complexity_of_operators=Dict((+) => 2.,(*) => 3.,(/) => 4.,exp => 5.),define_helper_functions=false)
        t=SR.parse_expression(text;operators=o.operators,variable_names=["a","b","c","d"],node_type=SR.Node{Float64,2})
        SR.compute_complexity(t,o)
    end''')
    for node in nodes:
        assert native(node.expression(["a","b","c","d"]))==round(node.ast_complexity(costs))


def test_actual_feat_seed_recovers_modulation_on_unread_rows():
    X,y=data();before=X.tobytes(),y.tobytes(),pickle.dumps(np.random.get_state())
    engine=FEATLikeFeatureEngineer(config(),random_state=20983).fit(X[:128],y[:128],variable_names=["a","b","c","d"])
    ensemble=FeatureEngineeringEnsemble([("feat",engine)],["a","b","c","d"],max_generated_features=3)
    names=["a","b","c","d"]+[p.name for p in ensemble.accepted_proposals_]
    costs=[1.]*4+[p.complexity for p in ensemble.accepted_proposals_]
    head=build_seed(ensemble,engine,X[:128],y[:128],names,costs,max_terms=3,maxsize=30)
    assert head["status"]=="proposed"
    prediction=predict_affine(head["head"],ensemble.transform(X[128:]))
    assert np.sqrt(np.mean((prediction-y[128:])**2)/np.var(y[128:]))<1e-5
    report=engine.report_["curve_parameter_search"]
    assert report["basis_mode"]=="conditionally_selected_single_curve_modulator"
    assert report["small_projection_solves"]<=512 and report["linear_rhs_targets"]>report["small_projection_solves"]
    assert engine.report_["evaluations"]<=32
    assert not hasattr(engine,"_curve_seed_bundle_")
    assert before==(X.tobytes(),y.tobytes(),pickle.dumps(np.random.get_state()))


@pytest.mark.parametrize("changes",[{"max_depth":3},{"unary_operators":("sin",)},
    {"binary_operators":("add",)},{"parameterized_curve_budget":0},
    {"parameterized_curve_interactions":False}])
def test_unsupported_or_disabled_modes_do_not_call_new_solver(monkeypatch,changes):
    X,y=data()
    def fail(*a,**kw):raise AssertionError("new curve solver must not run")
    monkeypatch.setattr(kernel,"discover_modulated_curve",fail)
    FEATLikeFeatureEngineer(config(**changes),random_state=20983).fit(X[:128],y[:128])
