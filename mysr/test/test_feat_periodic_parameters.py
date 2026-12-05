"""Bounded periodic parameters, private splits and opt-in compatibility."""
from dataclasses import replace
import pickle

import numpy as np
import pytest

from mysr._feat_periodic_parameters import discover_periodic_atoms
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import FEATEngineConfig, FeatureDimensionSpec
from mysr.julia_import import jl


def config(**changes):
    return replace(FEATEngineConfig(enabled=True, population_size=4, generations=1,
        max_evaluations=8, max_seed_nodes=8, max_depth=3, max_bundle_size=2,
        unary_operators=("sin",), binary_operators=("add", "mul"),
        parameterized_trig_budget=1), **changes)


def data():
    X = np.random.default_rng(19931).uniform(-2, 2, (120, 3))
    y = 1.3*np.sin(1.7*X[:,0]+0.4) + 0.8*np.sin(2.3*X[:,1]-0.7) + 0.2*X[:,2]
    return X, y


@pytest.mark.parametrize("value", [True, 1.5, None, "32"])
def test_parameter_budget_requires_integer(value):
    with pytest.raises(TypeError, match="parameterized_trig_budget"):
        FEATLikeFeatureEngineer._validate_config(config(parameterized_trig_budget=value))


def test_parameter_budget_rejects_negative():
    with pytest.raises(ValueError, match="parameterized_trig_budget"):
        FEATLikeFeatureEngineer._validate_config(config(parameterized_trig_budget=-1))


def test_old_config_pickle_has_disabled_default():
    cfg = FEATEngineConfig()
    cfg.__dict__.pop("parameterized_trig_budget")
    restored = pickle.loads(pickle.dumps(cfg))
    assert restored.parameterized_trig_budget == 0
    FEATLikeFeatureEngineer._validate_config(restored)


def test_frequencies_phases_and_native_complexities():
    X, y = data()
    before = X.tobytes(), y.tobytes(), pickle.dumps(np.random.get_state())
    nodes, report = discover_periodic_atoms(X[:80], y[:80], X[80:], y[80:])
    assert len(nodes) == 2
    assert {r["column"] for r in report["selected"]} == {0,1}
    expected = {0:(1.7,0.4),1:(2.3,-0.7)}
    for item,node in zip(report["selected"],nodes):
        frequency, phase = expected[item["column"]]
        assert abs(item["frequency"]-frequency) < 1e-5
        assert abs(item["phase"]-phase) < 1e-5
        prediction = node.evaluate(X)
        np.testing.assert_allclose(prediction, np.sin(item["frequency"]*X[:,item["column"]]+item["phase"]), atol=1e-14)
        native = jl.seval('''text -> begin
            SR=MySRCore.SymbolicRegression
            o=SR.Options(;binary_operators=[+,*],unary_operators=[sin],define_helper_functions=false)
            t=SR.parse_expression(text;operators=o.operators,variable_names=["a","b","c"],node_type=SR.Node{Float64,2})
            @assert SR.check_constraints(t,o,30)
            SR.compute_complexity(t,o)
        end''')
        assert native(node.expression(["a","b","c"])) == 6
    assert report["small_projection_solves"] <= 512
    assert report["final_construction_mse"] < 1e-14
    assert before == (X.tobytes(), y.tobytes(), pickle.dumps(np.random.get_state()))


@pytest.mark.parametrize("budget", [1,5,18])
def test_projection_budget_covers_finite_difference_work(budget):
    X,y=data()
    nodes,report=discover_periodic_atoms(X[:80],y[:80],X[80:],y[80:],budget=budget)
    assert report["small_projection_solves"] <= budget
    assert report["budget_exhausted"]
    assert nodes == []


@pytest.mark.parametrize("change", [dict(max_depth=2),dict(unary_operators=("cos",)),dict(binary_operators=("add",))])
def test_unsupported_grammar_skips_without_projection(change):
    X,y=data()
    engine=FEATLikeFeatureEngineer(config(**change),random_state=19933).fit(X,y)
    report=engine.report_["periodic_parameter_search"]
    assert report["reason"] == "requires_depth3_sin_add_mul"
    assert report["small_projection_solves"] == 0


def test_dimensionful_inputs_skip_parameter_search():
    X,y=data()
    length=(1.,0.,0.,0.,0.,0.,0.)
    dimensions=FeatureDimensionSpec((length,)*3,None,"compatible")
    engine=FEATLikeFeatureEngineer(config(),dimension_spec=dimensions,random_state=19933).fit(X,y)
    report=engine.report_["periodic_parameter_search"]
    assert report["reason"] == "no_dimensionally_eligible_columns"
    assert report["small_projection_solves"] == 0


def test_enabled_report_does_not_leak_into_disabled_refit():
    X,y=data()
    engine=FEATLikeFeatureEngineer(config(),random_state=19933).fit(X,y)
    assert "periodic_parameter_search" in engine.report_
    engine.config=replace(engine.config,parameterized_trig_budget=0)
    engine.fit(X,y)
    assert "periodic_parameter_search" not in engine.report_
    assert "no_constant_optimization" in engine.report_["limitations"]


@pytest.mark.parametrize("case", ["constant_inputs","few_degrees","constant_target","overflow_scale"])
def test_numerically_unsupported_projections_skip(case):
    X,y=data()
    if case == "constant_inputs": X[:]=1
    elif case == "few_degrees": X=np.ones((120,80))
    elif case == "constant_target": y[:]=1
    else: X[:,0]*=1e200
    nodes,report=discover_periodic_atoms(X[:80],y[:80],X[80:],y[80:])
    assert nodes == []
    assert report["status"] == "skipped"
    assert report["small_projection_solves"] == 0


def test_projection_failure_keeps_a_truthful_count(monkeypatch):
    X,y=data()
    def fail(*args,**kwargs):
        raise np.linalg.LinAlgError("controlled failure")
    monkeypatch.setattr(np.linalg,"lstsq",fail)
    nodes,report=discover_periodic_atoms(X[:80],y[:80],X[80:],y[80:])
    assert nodes == []
    assert report["reason"] == "numerical_projection_failure"
    assert report["small_projection_solves"] == 1
