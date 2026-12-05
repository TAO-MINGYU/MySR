"""Mixed-frequency recovery, finite budgets, units and disabled compatibility."""
import pickle
from dataclasses import replace

import numpy as np
import pytest

from mysr._feat_periodic_pairs import discover_periodic_pair
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import FEATEngineConfig, FeatureDimensionSpec
from mysr.julia_import import jl


def data(scaled=False):
    X = np.random.default_rng(20041).uniform(-2, 2, (120, 4))
    if scaled:
        y = 1.2 * np.sin(1.4 * X[:, 1] - .9 * X[:, 3] + .35) + .2 * X[:, 0]
        X *= [1., .03, 1., 20.]
    else:
        y = 1.2 * np.sin(1.4 * X[:, 0] - .9 * X[:, 2] + .35) + .2 * X[:, 1]
    return X, y


def config(**changes):
    return replace(FEATEngineConfig(enabled=True, population_size=4, generations=1,
        max_evaluations=8, max_seed_nodes=8, max_depth=4, max_bundle_size=2,
        unary_operators=("sin",), binary_operators=("add", "mul"),
        parameterized_trig_pair_budget=1), **changes)


@pytest.mark.parametrize("value", [True, 1.5, None, "32"])
def test_pair_budget_requires_integer(value):
    with pytest.raises(TypeError, match="parameterized_trig_pair_budget"):
        FEATLikeFeatureEngineer._validate_config(config(parameterized_trig_pair_budget=value))


def test_pair_budget_rejects_negative():
    with pytest.raises(ValueError, match="parameterized_trig_pair_budget"):
        FEATLikeFeatureEngineer._validate_config(config(parameterized_trig_pair_budget=-1))


def test_old_config_pickle_defaults_pair_search_off():
    cfg = FEATEngineConfig()
    cfg.__dict__.pop("parameterized_trig_pair_budget")
    restored = pickle.loads(pickle.dumps(cfg))
    assert restored.parameterized_trig_pair_budget == 0
    FEATLikeFeatureEngineer._validate_config(restored)


@pytest.mark.parametrize("scaled", [False, True])
def test_pair_recovery_negative_frequency_scale_native_cost_and_no_rng_mutation(scaled):
    X, y = data(scaled)
    before = X.tobytes(), y.tobytes(), pickle.dumps(np.random.get_state())
    nodes, report = discover_periodic_pair(X[:80], y[:80], X[80:], y[80:])
    assert len(nodes) == 1 and nodes[0].depth == 4
    chosen = report["selected"][0]
    assert chosen["columns"] == ([1, 3] if scaled else [0, 2])
    expected = [1.4 / .03, -.9 / 20.] if scaled else [1.4, -.9]
    np.testing.assert_allclose(chosen["frequencies"], expected, rtol=1e-7, atol=1e-7)
    assert abs(chosen["phase"] - .35) < 1e-7
    pred = nodes[0].evaluate(X)
    np.testing.assert_allclose(1.2 * pred + .2 * X[:, 0 if scaled else 1], y, atol=1e-7)
    native = jl.seval('''text -> begin
        SR=MySRCore.SymbolicRegression
        o=SR.Options(;binary_operators=[+,*],unary_operators=[sin],define_helper_functions=false)
        t=SR.parse_expression(text;operators=o.operators,variable_names=["a","b","c","d"],node_type=SR.Node{Float64,2})
        @assert SR.check_constraints(t,o,30)
        SR.compute_complexity(t,o)
    end''')
    assert native(nodes[0].expression(["a", "b", "c", "d"])) == 10
    assert report["final_construction_mse"] < 1e-14
    assert report["pairs_grid_complete"] == report["possible_pairs"] == 6
    assert report["small_projection_solves"] <= 1024
    assert before == (X.tobytes(), y.tobytes(), pickle.dumps(np.random.get_state()))


@pytest.mark.parametrize("budget", [1, 50, 104])
def test_budget_includes_projection_attempts_and_finite_differences(budget):
    X, y = data()
    _, report = discover_periodic_pair(X[:80], y[:80], X[80:], y[80:], budget=budget)
    assert report["small_projection_solves"] == budget
    assert report["budget_exhausted"] and not report["enumeration_complete"]


@pytest.mark.parametrize("change", [{"max_depth": 3}, {"unary_operators": ("cos",)}, {"binary_operators": ("add",)}])
def test_unsupported_pair_grammar_skips_without_projection(change):
    X, y = data()
    engine = FEATLikeFeatureEngineer(config(**change), random_state=20043).fit(X, y)
    report = engine.report_["periodic_pair_parameter_search"]
    assert report["reason"] == "requires_depth4_sin_add_mul"
    assert report["small_projection_solves"] == 0


@pytest.mark.parametrize("eligible", [0, 1])
def test_pair_requires_two_dimensionally_eligible_columns(eligible):
    X, y = data()
    length, zero = (1., 0., 0., 0., 0., 0., 0.), (0.,) * 7
    dimensions = FeatureDimensionSpec((zero,) * eligible + (length,) * (4 - eligible), None, "compatible")
    engine = FEATLikeFeatureEngineer(config(), dimension_spec=dimensions, random_state=20043).fit(X, y)
    report = engine.report_["periodic_pair_parameter_search"]
    assert report["reason"] == "fewer_than_two_dimensionally_eligible_columns"
    assert report["small_projection_solves"] == 0


def test_disabled_refit_removes_old_pair_report():
    X, y = data()
    engine = FEATLikeFeatureEngineer(config(), random_state=20043).fit(X, y)
    assert "periodic_pair_parameter_search" in engine.report_
    engine.config = replace(engine.config, parameterized_trig_pair_budget=0)
    engine.fit(X, y)
    assert "periodic_pair_parameter_search" not in engine.report_
    assert "no_constant_optimization" in engine.report_["limitations"]


@pytest.mark.parametrize("case", ["constant_inputs", "few_degrees", "constant_target", "overflow_scale", "one_eligible", "nonfinite_construction"])
def test_unsupported_pair_numeric_inputs_skip(case):
    X, y = data()
    if case == "constant_inputs":
        X[:] = 1
    elif case == "few_degrees":
        X = np.ones((120, 80))
    elif case == "constant_target":
        y[:] = 1
    elif case == "overflow_scale":
        X[:, 0] *= 1e200
    elif case == "one_eligible":
        X[:, 1:] = 1
    else:
        X[80:, 0] = np.inf
    nodes, report = discover_periodic_pair(X[:80], y[:80], X[80:], y[80:])
    assert nodes == [] and report["status"] == "skipped"
    assert report["small_projection_solves"] == 0


def test_failed_pair_projection_keeps_truthful_attempt_count(monkeypatch):
    X, y = data()

    def fail(*a, **kw):
        raise np.linalg.LinAlgError("controlled failure")

    monkeypatch.setattr(np.linalg, "lstsq", fail)
    nodes, report = discover_periodic_pair(X[:80], y[:80], X[80:], y[80:])
    assert nodes == [] and report["reason"] == "numerical_projection_failure"
    assert report["small_projection_solves"] == 1
