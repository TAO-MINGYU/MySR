"""Shifted-log vocabulary, representation and bounded projection contracts."""
import pickle

import numpy as np
import pytest

from mysr.feature_engineering import FEATEngineConfig
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr._feat_curve_parameters import augment_seed_nodes, discover_curve_atoms
from mysr._feat_curve_interactions import aligned_scale, discover_modulated_curve


def test_explicit_curve_family_configuration_validation():
    assert FEATEngineConfig().parameterized_curve_families is None
    for value in ("log_abs", True, 1, {"log_abs"}):
        with pytest.raises(TypeError, match="parameterized_curve_families"):
            FEATLikeFeatureEngineer._validate_config(FEATEngineConfig(parameterized_curve_families=value))
    for value in ((True,), (1,)):
        with pytest.raises(TypeError, match="strings"):
            FEATLikeFeatureEngineer._validate_config(FEATEngineConfig(parameterized_curve_families=value))
    for value in (("log",), ("sin",), ("log_abs", "log_abs")):
        with pytest.raises(ValueError, match="parameterized_curve_families"):
            FEATLikeFeatureEngineer._validate_config(FEATEngineConfig(parameterized_curve_families=value))
    for value in (None, (), [], ("log_abs",), ["exp", "log_abs"]):
        FEATLikeFeatureEngineer._validate_config(FEATEngineConfig(parameterized_curve_families=value))


def test_legacy_curve_default_and_old_config_pickle():
    cfg = FEATEngineConfig(max_depth=4, unary_operators=("log_abs",))
    cfg.__dict__.pop("parameterized_curve_families")
    restored = pickle.loads(pickle.dumps(cfg))
    engine = FEATLikeFeatureEngineer(restored)
    assert augment_seed_nodes(engine, np.ones((8, 2)), [], 64) == []
    assert engine._curve_parameter_report_["reason"] == "requires_exp_or_reciprocal_vocabulary"
    assert engine._curve_parameter_report_["small_projection_solves"] == 0


def test_empty_explicit_curve_family_selection_disables_proposals():
    engine = FEATLikeFeatureEngineer(FEATEngineConfig(max_depth=4,
        parameterized_curve_families=(), unary_operators=("exp",)))
    assert augment_seed_nodes(engine, np.ones((8, 2)), [], 64) == []
    assert engine._curve_parameter_report_["reason"] == "requires_configured_curve_vocabulary"
    assert engine._curve_parameter_report_["small_projection_solves"] == 0


def test_univariate_shifted_log_projection_and_vocabulary():
    rng = np.random.default_rng(33613)
    T, C = rng.uniform(-1, 1.5, (64, 2)), rng.uniform(-1, 1.5, (32, 2))
    target = lambda X: 1.2*np.log(2.4-.3*X[:, 0])+.1*X[:, 1]+.2
    nodes, report = discover_curve_atoms(T, target(T), C, target(C),
        families=("log_abs",), max_atoms=1, budget=256)
    assert nodes and all(node.operator == "log_abs" for node in nodes)
    assert report["small_projection_solves"] <= 256
    assert not report["validation_target_access"]
    A, B = np.column_stack([np.ones(64), T, *[n.evaluate(T) for n in nodes]]), np.column_stack([np.ones(32), C, *[n.evaluate(C) for n in nodes]])
    beta = np.linalg.lstsq(A, target(T), rcond=None)[0]
    assert np.mean((B@beta-target(C))**2)/np.var(target(C)) < 1e-8
    with pytest.raises(ValueError, match="unsupported"):
        discover_curve_atoms(T, target(T), C, target(C), families=("sin",))


def test_log_modulation_uses_compact_gauge_within_existing_budget():
    rng = np.random.default_rng(33617)
    T, C = rng.uniform(-.8, 1.6, (64, 3)), rng.uniform(-.8, 1.6, (32, 3))
    target = lambda X: (1.1+.2*X[:, 2])*np.log(2.4-.4*X[:, 0])+.1*X[:, 0]*X[:, 1]+.12
    nodes, report = discover_modulated_curve(T, target(T), C, target(C), families=("log_abs",),
        budget=256, max_basis=12, max_features=3, max_terms=3, max_complexity=30)
    assert nodes and report["small_projection_solves"] <= 256
    assert report["log_gauge_alignments"] > 0
    assert report["selected_shape"]["family"] == "log_abs"
    A, B = np.column_stack([np.ones(64), *[n.evaluate(T) for n in nodes]]), np.column_stack([np.ones(32), *[n.evaluate(C) for n in nodes]])
    beta = np.linalg.lstsq(A, target(T), rcond=None)[0]
    assert np.mean((B@beta-target(C))**2)/np.var(target(C)) < 1e-8
    assert not report["validation_target_access"]


def test_log_gauge_declines_undefined_or_nonfinite_scaling():
    assert aligned_scale(1., 2., .3, 0.) is None
    assert aligned_scale(1., 2., float("inf"), .2) is None
    assert aligned_scale(1., 2., 800., 1.) is None
    assert aligned_scale(1., 2., -800., 1.) is None
    changed = aligned_scale(1.1, -3.2, .4, -.5)
    X = np.linspace(-.8, 1.6, 32)
    np.testing.assert_allclose(np.log(np.abs(changed["slope"]*X+changed["intercept"])),
        np.log(np.abs(1.1*X-3.2))+changed["shift"], rtol=2e-12, atol=2e-13)
