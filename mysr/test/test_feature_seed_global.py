"""Opt-in sparse residual screening across the full configured product space."""

import pickle
from dataclasses import replace

import numpy as np
import pytest

from mysr import MySRRegressor
from mysr._feat_global_seeds import screen_global_seeds
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureComplexitySpec,
    FeatureNode,
    coerce_feature_engineering_config,
)

MODE = "screened_global"


def _config(**changes):
    return replace(
        FEATEngineConfig(
            enabled=True,
            population_size=4,
            generations=2,
            max_evaluations=32,
            max_seed_nodes=24,
            max_depth=2,
            max_bundle_size=2,
            max_generated_features=2,
            unary_operators=("sin", "square"),
            binary_operators=("add", "mul"),
            seed_layout=MODE,
            seed_screen_budget=128,
            proxy_model="sparse_affine",
        ),
        **changes,
    )


def _data(width=8):
    return np.random.default_rng(19841).uniform(-2, 2, (96, width))


def _product(index, partner, operator="sin"):
    return FeatureNode(
        "mul",
        (
            FeatureNode(operator, (FeatureNode.variable(index),)),
            FeatureNode.variable(partner),
        ),
    )


def _engine(values, **changes):
    engine = FEATLikeFeatureEngineer(_config(**changes), random_state=19261)
    engine.n_features_in_ = values.shape[1]
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(values.shape[1])
    engine.dimension_spec_ = None
    engine._values_train = values[:64]
    engine._screen_training_residual_ = _product(values.shape[1] - 1, 1).evaluate(
        values[:64]
    )
    return engine


def test_nested_configuration_roundtrip_and_explicit_sparse_requirement():
    nested = coerce_feature_engineering_config(
        {"feat_engine": {"seed_layout": MODE, "proxy_model": "sparse_affine"}}
    )
    restored = pickle.loads(pickle.dumps(nested.feat_engine))
    FEATLikeFeatureEngineer._validate_config(restored)
    assert restored.seed_layout == MODE
    assert FEATEngineConfig().seed_layout == "legacy"
    assert FEATEngineConfig().proxy_model == "ridge"
    with pytest.raises(ValueError, match="requires proxy_model"):
        FEATLikeFeatureEngineer._validate_config(_config(proxy_model="ridge"))


def test_disabled_layout_is_reported_as_not_run():
    engine = FEATLikeFeatureEngineer(_config(enabled=False)).fit(None, None)
    assert engine.report_["status"] == "disabled"
    assert engine.report_["seed_layout"] == {"requested": MODE, "effective": "not_run"}
    assert not hasattr(engine, "_node_support_cache_")


@pytest.mark.parametrize("operator", ["sin", "cos", "log_abs"])
@pytest.mark.parametrize("reverse", [False, True])
def test_late_unary_far_partner_reaches_early_evaluated_prefix(operator, reverse):
    values = _data(32)
    if reverse:
        values = values[:, ::-1].copy()
    engine = _engine(values, unary_operators=(operator,), seed_screen_budget=32**2)
    expected = _product(29, 2, operator)
    engine._screen_training_residual_ = expected.evaluate(values[:64])
    nodes = engine._make_seed_nodes(values, np.random.RandomState(19261))
    assert expected in nodes[:4]
    report = engine._seed_layout_info_["screening"]
    assert report["enumeration_complete"]
    assert report["considered"] == report["possible_products"] == 32**2
    assert len(nodes) <= 24 and report["retained_candidate_peak"] <= 24


@pytest.mark.parametrize("budget", [1, 8, 64, 128, 256])
def test_partial_enumeration_has_honest_work_and_preserves_legacy_rng(budget):
    values = _data()
    engine = _engine(values, seed_screen_budget=budget)
    a, b = np.random.RandomState(19261), np.random.RandomState(19261)
    engine._make_legacy_seed_nodes(values, a)
    nodes = engine._make_seed_nodes(values, b)
    assert pickle.dumps(a.get_state()) == pickle.dumps(b.get_state())
    report = engine._seed_layout_info_["screening"]
    assert report["considered"] == min(budget, 128)
    assert report["enumeration_complete"] == (budget >= 128)
    assert report["proxy_scores"] <= report["considered"]
    assert report["additional_regression_fits"] == 0
    assert not report["physical_work_complete"]
    assert len(nodes) == len({node.signature for node in nodes}) <= 24


@pytest.mark.parametrize("slots", [1, 2, 4, 24])
def test_final_library_honors_small_caps(slots):
    values = _data()
    engine = _engine(values, max_seed_nodes=slots)
    nodes = engine._make_seed_nodes(values, np.random.RandomState(19261))
    assert len(nodes) <= slots
    assert engine._seed_layout_info_["screening"]["retained_candidate_peak"] <= slots
    if slots == 1:
        assert engine._seed_layout_info_["effective"] == "legacy"
    else:
        assert any(node.operator == "mul" for node in nodes[:4])


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("missing", "training_residual_unavailable"),
        ("nonfinite", "nonfinite_training_residual"),
        ("zero", "inactive_training_residual"),
        ("constant", "inactive_training_residual"),
    ],
)
def test_unusable_residual_preserves_original_library(kind, reason):
    values = _data()
    engine = _engine(values)
    if kind == "missing":
        del engine._screen_training_residual_
    else:
        engine._screen_training_residual_ = np.full(
            64, {"nonfinite": np.nan, "zero": 0, "constant": 1}[kind]
        )
    a, b = np.random.RandomState(19261), np.random.RandomState(19261)
    assert engine._make_seed_nodes(values, a) == engine._make_legacy_seed_nodes(
        values, b
    )
    assert pickle.dumps(a.get_state()) == pickle.dumps(b.get_state())
    assert engine._seed_layout_info_["reason"] == reason


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"binary_operators": ("add",)}, "mixing_grammar_unavailable"),
        ({"max_depth": 1}, "mixing_grammar_unavailable"),
        ({"unary_operators": ()}, "no_unary_operators"),
    ],
)
def test_missing_grammar_retains_legacy(changes, reason):
    values = _data()
    engine = _engine(values, **changes)
    a, b = np.random.RandomState(19261), np.random.RandomState(19261)
    assert engine._make_seed_nodes(values, a) == engine._make_legacy_seed_nodes(
        values, b
    )
    assert engine._seed_layout_info_["reason"] == reason


def test_duplicate_operator_names_do_not_expand_product_work():
    values = _data()
    a = _engine(values, seed_screen_budget=256)
    b = _engine(
        values, unary_operators=("sin", "sin", "square", "sin"), seed_screen_budget=256
    )
    # The old base library may differ; the complete mixed pool must not.
    first = screen_global_seeds(a, [], values)
    second = screen_global_seeds(b, [], values)
    assert first == second
    assert b._seed_layout_info_["screening"]["considered"] == 128


def test_numeric_failure_on_full_rows_cannot_displace_valid_lower_rank(monkeypatch):
    values = _data()
    engine = _engine(values, max_seed_nodes=1)
    invalid = _product(7, 1)
    original = engine._feature_matrix

    def supported(nodes, rows):
        if rows is values and nodes == (invalid,):
            return None
        return original(nodes, rows)

    monkeypatch.setattr(engine, "_feature_matrix", supported)
    selected = screen_global_seeds(engine, [], values)
    assert len(selected) == 1 and selected[0] != invalid
    assert engine._seed_layout_info_["screening"]["full_row_rejections"] >= 1
    assert engine._seed_layout_info_["effective"] == MODE


def test_dimensional_rejection_and_unsupported_products_cannot_enter_pool():
    values = _data(3)
    engine = _engine(values)
    engine.dimension_spec_ = MySRRegressor()._make_feature_dimension_spec(
        "theoretical",
        [[0] * 7, [1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]],
        [1, 0, 0, 0, 0, 0, 0],
    )
    nodes = screen_global_seeds(engine, [], values)
    assert nodes and all(engine._dimension_check(node)[0] for node in nodes)
    assert all(
        node.children[0].operator == "square" or node.children[0].input_indices == (0,)
        for node in nodes
    )
    assert _product(0, 1) in nodes and _product(1, 0) not in nodes
    assert _product(1, 0, "square") in nodes
    engine.config = replace(engine.config, max_abs_value=1e-20)
    assert screen_global_seeds(engine, [], values) == []
    assert engine._seed_layout_info_["reason"] == "no_supported_mixed_seeds"


def test_screening_reuses_residual_without_holdout_reads_or_extra_fits(monkeypatch):
    import mysr._feat_sparse_proxy as sparse
    import mysr._feature_initialization as initialization

    values = _data()
    engine = _engine(values)
    expected = engine._make_seed_nodes(values, np.random.RandomState(19261))
    engine._target_validation = engine._target_construction = object()
    engine._values_validation = engine._values_construction = object()

    def forbidden(*args, **kwargs):
        raise AssertionError("screening must reuse the saved training-row residual")

    monkeypatch.setattr(sparse, "score", forbidden)
    monkeypatch.setattr(initialization, "fit_affine", forbidden)
    monkeypatch.setattr(initialization, "predict_affine", forbidden)
    assert engine._make_seed_nodes(values, np.random.RandomState(19261)) == expected
    assert engine._seed_layout_info_["screening"]["target_source"] == (
        "private_training_residual_from_construction_selected_sparse_head"
    )


@pytest.mark.parametrize("seed", [19261, 19262])
def test_complete_fit_reports_sparse_global_work_and_preserves_raw_columns(seed):
    values = _data()
    target = _product(7, 1).evaluate(values) + 0.3 * values[:, 2]
    original = values.copy(), target.copy(), pickle.dumps(np.random.get_state())
    engine = FEATLikeFeatureEngineer(_config(), random_state=seed).fit(values, target)
    assert engine.report_["seed_layout"]["effective"] == MODE
    assert engine.report_["seed_layout"]["screening"]["enumeration_complete"]
    assert engine.report_["proxy_work"]["failed_proxy_calls"] == 0
    assert engine.report_["evaluations"] <= 32
    assert np.array_equal(engine.transform(values)[:, :8], values)
    assert np.array_equal(values, original[0]) and np.array_equal(target, original[1])
    assert pickle.dumps(np.random.get_state()) == original[2]
    assert not hasattr(engine, "_node_support_cache_")
