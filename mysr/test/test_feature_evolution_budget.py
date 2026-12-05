"""Finite-budget allocation, unchanged defaults and truthful evolution counters."""

from dataclasses import fields, replace
import json
import pickle

import numpy as np
import pytest

from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import FEATEngineConfig, coerce_feature_engineering_config


def _config(**changes):
    return FEATEngineConfig(
        **dict(
            dict(
                enabled=True,
                population_size=4,
                generations=4,
                max_evaluations=64,
                max_depth=2,
                max_bundle_size=2,
                max_generated_features=2,
                max_seed_nodes=24,
                unary_operators=("sin", "square"),
                binary_operators=("add", "mul"),
                seed_layout="round_robin",
                evolution_reserve=16,
            ),
            **changes,
        )
    )


def _data():
    rng = np.random.default_rng(19402)
    X = rng.uniform(-1.4, 1.4, (128, 3))
    y = 1.1 * np.sin(X[:, 2]) * X[:, 2] + 0.3 * X[:, 0] + rng.normal(0, 0.001, 128)
    return X, y


@pytest.mark.parametrize("value", [None, True, False, 1.5, "16"])
def test_evolution_reserve_requires_an_integer(value):
    with pytest.raises(TypeError, match="evolution_reserve"):
        FEATLikeFeatureEngineer._validate_config(_config(evolution_reserve=value))


@pytest.mark.parametrize("value", [-1, 61, 64])
def test_evolution_reserve_leaves_initial_population_budget(value):
    with pytest.raises(ValueError, match="evolution_reserve"):
        FEATLikeFeatureEngineer._validate_config(_config(evolution_reserve=value))


@pytest.mark.parametrize("value", [0, 1, 16, 60])
def test_valid_reserve_boundaries(value):
    FEATLikeFeatureEngineer._validate_config(_config(evolution_reserve=value))


def test_field_is_appended_and_trusted_old_configurations_default_to_zero():
    names = [f.name for f in fields(FEATEngineConfig)]
    start = names.index("seed_search")
    assert names[start:start + 4] == [
        "seed_search",
        "seed_max_terms",
        "seed_layout",
        "evolution_reserve",
    ]
    config = FEATEngineConfig()
    previous_arguments = [getattr(config, name) for name in names[:names.index("evolution_reserve")]]
    assert FEATEngineConfig(*previous_arguments).evolution_reserve == 0
    config.__dict__.pop("evolution_reserve")
    restored = pickle.loads(pickle.dumps(config))
    assert restored.evolution_reserve == 0
    FEATLikeFeatureEngineer._validate_config(restored)
    nested = coerce_feature_engineering_config(
        {"feat_engine": {"evolution_reserve": 16}}
    )
    assert nested.feat_engine.evolution_reserve == 16


@pytest.mark.parametrize("bundle_size", [1, 2, 3, 4])
def test_every_initialization_stage_respects_the_reserved_limit(bundle_size):
    X, y = _data()
    e = FEATLikeFeatureEngineer(
        _config(max_bundle_size=bundle_size), random_state=19212
    ).fit(X, y)
    record = e.report_["evaluation_allocation"]
    initial = sum(v.generation == 0 for v in e._evaluation_cache.values())
    evolved = sum(v.generation > 0 for v in e._evaluation_cache.values())
    assert (
        initial
        == record["initialization_evaluations"]
        <= record["initialization_limit"]
        == 48
    )
    assert evolved == record["evolution_evaluations"] > 0
    assert initial + evolved == e.report_["evaluations"] <= 64
    assert record["remaining_evaluations"] == 64 - initial - evolved
    assert record["unused_evolution_reserve"] == max(0, 16 - evolved)
    assert record["generation_loop_reached"] and not record["physical_work_complete"]
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize(
    "max_evaluations,reserve", [(8, 4), (16, 8), (32, 16), (64, 60)]
)
def test_small_and_extreme_budgets_never_exceed_the_total(max_evaluations, reserve):
    X, y = _data()
    e = FEATLikeFeatureEngineer(
        _config(max_evaluations=max_evaluations, evolution_reserve=reserve),
        random_state=19212,
    ).fit(X, y)
    record = e.report_["evaluation_allocation"]
    assert record["initialization_evaluations"] <= max_evaluations - reserve
    assert (
        record["initialization_evaluations"] + record["evolution_evaluations"]
        == e._evaluations
        <= max_evaluations
    )
    assert 0 <= e.report_["generations_completed"] <= 4


def test_reserved_budget_enables_an_unseeded_self_product_without_extra_evaluations():
    X, y = _data()
    old = FEATLikeFeatureEngineer(_config(evolution_reserve=0), random_state=19212).fit(
        X, y
    )
    new = FEATLikeFeatureEngineer(_config(), random_state=19212).fit(X, y)
    assert old.report_["evaluations"] == new.report_["evaluations"] == 64
    assert old.report_["generations_completed"] == 0
    assert new.report_["generations_completed"] == 4
    assert new.report_["evaluation_allocation"]["evolution_evaluations"] == 16
    assert new.report_["bundles"][0]["validation_nmse"] < 1e-4
    assert (
        new.report_["bundles"][0]["validation_nmse"]
        < old.report_["bundles"][0]["validation_nmse"] * 0.1
    )


@pytest.mark.parametrize("kind", ["disabled", "constant"])
def test_early_returns_do_not_claim_evolution_work(kind):
    X, y = _data()
    config = _config()
    if kind == "disabled":
        config = replace(config, enabled=False)
    else:
        X[:] = 0
    e = FEATLikeFeatureEngineer(config, random_state=19212).fit(X, y)
    record = e.report_["evaluation_allocation"]
    assert (
        record["evolution_evaluations"] == 0 and not record["generation_loop_reached"]
    )
    assert record["unused_evolution_reserve"] == 16


def test_repeated_fit_clears_reserved_state_and_preserves_inputs_global_rng():
    X, y = _data()
    originals = X.copy(), y.copy()
    before = pickle.dumps(np.random.get_state())
    e = FEATLikeFeatureEngineer(_config(), random_state=19212).fit(X, y)
    assert e.report_["evaluation_allocation"]["evolution_evaluations"] > 0
    e.config = replace(e.config, enabled=False)
    e.fit(X, y)
    assert e.report_["evaluation_allocation"]["initialization_evaluations"] == 0
    e.config = replace(e.config, enabled=True, evolution_reserve=0)
    e.fit(X, y)
    assert "evaluation_allocation" not in e.report_ and not hasattr(
        e, "_initialization_evaluations_"
    )
    assert before == pickle.dumps(np.random.get_state())
    assert np.array_equal(X, originals[0]) and np.array_equal(y, originals[1])
