"""Public stage selection and actual current-data parent-search contracts."""

import inspect
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor


@pytest.mark.parametrize(
    "field,value",
    [
        ("search_surrogate_stages", "parent"),
        ("search_surrogate_stages", []),
        ("search_surrogate_stages", ["unknown"]),
        ("search_surrogate_stages", ["parent", "refinement"]),
        ("search_surrogate_stages", ["parent", "parent"]),
        ("search_surrogate_stages", [False]),
        ("search_surrogate_parent_mode", "stored"),
        ("search_surrogate_parent_mode", None),
        *[
            (field, value)
            for field in (
                "search_surrogate_parent_max_samples",
                "search_surrogate_parent_max_bytes",
            )
            for value in (True, np.bool_(False), 0, -1, 1.5, None, 2**64)
        ],
    ],
)
def test_parent_surrogate_rejects_invalid_public_configuration(field, value):
    with pytest.raises((TypeError, ValueError), match="search_surrogate"):
        MySRRegressor(**{field: value})


def test_parent_surrogate_clone_pickle_and_legacy_defaults():
    stages = ["parent", "offspring"]
    model = MySRRegressor(
        search_surrogate_enabled=True,
        search_surrogate_stages=stages,
        search_surrogate_parent_mode="current_exact",
        search_surrogate_parent_max_samples=17,
        search_surrogate_parent_max_bytes=100000,
    )
    copied = clone(model)
    assert copied.get_params() == model.get_params()
    assert copied.search_surrogate_stages == stages
    assert len(inspect.signature(MySRRegressor).parameters) - 1 == 174
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params() == model.get_params()
    old_state = model.__getstate__()
    for key in (
        "search_surrogate_stages",
        "search_surrogate_parent_mode",
        "search_surrogate_parent_max_samples",
        "search_surrogate_parent_max_bytes",
    ):
        old_state.pop(key)
    legacy = MySRRegressor.__new__(MySRRegressor)
    legacy.__setstate__(old_state)
    assert legacy.search_surrogate_stages == ("offspring",)
    assert legacy.search_surrogate_parent_mode == "current_surrogate"
    assert legacy.search_surrogate_parent_max_samples == 128
    assert legacy.search_surrogate_parent_max_bytes == 67108864


def test_default_gate_keeps_the_original_backend_keyword_contract():
    model = MySRRegressor(search_surrogate_enabled=True)
    original = model._search_surrogate_backend_options()
    assert len(original) == 10
    model.set_params(
        search_surrogate_parent_mode="current_exact",
        search_surrogate_parent_max_samples=19,
        search_surrogate_parent_max_bytes=1024,
    )
    assert set(model._search_surrogate_backend_options()) == set(original)
    model.set_params(search_surrogate_stages=("parent",))
    options = model._search_surrogate_backend_options()
    assert len(options) == 14
    assert str(options["surrogate_parent_mode"]) == "current_exact"


def test_standalone_refinement_stage_bridge():
    model = MySRRegressor(search_surrogate_enabled=True, search_surrogate_stages=("refinement",))
    controls = model._search_surrogate_backend_options()
    assert tuple(map(str, controls["surrogate_stages"])) == ("refinement",)
    assert "surrogate_parent_mode" not in controls


@pytest.mark.parametrize("parent_selection", ["tournament", "epsilon_lexicase"])
@pytest.mark.parametrize("mode", ["current_exact", "current_surrogate"])
def test_actual_parent_stage_fit_and_true_frontier(parent_selection, mode, tmp_path):
    x = np.linspace(0.2, 2, 96).reshape(-1, 1)
    y = 0.5 * x[:, 0] + 0.1
    weights = np.where(x[:, 0] > 1.5, 4.0, 1.0)
    model = MySRRegressor(
        binary_operators=["+", "*"],
        parent_selection=parent_selection,
        search_surrogate_enabled=True,
        search_surrogate_stages=("parent",),
        search_surrogate_parent_mode=mode,
        search_surrogate_probe_size=4,
        search_surrogate_warmup_evals=2,
        search_surrogate_parent_max_samples=24,
        batching=True,
        batch_size=32,
        populations=1,
        population_size=12,
        tournament_selection_n=3,
        niterations=2,
        ncycles_per_iteration=4,
        should_optimize_constants=False,
        child_refinement="none",
        deterministic=True,
        parallelism="serial",
        random_state=940,
        progress=False,
        verbosity=0,
        output_directory=str(tmp_path),
    ).fit(x, y, weights=weights)
    assert tuple(map(str, model.julia_options_.surrogate_stages)) == ("parent",)
    assert model.parent_selection_diagnostic_["surrogate_parent_enabled"]
    assert np.isfinite(model.predict(x)).all()
    assert np.isfinite(model.equations_["loss"]).all()
