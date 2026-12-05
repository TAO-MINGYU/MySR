"""Public configuration and real backend initialization contracts."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor
from mysr.afe_profile import PROFILE_FIELDS, normalize_profiles


def test_profile_rnn_api_inventory_clone_pickle():
    model = MySRRegressor(
        rnn_gpsr_seed_strategy="profile_diverse", rnn_gpsr_diversity_fraction=0
    )
    assert len(model.get_params()) == 174
    assert len(PROFILE_FIELDS) == 38
    assert clone(model).get_params() == model.get_params()
    assert pickle.loads(pickle.dumps(model)).rnn_gpsr_diversity_fraction == 0


@pytest.mark.parametrize("value", [True, "0.2", None, np.nan, np.inf, -0.1, 1.1])
def test_global_diversity_rejects_invalid(value):
    model = MySRRegressor(rnn_gpsr_diversity_fraction=value)
    with pytest.raises((TypeError, ValueError), match="diversity_fraction"):
        model._validate_and_modify_params()


def test_profile_none_inherits_false_zero_survive():
    normalized = normalize_profiles(
        [
            {
                "name": "a",
                "share": 0.5,
                "rnn_gpsr_seeding": False,
                "rnn_gpsr_seed_fraction": 0,
            },
            {
                "name": "b",
                "share": 0.5,
                "rnn_gpsr_seeding": None,
                "rnn_gpsr_diversity_fraction": None,
            },
        ],
        2,
    )
    assert normalized[0]["rnn_gpsr_seeding"] is False
    assert normalized[0]["rnn_gpsr_seed_fraction"] == 0
    assert "rnn_gpsr_seeding" not in normalized[1]
    assert "rnn_gpsr_diversity_fraction" not in normalized[1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("rnn_gpsr_seeding", 1),
        ("rnn_gpsr_seed_fraction", True),
        ("rnn_gpsr_seed_fraction", np.nan),
        ("rnn_gpsr_diversity_fraction", np.inf),
    ],
)
def test_profile_rnn_validation(field, value):
    with pytest.raises((TypeError, ValueError)):
        normalize_profiles([{"name": "a", "share": 1, field: value}], 1)


def test_legacy_local_overrides_rejected():
    model = MySRRegressor(
        populations=1,
        population_profiles=[{"name": "a", "share": 1, "rnn_gpsr_seeding": False}],
    )
    with pytest.raises(ValueError, match="Legacy"):
        model._validate_and_modify_params()


def test_old_pickle_migrates_strategy():
    model = MySRRegressor()
    state = model.__getstate__()
    del state["rnn_gpsr_seed_strategy"]
    del state["rnn_gpsr_diversity_fraction"]
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert restored.rnn_gpsr_seed_strategy == "legacy"
    assert restored.rnn_gpsr_diversity_fraction == 0.25


def test_real_profile_report_warm_state_and_constants(tmp_path):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(24, 3))
    y = 1.75 * X[:, 0] + 0.2
    model = MySRRegressor(
        populations=2,
        population_size=6,
        niterations=0,
        tournament_selection_n=2,
        maxsize=7,
        binary_operators=["+", "*"],
        population_profiles=[
            {"name": "a", "share": 0.5, "rnn_gpsr_seed_fraction": 1},
            {"name": "b", "share": 0.5, "rnn_gpsr_seeding": False},
        ],
        rnn_gpsr_seeding=True,
        rnn_gpsr_seed_strategy="profile_diverse",
        rnn_gpsr_candidate_count=8,
        rnn_gpsr_proposal_count=3,
        rnn_gpsr_rounds=1,
        rnn_gpsr_ncycles_per_iteration=0,
        rnn_epochs=1,
        deterministic=True,
        random_state=11,
        parallelism="serial",
        progress=False,
        verbosity=0,
        output_directory=str(tmp_path),
        warm_start=True,
    )
    model.fit(X, y)
    reports = model.rnn_gpsr_initialization_report_
    assert [r["profile"] for r in reports] == ["a", "b"]
    assert reports[1]["demand"] == 0
    assert reports[1]["populations"][0]["actual"] == 0
    assert reports[0]["populations"][0]["actual"] > 0
    previous = model.julia_state_stream_.copy()
    prediction = model.predict(X)
    model.set_params(rnn_gpsr_diversity_fraction=0)
    with pytest.raises(Exception, match="rnn_seed_controls"):
        model.fit(X, y)
    assert np.array_equal(previous, model.julia_state_stream_)
    np.testing.assert_array_equal(prediction, model.predict(X))
    model.set_params(rnn_gpsr_diversity_fraction=0.25)
    previous_report = pickle.loads(pickle.dumps(model.rnn_gpsr_initialization_report_))
    model.fit(X, y)
    assert model.rnn_gpsr_initialization_report_ == previous_report
    model.set_params(warm_start=False, rnn_gpsr_seeding=False)
    model.fit(X, y)
    assert model.rnn_gpsr_initialization_report_ == []
    assert model.rnn_gpsr_diagnostics_ == []


@pytest.mark.parametrize(
    "precision,dtype", [(16, np.float16), (32, np.complex64), (64, np.complex128)]
)
def test_profile_rnn_numeric_precision_and_complex_prediction(
    precision, dtype, tmp_path
):
    X = np.linspace(-1, 1, 24).astype(dtype).reshape(-1, 1)
    if np.issubdtype(dtype, np.complexfloating):
        X += dtype(0.25j)
    y = dtype(1.25) * X[:, 0] + dtype(0.5)
    model = MySRRegressor(
        binary_operators=["+", "*"],
        unary_operators=[],
        populations=1,
        population_size=6,
        tournament_selection_n=2,
        niterations=0,
        ncycles_per_iteration=1,
        maxsize=7,
        precision=precision,
        parallelism="serial",
        deterministic=True,
        random_state=17,
        progress=False,
        verbosity=0,
        should_optimize_constants=False,
        rnn_gpsr_seeding=True,
        rnn_gpsr_seed_strategy="profile_diverse",
        rnn_gpsr_candidate_count=8,
        rnn_gpsr_proposal_count=2,
        rnn_gpsr_rounds=1,
        rnn_gpsr_ncycles_per_iteration=0,
        rnn_epochs=1,
        rnn_hidden_size=8,
        guesses=["1.25*x0+0.5"],
        output_directory=str(tmp_path),
    )
    model.fit(X, y)
    heldout = np.linspace(-0.9, 0.9, 9).astype(dtype).reshape(-1, 1)
    if np.issubdtype(dtype, np.complexfloating):
        heldout += dtype(-0.125j)
    expected = dtype(1.25) * heldout[:, 0] + dtype(0.5)
    prediction = model.predict(heldout)
    assert np.isfinite(prediction).all()
    np.testing.assert_allclose(
        prediction, expected, atol=0.003 if precision == 16 else 1e-6
    )
    if np.issubdtype(dtype, np.complexfloating):
        assert np.issubdtype(prediction.dtype, np.complexfloating)
    report = model.rnn_gpsr_initialization_report_[0]
    assert report["bootstrap_slots"] == 8
    assert report["demand"] > 0


@pytest.mark.parametrize("mode", ["local_off", "zero_fraction", "full_guesses"])
def test_zero_demand_never_loads_torch(mode, monkeypatch, tmp_path):
    import mysr.rnn_gpsr as rnn

    def forbidden():
        raise AssertionError("Zero-demand initialization must not load torch")

    monkeypatch.setattr(rnn, "ensure_torch_available", forbidden)
    profiles = [{"name": "a", "share": 1.0}]
    if mode == "local_off":
        profiles[0]["rnn_gpsr_seeding"] = False
    kwargs = {"rnn_gpsr_seed_fraction": 0.0} if mode == "zero_fraction" else {}
    if mode == "full_guesses":
        kwargs["guesses"] = ["x0"] * 6
    model = MySRRegressor(
        populations=1,
        population_size=6,
        niterations=0,
        tournament_selection_n=2,
        population_profiles=profiles,
        rnn_gpsr_seeding=True,
        rnn_gpsr_seed_strategy="profile_diverse",
        rnn_gpsr_candidate_count=8,
        rnn_gpsr_proposal_count=1,
        rnn_gpsr_rounds=1,
        rnn_gpsr_ncycles_per_iteration=0,
        deterministic=True,
        random_state=11,
        parallelism="serial",
        progress=False,
        verbosity=0,
        output_directory=str(tmp_path),
        **kwargs,
    )
    X = np.arange(24, dtype=float).reshape(12, 2)
    model.fit(X, X[:, 0])
    assert model.rnn_gpsr_initialization_report_[0]["demand"] == 0
    assert model.rnn_gpsr_diagnostics_ == []
