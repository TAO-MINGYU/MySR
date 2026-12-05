"""Profile compilation contracts, stopping before serialization/search/RNN policy creation."""

import copy
from unittest import mock

import numpy as np
import pytest

from mysr import MySRRegressor
from mysr import sr
from mysr._profile_options import attach_profile_search_controls


def test_absent_local_controls_do_not_require_backend_capabilities():
    options = object()
    for profiles in (None, [{"name": "inherited", "share": 1.0}]):
        assert attach_profile_search_controls(
            object(), object(), options, profiles,
            annealing=False, alpha=0.5, operator_affinity_overrides=None,
        ) is options


@pytest.mark.parametrize("use_profiles", [False, True])
def test_run_reuses_profiles_without_caching_or_adding_default_keywords(
    use_profiles, monkeypatch, tmp_path
):
    class OptionsCaptured(Exception):
        pass

    real_backend = sr.SymbolicRegression
    keyword_calls, captures, normalization_counts = [], [], []

    class RecordingBackend:
        def __getattr__(self, name):
            if name == "Options":
                def make_options(**kwargs):
                    keyword_calls.append(kwargs)
                    return real_backend.Options(**kwargs)
                return make_options
            return getattr(real_backend, name)

    def capture_options(options):
        captures.append(options)
        raise OptionsCaptured

    profiles = [
        {"name": "first", "share": 0.5, "rnn_gpsr_seed_fraction": 0.5},
        {"name": "second", "share": 0.5, "rnn_gpsr_seeding": False,
         "annealing": False},
    ] if use_profiles else None
    original_profiles = copy.deepcopy(profiles)
    model = MySRRegressor(
        binary_operators=["+", "*"], unary_operators=[],
        populations=2, population_size=6, tournament_selection_n=2,
        niterations=0, ncycles_per_iteration=1, maxsize=7,
        population_profiles=profiles,
        rnn_gpsr_seeding=use_profiles,
        rnn_gpsr_seed_strategy="profile_diverse" if use_profiles else "legacy",
        parallelism="serial", deterministic=True, random_state=11,
        progress=False, verbosity=0, output_directory=str(tmp_path),
    )
    original_run = MySRRegressor._run

    def run(self, *args, **kwargs):
        with mock.patch.object(sr, "normalize_profiles", wraps=sr.normalize_profiles) as normalize:
            try:
                return original_run(self, *args, **kwargs)
            finally:
                normalization_counts.append(normalize.call_count)

    monkeypatch.setattr(sr, "SymbolicRegression", RecordingBackend())
    monkeypatch.setattr(sr, "jl_serialize", capture_options)
    monkeypatch.setattr(MySRRegressor, "_run", run)
    x = np.linspace(-1, 1, 8).reshape(-1, 1)
    with pytest.raises(OptionsCaptured):
        model.fit(x, x[:, 0])

    assert normalization_counts == [1 if use_profiles else 0]
    assert profiles == original_profiles
    if not use_profiles:
        assert "population_profile_groups" not in keyword_calls[-1]
        assert not any(key.startswith("rnn_") for key in keyword_calls[-1])
        return

    assert len(keyword_calls[-1]["population_profile_groups"]) == 2
    sent_controls = keyword_calls[-1]["rnn_profile_controls"]
    assert {str(key) for key in sr.jl.keys(sent_controls)} == {"first", "second"}
    assert float(sent_controls[sr.jl.Symbol("first")][
        sr.jl.Symbol("rnn_gpsr_seed_fraction")
    ]) == 0.5
    # Equal-to-global values are transmitted but omitted from effective overrides.
    assert {str(key) for key in sr.jl.keys(captures[-1].rnn_profile_controls)} == {"second"}
    assert float(captures[-1].rnn_gpsr_seed_fraction) == 0.5
    changed = copy.deepcopy(profiles)
    changed[0]["name"] = "fresh"
    changed[0]["rnn_gpsr_seed_fraction"] = 0.25
    model.set_params(population_profiles=changed)
    with pytest.raises(OptionsCaptured):
        model.fit(x, x[:, 0])
    assert normalization_counts == [1, 1]
    assert {str(key) for key in sr.jl.keys(captures[-1].rnn_profile_controls)} == {"fresh", "second"}
    assert float(captures[-1].rnn_profile_controls[sr.jl.Symbol("fresh")][
        sr.jl.Symbol("rnn_gpsr_seed_fraction")
    ]) == 0.25
    assert profiles == original_profiles
