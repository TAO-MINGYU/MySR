"""Deleted preprocessing options and caller-owned training data contracts."""

import importlib.util
import inspect
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor


@pytest.mark.parametrize("name", ["denoise", "Xresampled"])
@pytest.mark.parametrize("value", [None, False, True])
def test_deleted_preprocessing_keywords_rejected_everywhere(tmp_path, name, value):
    model = MySRRegressor()
    assert name not in inspect.signature(MySRRegressor).parameters
    assert name not in model.get_params()
    assert not hasattr(model, name)
    with pytest.raises(TypeError, match=name):
        MySRRegressor(**{name: value})
    with pytest.raises(ValueError, match=name):
        model.set_params(**{name: value})
    with pytest.raises(TypeError, match=name):
        MySRRegressor.from_file(run_directory=tmp_path, **{name: value})


def test_resampling_is_absent_from_fit_and_metadata_routing():
    assert "Xresampled" not in inspect.signature(MySRRegressor.fit).parameters
    assert (
        "Xresampled" not in inspect.signature(MySRRegressor.set_fit_request).parameters
    )
    assert "Xresampled" not in MySRRegressor().get_metadata_routing().fit.requests
    assert importlib.util.find_spec("mysr.denoising") is None


@pytest.mark.parametrize("old_switch", [False, True])
def test_legacy_switch_cannot_restore_deleted_preprocessing(old_switch):
    model = MySRRegressor(select_k_features=2)
    state = model.__getstate__()
    state["denoise"] = old_switch
    state["Xresampled"] = np.ones((2, 1))
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert "denoise" not in restored.__dict__
    assert "Xresampled" not in restored.__dict__
    for copied in [clone(restored), pickle.loads(pickle.dumps(restored))]:
        assert copied.get_params() == model.get_params()
        assert not hasattr(copied, "denoise")
        assert not hasattr(copied, "Xresampled")


@pytest.mark.parametrize(
    "case", ["single", "multioutput", "weights", "symmetry", "asymmetry", "selection"]
)
def test_supplied_targets_reach_real_search_unchanged(tmp_path, monkeypatch, case):
    x = np.random.RandomState(12).normal(size=(32, 3))
    y = x[:, 0] ** 2 + 0.2 * np.sin(17 * x[:, 1])
    if case == "multioutput":
        y = np.column_stack([y, 2 * y])
    original_x, original_y = x.copy(), y.copy()
    fit_kwargs = {}
    options = {}
    if case == "weights":
        fit_kwargs["weights"] = np.linspace(0.5, 2.0, len(y))
    elif case == "symmetry":
        options["uncertainty_mode"] = "symmetry"
        fit_kwargs["sigma"] = np.linspace(0.1, 0.2, len(y))
    elif case == "asymmetry":
        options["uncertainty_mode"] = "asymmetry"
        fit_kwargs["sigma_minus"] = np.full_like(y, 0.1)
        fit_kwargs["sigma_plus"] = np.full_like(y, 0.2)
    elif case == "selection":
        options["select_k_features"] = 2
    original_metadata = {name: value.copy() for name, value in fit_kwargs.items()}
    calls = []
    original_run = MySRRegressor._run

    def inspect_and_run(self, search_x, search_y, runtime_params, **kwargs):
        np.testing.assert_array_equal(search_y, original_y)
        assert len(search_x) == len(original_x)
        if case == "selection":
            np.testing.assert_array_equal(search_x, original_x[:, self.selection_mask_])
        else:
            np.testing.assert_array_equal(search_x, original_x)
        for name, expected in original_metadata.items():
            np.testing.assert_array_equal(kwargs[name], expected)
        calls.append(True)
        return original_run(self, search_x, search_y, runtime_params, **kwargs)

    monkeypatch.setattr(MySRRegressor, "_run", inspect_and_run)
    model = MySRRegressor(
        binary_operators=["+", "*"],
        unary_operators=[],
        populations=2,
        population_size=12,
        tournament_selection_n=3,
        niterations=2,
        ncycles_per_iteration=2,
        max_evals=3000,
        loss_scale="linear",
        precision=64,
        parallelism="serial",
        deterministic=True,
        random_state=7,
        progress=False,
        verbosity=0,
        output_directory=tmp_path,
        **options,
    ).fit(x, y, **fit_kwargs)
    assert calls == [True]
    assert np.all(np.isfinite(model.predict(x)))
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)
    for name, expected in original_metadata.items():
        np.testing.assert_array_equal(fit_kwargs[name], expected)

    # Rejected old fit arguments must preserve the existing search and predictions.
    prediction = model.predict(x)
    stream = model.julia_state_stream_
    for value in [None, x]:
        with pytest.raises(TypeError, match="Xresampled"):
            model.fit(x, y, Xresampled=value)
        np.testing.assert_array_equal(model.predict(x), prediction)
        assert model.julia_state_stream_ is stream
