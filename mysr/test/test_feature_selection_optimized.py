"""Feature-budget, nonlinear ranking, ownership and continuation regressions."""

import inspect
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import NotFittedError
from sklearn.utils.estimator_checks import check_no_attributes_set_in_init
from sklearn.utils.validation import check_is_fitted

from mysr import MySRRegressor
from mysr.feature_selection import (
    MAX_SELECTION_ROWS,
    _feature_selection_weights,
    _fit_feature_selection,
    run_feature_selection,
)


@pytest.mark.parametrize(
    "value", [True, False, np.bool_(True), 0, -1, 1.5, "3", np.nan, np.inf]
)
def test_invalid_feature_budget_rejected_at_constructor(value):
    with pytest.raises((TypeError, ValueError), match="select_k_features"):
        MySRRegressor(select_k_features=value)


@pytest.mark.parametrize("k", [1, 3, np.int64(5)])
def test_exact_k_deterministic_original_order_and_input_ownership(k):
    rng = np.random.RandomState(9)
    x = rng.normal(size=(256, 6))
    y = x[:, 2] ** 2 + x[:, 4]
    original_x, original_y = x.copy(), y.copy()
    x.flags.writeable = y.flags.writeable = False
    mask, report = _fit_feature_selection(x, y, k, 17)
    np.testing.assert_array_equal(mask, run_feature_selection(x, y, k, 17))
    assert mask.dtype == np.bool_ and mask.sum() == k
    assert report["selected_indices"] == sorted(np.flatnonzero(mask).tolist())
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)


def test_all_features_skips_proxy_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("k=p must skip proxy fitting")

    monkeypatch.setattr(ExtraTreesRegressor, "fit", forbidden)
    mask, report = _fit_feature_selection(
        np.arange(30).reshape(10, 3), np.arange(10), 3, 0
    )
    assert (
        mask.all()
        and report["method"] == "all_features"
        and report["sampled_rows"] == 0
    )


@pytest.mark.parametrize("rows", [1, 3, 100])
def test_constant_and_tiny_data_are_finite_and_deterministic(rows):
    x = np.ones((rows, 5))
    mask, report = _fit_feature_selection(x, np.ones(rows), 3, 0)
    np.testing.assert_array_equal(mask, [True, True, True, False, False])
    assert report["method"] == "uninformative_fallback"


def test_constant_columns_do_not_displace_a_useful_feature():
    x = np.ones((256, 6))
    x[:, 4] = np.linspace(-1, 1, len(x))
    mask, _ = _fit_feature_selection(x, x[:, 4] ** 2, 2, 3)
    assert mask[4] and mask.sum() == 2


@pytest.mark.parametrize("case", ["duplicates", "multi_scale", "interaction"])
def test_recovers_distinct_useful_groups(case):
    x = np.random.RandomState(4).normal(size=(1200, 32))
    if case == "duplicates":
        x[:, 1:9] = x[:, [0]]
        y = 3 * x[:, 0] + 0.8 * x[:, 20]
        expected = {0, 20}
    elif case == "multi_scale":
        y = np.column_stack([1e6 * x[:, 3], 1e-6 * x[:, 20]])
        expected = {3, 20}
    else:
        y = x[:, 3] * x[:, 20]
        expected = {3, 20}
    mask, report = _fit_feature_selection(x, y, 2, 11)
    assert set(np.flatnonzero(mask)) == expected
    assert report["screening_trees"] == report["refinement_trees"] == 64
    assert report["permutation_repeats"] == 2


def test_extreme_finite_input_and_output_scales_do_not_overflow():
    rng = np.random.RandomState(7)
    x = rng.normal(size=(256, 6))
    x[:, 0] *= 1e250
    x[:, 1] *= 1e-250
    y = np.column_stack([x[:, 0], x[:, 1]])
    with np.errstate(all="raise"):
        mask, report = _fit_feature_selection(x, y, 2, 7)
    assert mask.sum() == 2
    assert all(
        np.isfinite(report[key]).all()
        for key in ["group_scores", "permutation_importance"]
    )


def test_forest_row_and_candidate_budgets_are_bounded(monkeypatch):
    rng = np.random.RandomState(7)
    x = rng.normal(size=(12000, 150))
    y = x[:, 3] ** 2 + 2 * x[:, 80]
    calls = []
    original = ExtraTreesRegressor.fit

    def inspect_fit(self, values, targets, **kwargs):
        calls.append((values.shape, targets.shape))
        return original(self, values, targets, **kwargs)

    monkeypatch.setattr(ExtraTreesRegressor, "fit", inspect_fit)
    mask, report = _fit_feature_selection(x, y, 2, 3)
    assert (
        report["input_rows"] == 12000 and report["sampled_rows"] == MAX_SELECTION_ROWS
    )
    assert [shape[0][0] for shape in calls] == [3072, 3072]
    assert calls[1][0][1] <= 32 and report["validation_rows"] == 1024
    assert mask.sum() == 2


@pytest.mark.parametrize(
    "bad", [np.ones(9), -np.ones(10), np.full(10, np.nan), np.zeros(10)]
)
def test_invalid_proxy_weights_fail_clearly(bad):
    with pytest.raises(ValueError, match="weights"):
        _fit_feature_selection(
            np.arange(30).reshape(10, 3), np.arange(10), 2, 0, sample_weight=bad
        )


def test_large_k_skips_per_group_validation_work(monkeypatch):
    x = np.random.RandomState(4).normal(size=(512, 180))
    y = x[:, 4] + x[:, 90]
    calls = []
    original = ExtraTreesRegressor.fit

    def inspect_fit(self, values, targets, **kwargs):
        calls.append(values.shape)
        return original(self, values, targets, **kwargs)

    monkeypatch.setattr(ExtraTreesRegressor, "fit", inspect_fit)
    mask, report = _fit_feature_selection(x, y, 150, 3)
    assert mask.sum() == 150 and len(calls) == 1
    assert report["validation_rows"] == report["permutation_repeats"] == 0
    assert report["validation_status"] == "large_feature_budget"


def test_weighted_proxy_prefers_the_rows_that_matter():
    x = np.random.RandomState(5).normal(size=(800, 8))
    y = np.concatenate([x[:400, 2], x[400:, 6]])
    weights = np.concatenate([np.full(400, 1000.0), np.ones(400)])
    mask, report = _fit_feature_selection(x, y, 1, 3, sample_weight=weights)
    assert mask[2] and report["weighted"]


def test_extreme_weights_cannot_leave_a_zero_weight_training_fold():
    x = np.random.RandomState(6).normal(size=(256, 8))
    y = x[:, 1] + x[:, 4]
    weights = np.full(256, 1e-250)
    weights[np.random.RandomState(17).permutation(256)[192]] = 1e250
    mask, report = _fit_feature_selection(x, y, 2, 17, sample_weight=weights)
    assert mask.sum() == 2
    assert np.isfinite(report.get("validation_proxy_loss", 0.0))


@pytest.mark.parametrize("asymmetric", [False, True])
def test_uncertainty_proxy_weights_handle_extreme_scales(asymmetric):
    sigma = np.array([[1e-250, 1e250], [2e-250, 2e250]])
    if asymmetric:
        weights = _feature_selection_weights(sigma_minus=sigma, sigma_plus=2 * sigma)
    else:
        weights = _feature_selection_weights(sigma=sigma)
    assert np.isfinite(weights).all() and (weights >= 0).all()
    np.testing.assert_allclose(weights[0] / weights[1], [4, 4])


def small_model(tmp_path, **kwargs):
    options = {
        "binary_operators": ["+", "*"],
        "unary_operators": [],
        "populations": 2,
        "population_size": 12,
        "tournament_selection_n": 3,
        "niterations": 2,
        "ncycles_per_iteration": 2,
        "max_evals": 3000,
        "precision": 64,
        "parallelism": "serial",
        "deterministic": True,
        "random_state": 7,
        "progress": False,
        "verbosity": 0,
        "model_selection": "accuracy",
        "loss_scale": "linear",
        "output_directory": str(tmp_path),
        "select_k_features": 2,
    }
    options.update(kwargs)
    return MySRRegressor(**options)


@pytest.mark.parametrize("asymmetric", [False, True])
def test_float32_uncertainty_does_not_underflow_before_proxy_conversion(asymmetric):
    sigma = np.array([1e-20, 1e20], dtype=np.float32)
    if asymmetric:
        weights = _feature_selection_weights(sigma_minus=sigma, sigma_plus=sigma)
    else:
        weights = _feature_selection_weights(sigma=sigma)
    assert weights.dtype == np.float64 and weights[1] > 0
    np.testing.assert_allclose(
        weights, (float(sigma[0]) / sigma.astype(np.float64)) ** 2
    )


@pytest.mark.parametrize("mode", ["serial", "multithreading", "multiprocessing"])
def test_actual_search_compresses_only_columns_and_replays(tmp_path, monkeypatch, mode):
    import mysr.sr as sr_module

    x = np.random.RandomState(21).normal(size=(512, 12))
    y = 3 * x[:, 3] + 2 * x[:, 8]
    original_run = MySRRegressor._run
    seen = []

    def check_and_run(self, values, targets, *args, **kwargs):
        assert values.shape == (len(x), 2)
        np.testing.assert_array_equal(values, x[:, self.selection_mask_])
        np.testing.assert_array_equal(targets, y)
        seen.append(True)
        return original_run(self, values, targets, *args, **kwargs)

    monkeypatch.setattr(MySRRegressor, "_run", check_and_run)
    model = small_model(
        tmp_path, parallelism=mode, deterministic=mode == "serial", procs=2
    ).fit(x, y)
    assert seen == [True] and model.feature_selection_report_["selected_indices"] == [
        3,
        8,
    ]
    prediction = model.predict(x)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict(x), prediction, rtol=1e-12, atol=1e-12)
    assert restored.feature_selection_report_ == model.feature_selection_report_

    def forbidden(*args, **kwargs):
        raise AssertionError("warm continuation must reuse its feature meaning")

    monkeypatch.setattr(sr_module, "_fit_feature_selection", forbidden)
    model.set_params(warm_start=True).fit(x, y)
    assert model.feature_selection_report_["reused"] and seen == [True, True]


@pytest.mark.parametrize("bad", [None, 1, 3, 0, True, 20])
def test_failed_selection_update_retains_fitted_state(tmp_path, bad):
    x = np.random.RandomState(13).normal(size=(128, 6))
    y = x[:, 1] + x[:, 4]
    model = small_model(tmp_path).fit(x, y)
    prediction, stream = model.predict(x), model.julia_state_stream_
    report = model.feature_selection_report_.copy()
    model.set_params(warm_start=True, select_k_features=bad)
    with pytest.raises((ValueError, TypeError), match="select_k_features"):
        model.fit(x, y)
    np.testing.assert_array_equal(model.predict(x), prediction)
    assert (
        model.julia_state_stream_ is stream
        and model.feature_selection_report_ == report
    )


def test_pandas_order_metadata_dimensions_and_warm_schema(tmp_path):
    x = pd.DataFrame(
        np.random.RandomState(21).normal(size=(512, 8)), columns=list("abcdefgh")
    )
    y = 3 * x["c"] + 2 * x["g"]
    dimensions = [[0] * 7 for _ in x.columns]
    model = small_model(tmp_path).fit(
        x, y, complexity_of_variables=list(range(1, 9)),
        X_dimensions=dimensions, y_dimensions=[0] * 7,
    )
    report = model.feature_selection_report_
    assert report["selected_feature_names"] == ["c", "g"]
    assert model.complexity_of_variables_ == [3, 7]
    assert model.X_dimensions_ == [tuple([0.0] * 7), tuple([0.0] * 7)]
    prediction = model.predict(x)
    np.testing.assert_allclose(model.predict(x[list(reversed(x.columns))]), prediction)
    np.testing.assert_allclose(model.predict(x.to_numpy()), prediction)
    model.set_params(warm_start=True)
    with pytest.raises(ValueError, match="names/order"):
        model.fit(x[list(reversed(x.columns))], y)
    np.testing.assert_array_equal(model.predict(x), prediction)


@pytest.mark.parametrize("uncertainty", ["weights", "symmetry", "asymmetry"])
def test_selection_keeps_all_weight_and_uncertainty_rows(
    tmp_path, monkeypatch, uncertainty
):
    x = np.random.RandomState(7).normal(size=(256, 6))
    y = x[:, 1] + x[:, 4]
    config, metadata = {}, {}
    if uncertainty == "weights":
        metadata["weights"] = np.linspace(1, 2, len(y))
    elif uncertainty == "symmetry":
        config["uncertainty_mode"] = "symmetry"
        metadata["sigma"] = np.linspace(0.1, 0.2, len(y))
    else:
        config["uncertainty_mode"] = "asymmetry"
        metadata["sigma_minus"] = np.full(len(y), 0.1)
        metadata["sigma_plus"] = np.full(len(y), 0.2)
    original = MySRRegressor._run
    seen = []

    def check_and_run(self, values, targets, *args, **kwargs):
        assert values.shape == (len(x), 2)
        np.testing.assert_array_equal(targets, y)
        for name, expected in metadata.items():
            np.testing.assert_array_equal(kwargs[name], expected)
        seen.append(True)
        return original(self, values, targets, *args, **kwargs)

    monkeypatch.setattr(MySRRegressor, "_run", check_and_run)
    model = small_model(tmp_path, **config).fit(x, y, **metadata)
    assert seen == [True] and model.feature_selection_report_["weighted"]


def test_none_is_disabled_and_does_not_add_constructor_parameters(tmp_path):
    x = np.arange(30, dtype=float).reshape(10, 3)
    model = small_model(tmp_path, select_k_features=None).fit(x, x[:, 0])
    assert (
        model.selection_mask_ is None
        and model.feature_selection_report_["status"] == "disabled"
    )
    assert len(inspect.signature(MySRRegressor).parameters) - 1 == 174
    check_is_fitted(model)


@pytest.mark.parametrize("after_pickle", [False, True])
def test_report_does_not_mark_a_fresh_estimator_fitted(after_pickle):
    model = MySRRegressor()
    if after_pickle:
        model = pickle.loads(pickle.dumps(model))
    assert model.feature_selection_report_ is None
    check_no_attributes_set_in_init("MySRRegressor", model)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)


def test_failed_refit_restores_mutated_report_and_stream(tmp_path, monkeypatch):
    x = np.random.RandomState(13).normal(size=(128, 6))
    y = x[:, 1] + x[:, 4]
    model = small_model(tmp_path).fit(x, y)
    state = model.julia_state_stream_.copy()
    report = pickle.loads(pickle.dumps(model.feature_selection_report_))
    prediction = model.predict(x)

    def fail(self, *args, **kwargs):
        self.julia_state_stream_[0] ^= np.uint8(1)
        self.feature_selection_report_["selected_indices"].append(999)
        raise RuntimeError("injected failed continuation")

    monkeypatch.setattr(MySRRegressor, "_run", fail)
    model.set_params(warm_start=True)
    with pytest.raises(RuntimeError, match="injected"):
        model.fit(x, y)
    np.testing.assert_array_equal(model.julia_state_stream_, state)
    assert model.feature_selection_report_ == report
    np.testing.assert_array_equal(model.predict(x), prediction)


def test_profiles_keep_feature_legality_after_compression(tmp_path):
    x = np.random.RandomState(13).normal(size=(256, 6))
    y = x[:, 1] + x[:, 4]
    model = small_model(
        tmp_path,
        population_profiles=[
            {"name": "all", "share": 0.5},
            {"name": "restricted", "share": 0.5, "forbidden_features": ["x1"]},
        ],
    ).fit(x, y)
    report = model._profile_feature_scope_[2]
    assert model.feature_selection_report_["selected_indices"] == [1, 4]
    assert report["restricted"]["available_features"] == ["x4"]
    assert np.all(np.isfinite(model.predict(x)))


def test_afe_selection_prediction_and_invalid_refit_retention(tmp_path):
    from mysr.feature_engineering import (
        FEATEngineConfig,
        FeatureEngineeringConfig,
        SurrogateEngineConfig,
    )

    x = pd.DataFrame(
        np.random.RandomState(5).uniform(0.2, 2, (320, 3)), columns=["a", "b", "c"]
    )
    y = x["a"] - x["b"]
    config = FeatureEngineeringConfig(
        surrogate_engine=SurrogateEngineConfig(
            candidate_operators=("sub",),
            surrogate_min_r2=0.75,
            invariance_min_score=0.86,
            max_iter=1000,
            enable_structural_basis=False,
            enable_anti_invariance=False,
            enable_gradient_probes=False,
            enable_structural_unary_basis=False,
            enable_unary_composition=False,
            enable_recursive_composition=False,
            enable_power_composition=False,
            candidate_unary_operators=(),
            max_generated_features=1,
        ),
        feat_engine=FEATEngineConfig(enabled=False),
    )
    model = small_model(
        tmp_path,
        auto_feature_engineering=True,
        feature_engineering_config=config,
        population_profiles=[
            {"name": "raw", "share": 0.5},
            {"name": "generated", "share": 0.5, "afe": True},
        ],
    ).fit(x, y)
    assert model.selection_mask_.shape == (4,) and model.selection_mask_.sum() == 2
    assert any(
        name.startswith("afe_")
        for name in model.feature_selection_report_["selected_feature_names"]
    )
    visibility = model.feature_engineering_report_["profile_feature_scope"]
    assert visibility["raw"]["available_features"]
    assert all(name in x.columns for name in visibility["raw"]["available_features"])
    prediction = model.predict(x)
    np.testing.assert_allclose(
        model.predict(x.to_numpy()), prediction, rtol=1e-12, atol=1e-12
    )
    report = pickle.loads(pickle.dumps(model.feature_selection_report_))
    model.set_params(select_k_features=1)
    with pytest.raises(ValueError, match="no legal input features"):
        model.fit(x, y)
    np.testing.assert_array_equal(model.predict(x), prediction)
    assert model.feature_selection_report_ == report
