"""Weighted output aggregation must retain scalar semantics and bounded work."""
import pickle

import numpy as np
import pytest

from mysr import feature_sampling as module
from mysr.feature_sampling import _relevance_distribution, fit_feature_sampling


def _data(outputs=6):
    rng = np.random.default_rng(34337)
    X = rng.normal(size=(64, 7))
    y = np.column_stack([X[:, j % 7] ** 2 + .1*rng.normal(size=len(X)) for j in range(outputs)])
    weights = np.exp(np.linspace(-1, 1, len(X)))
    return X, y, weights


@pytest.mark.parametrize("mode", ["relevance", "relevance_adaptive"])
@pytest.mark.parametrize("profile", ["shared", "interleaved", "groups"])
def test_grouped_scores_equal_original_ordered_scalar_aggregation_bitwise(mode, profile):
    X, y, weights = _data()
    y[:, 3] = 1.
    q = np.column_stack([weights if (profile == "shared" or (j % 2 == 0 if profile == "interleaved" else j in (0, 1, 4, 5))) else weights[::-1] for j in range(y.shape[1])])
    expected_scores = np.zeros(X.shape[1])
    active = 0
    for j in range(y.shape[1]):
        _, one = fit_feature_sampling(X, y[:, j], mode, sample_weight=q[:, j])
        if one["effective"] == "relevance":
            expected_scores += np.asarray(one["scores"])
            active += 1
    expected_scores /= active
    expected = _relevance_distribution(expected_scores ** 2, adaptive=mode == "relevance_adaptive")[0]
    prior, report = fit_feature_sampling(X, y, mode, sample_weight=q)
    assert np.asarray(report["scores"]).tobytes() == expected_scores.tobytes()
    assert prior.tobytes() == expected.tobytes()
    assert report["active_outputs"] == active == 5
    assert report["maximum_cached_target_kernels"] <= 8
    assert report["feature_kernel_calls"] == X.shape[1]*report["feature_kernel_blocks"]


def test_seventeen_shared_outputs_are_processed_in_bounded_chunks(monkeypatch):
    X, y, weights = _data(17)
    original = module._weighted_distance_kernel
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "_weighted_distance_kernel", counted)
    state = pickle.dumps(np.random.get_state())
    before = X.tobytes(), y.tobytes(), weights.tobytes()
    prior, report = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    assert prior is not None and report["active_outputs"] == 17
    assert report["target_kernel_cache_limit"] == report["maximum_cached_target_kernels"] == 8
    assert report["feature_kernel_blocks"] == 3
    assert report["feature_kernel_calls"] == 3*X.shape[1]
    assert report["target_kernel_calls"] == 17
    assert len(calls) == 17+3*X.shape[1]
    assert report["feature_distance_pair_slots_per_feature"] == 3*len(X)**2
    assert report["distance_pairs_per_feature"] == 17*len(X)**2
    assert before == (X.tobytes(), y.tobytes(), weights.tobytes())
    assert pickle.dumps(np.random.get_state()) == state


def test_constant_outputs_do_not_compute_or_retain_feature_kernels():
    X, y, weights = _data(4)
    y[:] = 1.
    prior, report = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    assert prior is None
    assert report["target_kernel_calls"] == 4
    assert report["feature_kernel_calls"] == report["feature_kernel_blocks"] == 0
    assert report["maximum_cached_target_kernels"] == 0


def test_kernel_data_is_local_to_each_call():
    X, y, weights = _data(4)
    first, report = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    order = np.array([6, 2, 1, 5, 3, 0, 4])
    X[:] = X[:, order]
    second, updated = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    np.testing.assert_allclose(second, first[order], rtol=1e-14, atol=1e-15)
    assert report["feature_kernel_calls"] == updated["feature_kernel_calls"] == X.shape[1]


def test_exactly_proportional_weights_can_share_the_same_normalized_kernel():
    X, y, weights = _data(2)
    prior, report = fit_feature_sampling(X, y, "relevance", sample_weight=np.column_stack([weights, 2*weights]))
    expected, _ = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    assert prior.tobytes() == expected.tobytes()
    assert report["feature_kernel_calls"] == X.shape[1]
    assert report["feature_kernel_reused_output_calls"] == X.shape[1]


def _assert_native_checkpoint_contract(model, X, y, expected):
    from mysr.julia_helpers import jl_deserialize

    options = jl_deserialize(model.julia_options_stream_)
    # Core rescales before normalizing to support very large finite weights.
    # The native vector can differ from the frontend prior by rounding.
    native_expected = expected / expected.max()
    native_expected /= native_expected.sum()
    np.testing.assert_array_equal(np.asarray(options.feature_sampling_weights), native_expected)
    report = model.feature_sampling_report_
    np.testing.assert_array_equal(report["weights"], expected)
    assert report["active_outputs"] == 2 and report["feature_kernel_calls"] == X.shape[1]
    assert report["maximum_cached_target_kernels"] == 2
    state = model.julia_state_stream_.tobytes(), model.julia_options_stream_.tobytes()
    prediction = model.predict(X)
    assert prediction.shape == y.shape and np.isfinite(prediction).all()
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), prediction)
    assert restored.feature_sampling_report_ == report
    assert state == (model.julia_state_stream_.tobytes(), model.julia_options_stream_.tobytes())


def test_shared_weight_multioutput_native_bridge_and_checkpoint(tmp_path):
    from mysr import MySRRegressor

    X, y, weights = _data(2)
    X, y, weights = X[:32, :3], y[:32], weights[:32]
    weights = np.column_stack([weights, weights])
    expected, _ = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    model = MySRRegressor(feature_sampling="relevance", optimizer_algorithm="LeastSquaresBFGS",
        precision=64, niterations=1, populations=1, population_size=8, tournament_selection_n=2,
        ncycles_per_iteration=1, max_evals=200, maxsize=10,
        binary_operators=["+", "*"], unary_operators=[], parallelism="serial", deterministic=True,
        random_state=34343, progress=False, verbosity=0, output_directory=str(tmp_path))
    model.fit(X, y, weights=weights)
    _assert_native_checkpoint_contract(model, X, y, expected)
