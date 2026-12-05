"""Weighted empirical priors: independent oracles and input/weight contracts."""

import pickle

import numpy as np
import pytest

from mysr.feature_sampling import fit_feature_sampling


def _data():
    rng = np.random.default_rng(19600)
    X = rng.normal(size=(96, 6))
    return X, X[:, 2] ** 2, rng.uniform(0.5, 2, 96)


def _kernel(values):
    distances = np.abs(values[:, None] - values[None, :])
    centered = (
        distances
        - distances.mean(0)[None, :]
        - distances.mean(1)[:, None]
        + distances.mean()
    )
    return centered / np.linalg.norm(centered)


@pytest.mark.parametrize("seed", range(19570, 19575))
def test_weighted_scores_match_explicit_integer_row_replication(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(8, 4))
    y = X[:, 2] ** 2 + 0.1 * rng.normal(size=8)
    weights = np.array([1, 2, 3, 4, 1, 2, 3, 4])
    prior, report = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    indices = np.repeat(np.arange(8), weights)
    ky = _kernel(y[indices])
    expected = [np.sum(_kernel(X[indices, j]) * ky) for j in range(4)]
    np.testing.assert_allclose(report["scores"], expected, rtol=2e-13, atol=2e-13)
    assert prior is not None and report["effective"] == "relevance"
    assert report["method"] == "weighted_empirical_distance_correlation"
    assert not report["bias_corrected"] and not report["physical_work_complete"]


@pytest.mark.parametrize("mode", ["relevance", "relevance_adaptive"])
@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_weight_scale_invariance_and_positive_exploration(mode, scale):
    X, y, weights = _data()
    before, _ = fit_feature_sampling(X, y, mode, sample_weight=weights)
    actual, report = fit_feature_sampling(X, y, mode, sample_weight=weights * scale)
    np.testing.assert_allclose(actual, before, rtol=1e-13, atol=1e-14)
    assert np.all(actual >= report["uniform_mixture"] / 6 - 1e-15)
    assert actual.sum() == pytest.approx(1)


@pytest.mark.parametrize("mode", ["relevance", "relevance_adaptive"])
def test_zero_weight_padding_cannot_change_the_prior_or_sampling_quota(mode):
    X, y, weights = _data()
    expected, _ = fit_feature_sampling(X, y, mode, sample_weight=weights)
    actual, report = fit_feature_sampling(
        np.vstack([X, np.full((300, 6), 1e200)]),
        np.r_[y, np.full(300, 1e200)],
        mode,
        sample_weight=np.r_[weights, np.zeros(300)],
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)
    assert report["sampled_rows"] == 96
    assert report["output_diagnostics"][0]["captured_weight_fraction"] == pytest.approx(
        1
    )


def test_input_scale_and_column_order_are_respected():
    X, y, weights = _data()
    expected, _ = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    order = [5, 1, 0, 2, 3, 4]
    actual, _ = fit_feature_sampling(
        -X[:, order] * 1e200, y * 1e-200, "relevance", sample_weight=weights
    )
    np.testing.assert_allclose(actual, expected[order], rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("kind", ["empty", "negative", "nan", "inf", "zero", "shape"])
def test_invalid_or_empty_weight_inputs_fall_back_without_a_prior(kind):
    X, y, weights = _data()
    if kind == "empty":
        weights = np.empty(0)
    elif kind == "negative":
        weights[0] = -1
    elif kind == "nan":
        weights[0] = np.nan
    elif kind == "inf":
        weights[0] = np.inf
    elif kind == "zero":
        weights[:] = 0
    else:
        weights = weights[:-1]
    prior, report = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    assert (
        prior is None and report["effective"] == "uniform" and report["weights"] is None
    )


@pytest.mark.parametrize("positive", [1, 3, "ill_scaled"])
def test_insufficient_effective_rows_preserve_uniform_sampling(positive):
    X, y, _ = _data()
    weights = np.zeros(96)
    if positive == "ill_scaled":
        weights[:] = 1e-308
        weights[0] = 1e308
    else:
        weights[:positive] = np.arange(1, positive + 1)
    prior, report = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    assert prior is None
    assert (
        report["output_diagnostics"][0]["reason"]
        == "insufficient_effective_weighted_rows"
    )


@pytest.mark.parametrize("kind", ["inputs", "targets"])
def test_no_weighted_variation_returns_uniform(kind):
    X, y, weights = _data()
    if kind == "inputs":
        X[:] = 1
    else:
        y[:] = 1
    prior, report = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    assert prior is None and report["effective"] == "uniform"


def test_multioutput_has_separate_row_weights_and_ignores_constant_outputs():
    X, _, weights = _data()
    y = np.column_stack([X[:, 2] ** 2, np.sin(X[:, 4]), np.ones(96)])
    w = np.column_stack([weights, weights[::-1], weights])
    prior, report = fit_feature_sampling(X, y, "relevance", sample_weight=w)
    assert report["active_outputs"] == 2
    assert [r["active"] for r in report["output_diagnostics"]] == [True, True, False]
    assert prior[2] + prior[4] > 2 / 6 + 0.10
    first = fit_feature_sampling(X, y[:, 0], "relevance", sample_weight=w[:, 0])[1][
        "scores"
    ]
    second = fit_feature_sampling(X, y[:, 1], "relevance", sample_weight=w[:, 1])[1][
        "scores"
    ]
    np.testing.assert_allclose(report["scores"], (np.array(first) + second) / 2)


def test_wide_row_sampling_is_bounded_deterministic_and_reported():
    rng = np.random.default_rng(19610)
    X = rng.normal(size=(1024, 6))
    y, weights = X[:, 2] ** 2, np.linspace(0.5, 2, 1024)
    first, report = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    second, _ = fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    np.testing.assert_array_equal(first, second)
    assert report["sampled_rows"] == 256
    assert report["distance_pairs_per_feature"] == 256**2
    assert 0 < report["output_diagnostics"][0]["captured_weight_fraction"] < 1


def test_prior_does_not_mutate_inputs_or_global_random_state():
    X, y, weights = _data()
    original = X.copy(), y.copy(), weights.copy()
    state = pickle.dumps(np.random.get_state())
    fit_feature_sampling(X, y, "relevance", sample_weight=weights)
    assert pickle.dumps(np.random.get_state()) == state
    for a, b in zip((X, y, weights), original):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("mode", ["relevance", "relevance_adaptive"])
@pytest.mark.parametrize("weight", [1.0, 1e-200, 1e200])
def test_equal_weights_retain_original_unweighted_values_and_reports(mode, weight):
    X, y, _ = _data()
    expected, before = fit_feature_sampling(X, y, mode)
    actual, after = fit_feature_sampling(X, y, mode, sample_weight=np.full(96, weight))
    np.testing.assert_array_equal(actual, expected)
    before.pop("setup_seconds")
    after.pop("setup_seconds")
    assert before == after and after["method"] == "u_distance_correlation"
