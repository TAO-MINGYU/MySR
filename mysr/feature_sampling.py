"""Training-only variable sampling with positive support for every input.

U-centering and the signed bias-corrected squared distance correlation follow
https://dcor.readthedocs.io/en/latest/functions/dcor.u_centered.html .
Nonuniform row weights use a separately centered weighted empirical kernel,
with integer-replication oracles; it is not an unbiased U estimator.
This private NumPy implementation introduces no additional runtime dependency.
"""
from __future__ import annotations

import time

import numpy as np

MAX_SAMPLING_ROWS = 256
UNIFORM_MIXTURE = 0.5
MIN_UNIFORM_MIXTURE = 0.1


def validate_feature_sampling(mode):
    if not isinstance(mode, str) or mode not in ("uniform", "relevance", "relevance_adaptive"):
        raise ValueError("feature_sampling must be 'uniform', 'relevance', or 'relevance_adaptive'")


def _u_distance_kernel(values):
    values = np.asarray(values, dtype=np.float64)
    scale = np.max(np.abs(values))
    if not np.isfinite(scale) or scale == 0:
        return None
    values = values / scale
    distances = np.abs(values[:, None] - values[None, :])
    n = len(values)
    sums = distances.sum(axis=0)
    centered = (distances - (sums[:, None] + sums[None, :]) / (n - 2)
                + sums.sum() / ((n - 1) * (n - 2)))
    np.fill_diagonal(centered, 0)
    norm = np.linalg.norm(centered)
    return centered / norm if np.isfinite(norm) and norm > 0 else None


def _relevance_distribution(masses, *, adaptive=False):
    """Fixed exploration is standard; concentration adaptation is opt-in."""
    p = len(masses)
    probabilities = masses / masses.sum()
    concentration = float(np.clip((p * np.sum(probabilities**2) - 1) / (p - 1), 0, 1))
    if adaptive:
        mixture = float(np.clip(
            UNIFORM_MIXTURE - (UNIFORM_MIXTURE - MIN_UNIFORM_MIXTURE) * concentration,
            MIN_UNIFORM_MIXTURE, UNIFORM_MIXTURE,
        ))
        prior = mixture / p + (1 - mixture) * probabilities
    else:
        mixture = UNIFORM_MIXTURE
        # Retain the original fixed-prior operation order exactly.
        prior = UNIFORM_MIXTURE / p + (1 - UNIFORM_MIXTURE) * masses / masses.sum()
    prior /= prior.sum()
    return prior, mixture, concentration


def _weighted_distance_kernel(values, probabilities):
    values = np.asarray(values, dtype=np.float64)
    scale = np.max(np.abs(values))
    if not np.isfinite(scale) or scale == 0:
        return None
    values = values / scale
    distances = np.abs(values[:, None] - values[None, :])
    averages = distances @ probabilities
    centered = (
        distances - averages[:, None] - averages[None, :] + probabilities @ averages
    )
    centered *= np.sqrt(probabilities[:, None] * probabilities[None, :])
    norm = np.linalg.norm(centered)
    return centered / norm if np.isfinite(norm) and norm > 0 else None

def _weighted_feature_prior(X, y, sample_weight, mode, distribution):
    """Return a weighted training prior and explicit per-output diagnostics."""
    n, p = X.shape
    targets = np.asarray(y, dtype=np.float64).reshape(n, -1)
    weights = np.asarray(sample_weight, dtype=np.float64)
    if weights.shape == (n,):
        weights = np.broadcast_to(weights[:, None], targets.shape)
    elif weights.shape == (n, 1):
        weights = np.broadcast_to(weights, targets.shape)
    report = dict(
        method="weighted_empirical_distance_correlation",
        bias_corrected=False,
        row_sampling_policy="uniform_positive_rows_then_weighted_centering_v1",
        max_sampling_rows=MAX_SAMPLING_ROWS,
        physical_work_complete=False,
        output_diagnostics=[],
    )
    if (
        weights.shape != targets.shape
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):
        report["reason"] = "invalid_sample_weights"
        return None, report
    scores = np.zeros(p)
    active = 0
    block_inputs = block_probabilities = block_rows = None
    block_targets = []
    report.update(target_kernel_calls=0, feature_kernel_calls=0,
        feature_kernel_blocks=0, maximum_cached_target_kernels=0,
        target_kernel_cache_limit=8, feature_distance_pair_slots_per_feature=0,
        kernel_reuse_policy="bounded_consecutive_equal_weight_groups_v1")

    def flush():
        if not block_targets:
            return
        report["feature_kernel_blocks"] += 1
        report["feature_distance_pair_slots_per_feature"] += len(block_rows)**2
        for j in range(p):
            report["feature_kernel_calls"] += 1
            feature_kernel = _weighted_distance_kernel(block_inputs[:, j], block_probabilities)
            if feature_kernel is not None:
                # Keep every output's original clipping and addition order.
                for kernel in block_targets:
                    scores[j] += float(np.clip(np.sum(feature_kernel * kernel), 0.0, 1.0))
        block_targets.clear()

    for output, (target, raw) in enumerate(zip(targets.T, weights.T)):
        item = dict(output=output, active=False, sampled_rows=0)
        report["output_diagnostics"].append(item)
        maximum = float(np.max(raw))
        if maximum <= 0:
            item["reason"] = "empty_output_weight"
            continue
        scaled = raw / maximum
        positive = np.flatnonzero(scaled > 0)
        full_total = float(scaled.sum())
        full_effective = full_total**2 / float(scaled @ scaled)
        item.update(positive_rows=len(positive), full_effective_rows=full_effective)
        if len(positive) < 4 or full_effective < 4:
            item["reason"] = "insufficient_effective_weighted_rows"
            continue
        rows = (
            positive
            if len(positive) <= MAX_SAMPLING_ROWS
            else np.random.default_rng(0).choice(
                positive, MAX_SAMPLING_ROWS, replace=False
            )
        )
        mass = scaled[rows]
        total = float(mass.sum())
        probabilities = mass / total
        effective = 1.0 / float(probabilities @ probabilities)
        item.update(
            positive_rows=len(positive),
            sampled_rows=len(rows),
            effective_rows=effective,
            captured_weight_fraction=total / full_total,
        )
        if total / full_total < 0.5 * len(rows) / len(positive):
            item["reason"] = "insufficient_sampled_weight_mass"
            continue
        if len(rows) < 4 or effective < 4:
            item["reason"] = "insufficient_effective_weighted_rows"
            continue
        inputs = np.asarray(X[rows], dtype=np.float64)
        target = target[rows]
        if not np.isfinite(inputs).all() or not np.isfinite(target).all():
            item["reason"] = "nonfinite_training_values"
            continue
        report["target_kernel_calls"] += 1
        kernel = _weighted_distance_kernel(target, probabilities)
        if kernel is None:
            item["reason"] = "constant_targets"
            continue
        if block_targets and (not np.array_equal(rows, block_rows)
                or not np.array_equal(probabilities, block_probabilities)):
            flush()
        if not block_targets:
            block_inputs, block_probabilities, block_rows = inputs, probabilities, rows
        block_targets.append(kernel)
        report["maximum_cached_target_kernels"] = max(report["maximum_cached_target_kernels"], len(block_targets))
        item.update(active=True, reason="fitted")
        active += 1
        if len(block_targets) >= 8:
            flush()
    flush()
    report["feature_kernel_reused_output_calls"] = active*p-report["feature_kernel_calls"]
    if not active:
        report["reason"] = "no_active_weighted_outputs"
        return None, report
    scores /= active
    masses = scores**2
    if not np.isfinite(masses).all() or masses.sum() == 0:
        report["reason"] = "no_positive_dependence"
        return None, report
    prior, mixture, concentration = distribution(
        masses, adaptive=mode == "relevance_adaptive"
    )
    report.update(
        reason="fitted",
        scores=scores.tolist(),
        weights=prior.tolist(),
        active_outputs=active,
        uniform_mixture=mixture,
        normalized_concentration=concentration,
    )
    return prior, report


def fit_feature_sampling(X, y, mode, *, sample_weight=None, supported=True):
    """Return private native weights and a report; never select/drop columns.

The signed U-centered kernel cosine is a bias-corrected squared distance
correlation. Positive scores are squared and mixed with 50% uniform mass.
The explicit relevance_adaptive mode instead uses training concentration to
choose 10--50% uniform mass; matched development did not support it by default.
The private row sampler is independent of search/global RNGs. All setup is
performed inside fit, so a whole-fit benchmark includes it in the search clock.
"""
    validate_feature_sampling(mode)
    started = time.perf_counter()
    n, p = X.shape
    report = dict(requested=mode, effective="uniform", input_rows=int(n),
                  input_features=int(p), sampled_rows=0, weights=None,
                  uniform_mixture=UNIFORM_MIXTURE, method="u_distance_correlation",
                  sampling_policy=("concentration_adaptive_v1" if mode == "relevance_adaptive"
                                   else "fixed_uniform_v1"),
                  setup_seconds=0.0, physical_work_complete=False)

    def uniform(reason):
        report.update(reason=reason, setup_seconds=time.perf_counter() - started)
        return None, report

    if mode == "uniform":
        return uniform("requested_uniform")
    if not supported:
        return uniform("requires_ordinary_empirical_expression")
    if p <= 1 or n < 4:
        return uniform("single_feature_or_insufficient_rows")
    if np.iscomplexobj(X) or np.iscomplexobj(y):
        return uniform("requires_real_inputs_and_targets")
    if sample_weight is not None:
        weights = np.asarray(sample_weight)
        if weights.size == 0 or not np.isfinite(weights).all():
            return uniform("nonuniform_sample_weights")
        if np.all(weights == weights.flat[0]):
            if weights.flat[0] <= 0:
                return uniform("nonuniform_sample_weights")
        else:
            prior, details = _weighted_feature_prior(
                X, y, weights, mode, _relevance_distribution,
            )
            report.update(details)
            diagnostics = details["output_diagnostics"]
            report["sampled_rows"] = max((item["sampled_rows"] for item in diagnostics), default=0)
            report["distance_pairs_per_feature"] = sum(
                item["sampled_rows"] ** 2 for item in diagnostics if item["active"]
            )
            if prior is None:
                return uniform(details["reason"])
            report.update(effective="relevance", setup_seconds=time.perf_counter() - started)
            return prior, report
    rows = (np.arange(n) if n <= MAX_SAMPLING_ROWS else
            np.random.default_rng(0).choice(n, MAX_SAMPLING_ROWS, replace=False))
    inputs = np.asarray(X[rows], dtype=np.float64)
    targets = np.asarray(y[rows], dtype=np.float64).reshape(len(rows), -1)
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        return uniform("nonfinite_training_values")
    report["sampled_rows"] = len(rows)
    target_kernel = np.zeros((len(rows), len(rows)))
    active = 0
    for column in targets.T:
        kernel = _u_distance_kernel(column)
        if kernel is not None:
            target_kernel += kernel
            active += 1
    if active == 0:
        return uniform("constant_targets")
    target_kernel /= active
    scores = np.zeros(p)
    for j in range(p):
        kernel = _u_distance_kernel(inputs[:, j])
        if kernel is not None:
            scores[j] = max(0.0, float(np.sum(kernel * target_kernel)))
    masses = scores**2
    if not np.isfinite(masses).all() or masses.sum() == 0:
        return uniform("no_positive_dependence")
    prior, mixture, concentration = _relevance_distribution(
        masses, adaptive=mode == "relevance_adaptive",
    )
    report.update(effective="relevance", reason="fitted", weights=prior.tolist(),
                  uniform_mixture=mixture, normalized_concentration=concentration,
                  scores=scores.tolist(), active_outputs=active,
                  distance_pairs_per_feature=len(rows)**2,
                  setup_seconds=time.perf_counter() - started)
    return prior, report
