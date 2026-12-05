# Modified from PySR 2.0.0-beta.3 for MySR.
"""Functions for doing feature selection during preprocessing."""

from __future__ import annotations

import hashlib
import logging
import time
from numbers import Integral

import numpy as np
from numpy import ndarray
from numpy.typing import NDArray

from .utils import ArrayLike

mysr_logger = logging.getLogger(__name__)

MAX_SELECTION_ROWS = 4096
SCREENING_TREES = 64
REFINEMENT_TREES = 64
MAX_REFINEMENT_FEATURES = 128


def validate_select_k_features(value, n_features=None):
    """Validate the column budget without silently treating zero as disabled."""
    if value is None:
        return
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("select_k_features must be a positive integer or None")
    if value <= 0:
        raise ValueError("select_k_features must be a positive integer or None")
    if n_features is not None and value > n_features:
        raise ValueError(
            f"select_k_features={value} exceeds the {n_features} available features"
        )


def _feature_selection_weights(
    weights=None, sigma=None, sigma_minus=None, sigma_plus=None
):
    """Build private squared-error proxy weights; do not change search metadata."""
    if weights is not None:
        return weights
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=np.float64)
        return (np.min(sigma, axis=0) / sigma) ** 2
    if sigma_minus is not None and sigma_plus is not None:
        sigma_minus = np.asarray(sigma_minus, dtype=np.float64)
        sigma_plus = np.asarray(sigma_plus, dtype=np.float64)
        largest = np.maximum(sigma_minus, sigma_plus)
        variance = ((sigma_minus / largest) ** 2 + (sigma_plus / largest) ** 2) / 2
        return (np.min(largest, axis=0) / largest) ** 2 / variance
    return None


def _normalized_targets(target, weights, train):
    """Use training-only scale estimates and finite protection for proxy losses."""
    scale = np.max(np.abs(target[train]), axis=0)
    with np.errstate(over="ignore", under="ignore"):
        normalized = target / np.where(scale > 0, scale, 1)
    normalized = np.clip(normalized, -1e6, 1e6)
    train_weights = weights[train].copy()
    empty = train_weights.sum(axis=0) == 0
    train_weights[:, empty] = 1
    train_weights /= train_weights.sum(axis=0)
    center = (normalized[train] * train_weights).sum(axis=0)
    normalized -= center
    variance = ((normalized[train] ** 2) * train_weights).sum(axis=0)
    active = variance > 0
    with np.errstate(over="ignore", under="ignore"):
        normalized /= np.where(active, np.sqrt(variance), 1)
    np.clip(normalized, -1e6, 1e6, out=normalized)
    normalized[:, ~active] = 0
    return normalized, int(active.sum())


def _fit_feature_selection(
    X, y, select_k_features, random_state=None, *, sample_weight=None
):
    """Return an original-order mask and a compact, serializable fit report."""
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.utils import check_random_state
    from sklearn.utils.validation import check_X_y

    started = time.perf_counter()
    validate_select_k_features(select_k_features)
    if select_k_features is None:
        raise ValueError("A positive select_k_features is required by the selector")
    X, y = check_X_y(X, y, multi_output=True, y_numeric=True)
    n, p = X.shape
    k = int(select_k_features)
    validate_select_k_features(k, p)
    report = {
        "status": "fitted",
        "method": "bounded_extra_trees_group_permutation",
        "scope": "global",
        "requested_k": k,
        "input_features": p,
        "selected_features": k,
        "input_rows": n,
        "max_selection_rows": MAX_SELECTION_ROWS,
        "sampled_rows": 0,
        "training_rows": 0,
        "validation_rows": 0,
        "screening_trees": 0,
        "refinement_trees": 0,
        "permutation_repeats": 0,
        "proxy": "per_output_standardized_squared_error",
        "weighted": sample_weight is not None,
        "reused": False,
    }
    if k == p:
        report.update(
            method="all_features",
            selected_indices=list(range(p)),
            seconds=time.perf_counter() - started,
        )
        return np.ones(p, dtype=bool), report

    target = np.asarray(y).reshape(n, -1)
    output_count = target.shape[1]
    weights = None
    available = np.arange(n)
    if sample_weight is not None:
        weights = np.asarray(sample_weight)
        if weights.ndim == 1 and len(weights) == n:
            weights = np.broadcast_to(weights[:, None], target.shape)
        if weights.shape != target.shape:
            raise ValueError(
                "Feature selection weights must match y or have one value per row"
            )
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Feature selection weights must be finite and nonnegative")
        if np.any(np.max(weights, axis=0) <= 0):
            raise ValueError(
                "Feature selection weights need positive support for every output"
            )
        available = np.flatnonzero(np.any(weights > 0, axis=1))

    rng = check_random_state(random_state)
    rows = (
        rng.choice(available, MAX_SELECTION_ROWS, replace=False)
        if len(available) > MAX_SELECTION_ROWS
        else available
    )
    data = np.asarray(X[rows], dtype=np.float64)
    target = np.asarray(target[rows], dtype=np.float64)
    if weights is None:
        weights = np.ones_like(target)
    else:
        weights = np.asarray(weights[rows], dtype=np.float64).copy()
        maximum = weights.max(axis=0)
        # A bounded uniform sample can miss a rare output's weighted support.
        # Keep the proxy finite without altering the actual fitting weights.
        weights[:, maximum == 0] = 1
        with np.errstate(under="ignore"):
            weights /= np.where(maximum > 0, maximum, 1)
    row_weights = (weights / weights.sum(axis=0)).mean(axis=1)
    row_weights *= len(rows)
    # Ratios outside float64's range become numerical zeros. Remove them from
    # the private proxy before splitting, so a training fold cannot have zero
    # total weight. The actual search keeps every row and its original weights.
    positive = row_weights > 0
    if not np.all(positive):
        rows, data, target, weights, row_weights = (
            values[positive] for values in (rows, data, target, weights, row_weights)
        )
    order = rng.permutation(len(rows))
    refine = len(rows) >= 128 and k <= MAX_REFINEMENT_FEATURES
    split = len(rows) * 3 // 4 if refine else len(rows)
    train, valid = order[:split], order[split:]
    target, active_outputs = _normalized_targets(target, weights, train)
    scale = np.max(np.abs(data[train]), axis=0)
    with np.errstate(over="ignore", under="ignore"):
        data /= np.where(scale > 0, scale, 1)
    np.clip(data, -2, 2, out=data)
    nonconstant = np.ptp(data[train], axis=0) > 0
    report.update(
        sampled_rows=len(rows),
        training_rows=len(train),
        validation_rows=len(valid),
        active_outputs=active_outputs,
        output_count=output_count,
        validation_status=(
            "holdout"
            if refine
            else "large_feature_budget"
            if k > MAX_REFINEMENT_FEATURES
            else "small_sample"
        ),
    )
    if len(train) < 4 or not active_outputs or not np.any(nonconstant):
        indices = np.lexsort((np.arange(p), ~nonconstant))[:k]
        mask = np.zeros(p, dtype=bool)
        mask[indices] = True
        report.update(
            method="uninformative_fallback",
            selected_indices=np.flatnonzero(mask).tolist(),
            seconds=time.perf_counter() - started,
        )
        return mask, report

    tree_target = target[:, 0] if output_count == 1 else target
    training_weights = row_weights[train] / row_weights[train].max()
    screening = ExtraTreesRegressor(
        n_estimators=SCREENING_TREES,
        max_depth=10,
        min_samples_leaf=2,
        max_features=min(p, 32),
        n_jobs=1,
        random_state=rng,
    ).fit(data[train], tree_target[train], sample_weight=training_weights)
    screening_scores = screening.feature_importances_
    pool = min(p, max(k, min(128, 8 * k + 16)))
    candidates = np.lexsort((np.arange(p), ~nonconstant, -screening_scores))[:pool]
    groups, keys = [], {}
    for j, column in enumerate(candidates):
        values = np.asarray(X[rows, column]).copy()
        values[values == 0] = 0  # Canonicalize signed zero without touching X.
        key = hashlib.sha256(values.tobytes()).digest()
        if key not in keys:
            keys[key] = len(groups)
            groups.append([])
        groups[keys[key]].append(j)
    mdi = np.array([screening_scores[candidates[group]].sum() for group in groups])
    permutation = np.zeros(len(groups))
    report.update(screening_trees=SCREENING_TREES, candidate_features=pool)
    if len(valid):
        refinement = ExtraTreesRegressor(
            n_estimators=REFINEMENT_TREES,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=1,
            random_state=rng,
        ).fit(
            data[train][:, candidates],
            tree_target[train],
            sample_weight=training_weights,
        )
        refined_scores = np.array(
            [refinement.feature_importances_[group].sum() for group in groups]
        )
        mdi = (mdi / max(mdi.sum(), 1e-30) + refined_scores) / 2
        validation, expected = data[valid][:, candidates], target[valid]
        validation_weights = row_weights[valid] / row_weights[valid].max()

        def validation_loss(values):
            prediction = refinement.predict(values).reshape(expected.shape)
            return np.average(
                np.mean((prediction - expected) ** 2, axis=1),
                weights=validation_weights,
            )

        baseline = validation_loss(validation)
        for i, group in enumerate(groups):
            modified = validation.copy()
            losses = []
            for _ in range(2):
                modified[:, group] = validation[
                    rng.permutation(len(valid))[:, None], group
                ]
                losses.append(validation_loss(modified))
            permutation[i] = max(0.0, float(np.mean(losses) - baseline))
        report.update(
            refinement_trees=REFINEMENT_TREES,
            permutation_repeats=2,
            validation_proxy_loss=float(baseline),
        )
    score = mdi / max(mdi.sum(), 1e-30)
    if permutation.sum() > 0:
        score = 0.25 * score + 0.75 * permutation / permutation.sum()
    representatives = np.array([min(candidates[group]) for group in groups])
    ranked = np.lexsort((representatives, -score))
    selected = representatives[ranked].tolist()[:k]
    if len(selected) < k:
        selected.extend(int(j) for j in candidates if j not in selected)
    mask = np.zeros(p, dtype=bool)
    mask[selected[:k]] = True
    report.update(
        selected_indices=np.flatnonzero(mask).tolist(),
        groups=[candidates[group].tolist() for group in groups],
        group_scores=score.tolist(),
        permutation_importance=permutation.tolist(),
        seconds=time.perf_counter() - started,
    )
    return mask, report


def run_feature_selection(
    X: ndarray,
    y: ndarray,
    select_k_features: int,
    random_state: np.random.RandomState | None = None,
) -> NDArray[np.bool_]:
    """
    Return a boolean mask for k useful original columns in their original order.

    Uses bounded randomized-tree screening, per-output scale normalization and
    held-out group permutation relevance. Exactly duplicated sampled columns
    share a group. The source X and y are never transformed or modified.
    """
    mask, _ = _fit_feature_selection(X, y, select_k_features, random_state)
    return mask


# Function has not been removed only due to usage in module tests
def _handle_feature_selection(
    X: ndarray,
    select_k_features: int | None,
    y: ndarray,
    variable_names: ArrayLike[str],
):
    if select_k_features is not None:
        selection = run_feature_selection(X, y, select_k_features)
        selected_indices = np.where(selection)[0]
        mysr_logger.info(
            f"Using features {[variable_names[i] for i in selected_indices]}"
        )
        X = X[:, selection]
    else:
        selection = None

    return X, selection
