"""Private sparse FEAT objective and replayable residual cache."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._feature_initialization import _add_preferred_group_work, predict_affine, sparse_head


def initialize(engine: Any) -> None:
    engine._sparse_proxy_models_ = {}
    engine._sparse_proxy_work_ = {
        "proxy_calls": 0,
        "small_affine_solves": 0,
        "failed_proxy_calls": 0,
        "intercept_fallbacks": 0,
        "residual_cache_hits": 0,
        "residual_cache_misses": 0,
        "head_selection_source": "private_construction",
        "coefficient_convention": "standardized_columns",
        "work_accounting": "successful_affine_solves_returned_by_sparse_head",
        "physical_work_complete": False,
    }


def score(
    engine: Any,
    nodes: tuple[Any, ...],
    train_matrix: NDArray[np.float64],
    construction_matrix: NDArray[np.float64],
    validation_matrix: NDArray[np.float64],
    *,
    capture_training_residual: bool = False,
) -> tuple[float, float, tuple[float, ...], NDArray[np.float64]]:
    if not hasattr(engine, "_sparse_proxy_work_"):
        initialize(engine)
    work = engine._sparse_proxy_work_
    work["proxy_calls"] += 1
    costs = [
        engine.complexity_spec_.variable_cost(i) for i in range(engine.n_features_in_)
    ] + [engine._node_complexity(node) for node in nodes]
    groups = None
    if nodes:
        groups = (tuple(range(engine.n_features_in_, train_matrix.shape[1])),)
    try:
        head = sparse_head(
            train_matrix,
            engine._target_train,
            construction_matrix,
            engine._target_construction,
            complexities=costs,
            max_terms=getattr(engine.config, "proxy_max_terms", 3),
            max_complexity=getattr(engine.config, "proxy_max_complexity", 18),
            constant_cost=engine.complexity_spec_.constant_complexity,
            mul_cost=engine.complexity_spec_.operator_cost("mul"),
            add_cost=engine.complexity_spec_.operator_cost("add"),
            preferred_groups=groups,
        )
    except np.linalg.LinAlgError as error:
        work["failed_proxy_calls"] += 1
        raise ValueError("Sparse affine proxy solve failed") from error
    except (ValueError, FloatingPointError):
        work["failed_proxy_calls"] += 1
        raise
    work["small_affine_solves"] += head["linear_solve_calls"]
    _add_preferred_group_work(work, head)
    model = head["selected"]
    if model is None:
        model = {
            "indices": [],
            "coefficients": [],
            "intercept": float(np.mean(engine._target_train)),
        }
        work["intercept_fallbacks"] += 1
    if capture_training_residual:
        engine._screen_training_residual_ = engine._target_train - predict_affine(
            model, train_matrix
        )
        engine._screen_training_predictions_ = 1
    construction_prediction = predict_affine(model, construction_matrix)
    validation_prediction = predict_affine(model, validation_matrix)
    cnmse = engine._nmse(engine._target_construction, construction_prediction)
    vnmse = engine._nmse(engine._target_validation, validation_prediction)
    variance = max(float(np.var(engine._target_construction)), 1.0e-12)
    per_case = (construction_prediction - engine._target_construction) ** 2 / variance
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scales = np.std(train_matrix, axis=0)
    magnitudes = np.max(np.abs(train_matrix), axis=0)
    sensitive = (magnitudes > np.sqrt(np.finfo(float).max / len(train_matrix))) | (
        (magnitudes > 0) & (magnitudes < np.sqrt(np.finfo(float).tiny))
    )
    if np.any(sensitive):
        scales[sensitive] = (
            np.std(train_matrix[:, sensitive] / magnitudes[sensitive], axis=0)
            * magnitudes[sensitive]
        )
    scales = np.where(scales > 0, scales, 1.0)
    coefficients = np.zeros(train_matrix.shape[1])
    coefficients[model["indices"]] = (
        np.asarray(model["coefficients"]) * scales[model["indices"]]
    )
    signature = tuple(node.signature for node in nodes)
    engine._sparse_proxy_models_[signature] = {
        "model": model,
        "construction_nmse": cnmse,
        "validation_nmse": vnmse,
        "linear_solve_calls": head["linear_solve_calls"],
    }
    return cnmse, vnmse, tuple(float(c) for c in coefficients), per_case


def construction_residual(
    engine: Any, signature: tuple[str, ...], matrix: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    if not hasattr(engine, "_sparse_proxy_work_"):
        initialize(engine)
    cached = engine._sparse_proxy_models_.get(signature)
    if cached is None:
        engine._sparse_proxy_work_["residual_cache_misses"] += 1
        return None
    engine._sparse_proxy_work_["residual_cache_hits"] += 1
    return engine._target_construction - predict_affine(cached["model"], matrix)
