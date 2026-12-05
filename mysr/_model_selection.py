"""Training-loss constrained selection from an existing expression frontier."""

from numbers import Real

import numpy as np
import pandas as pd


def validate_loss_tolerance(value):
    """Validate an absolute tolerance without changing the estimator parameter."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("model_selection_loss_tolerance must be a real number")
    try:
        tolerance = float(value)
    except OverflowError as error:
        raise ValueError(
            "model_selection_loss_tolerance must be finite and non-negative"
        ) from error
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError(
            "model_selection_loss_tolerance must be finite and non-negative"
        )
    return tolerance


def select_simplicity(equations: pd.DataFrame, loss_tolerance):
    """Return the simplest row within an absolute loss gap from the best row."""
    tolerance = validate_loss_tolerance(loss_tolerance)
    if not {"loss", "complexity"} <= set(equations.columns):
        raise ValueError("simplicity selection requires loss and complexity columns")
    if not equations.index.is_unique:
        raise ValueError("simplicity selection requires unique equation row indices")
    try:
        loss = equations["loss"].to_numpy(dtype=float)
        complexity = equations["complexity"].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("loss and complexity must contain numeric values") from error
    valid = np.isfinite(loss) & np.isfinite(complexity) & (complexity >= 0)
    if not np.any(valid):
        raise ValueError("No equation has finite loss and non-negative complexity")
    best_loss = np.min(loss[valid])
    # Comparing a gap also supports signed likelihood losses. Subtraction can
    # overflow for opposite extreme finite values; that gap exceeds any valid
    # finite tolerance and must remain ineligible.
    with np.errstate(over="ignore", invalid="ignore"):
        eligible = valid & ((loss - best_loss) <= tolerance)
    candidates = pd.DataFrame(
        {"complexity": complexity[eligible], "loss": loss[eligible]},
        index=equations.index[eligible],
    )
    return candidates.sort_values(
        ["complexity", "loss"], kind="mergesort"
    ).index[0]
