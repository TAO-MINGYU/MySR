"""Optional selection from an existing single-output, training-MSE frontier."""

import numpy as np

from ._model_selection import select_simplicity


def select_profile_row(equations, y_train, *, selected_row):
    """Return an equation index label for ordinary unweighted scalar MSE.

    Use the same target values and units that produced the training losses.
    When the minimum MSE is at most `1e-10 * var(y_train)`, choose the
    simplest equation within that absolute gap of the minimum. Otherwise
    keep the original selection. Exact complexity/loss ties retain row order.

    The returned label indexes `equations.loc`. MySR uses positional indices
    for explicit equation selection and prediction::

        equations = model.equations_
        label = select_profile_row(equations, y_train, selected_row=model.get_best().name)
        position = equations.index.get_loc(label)
        equation = model.get_best(index=position)
        predictions = model.predict(X_new, index=position)
    """
    target = np.asarray(y_train)
    if target.ndim != 1:
        raise ValueError("y_train must be a one-dimensional scalar regression target")
    if not target.size:
        return selected_row
    with np.errstate(invalid="ignore", over="ignore"):
        gap = 1e-10 * float(np.var(target))
    if not np.isfinite(gap) or gap <= 0:
        return selected_row

    mse = equations["loss"].to_numpy(dtype=float)
    complexity = equations["complexity"].to_numpy(dtype=float)
    valid = np.isfinite(mse) & (mse >= 0) & np.isfinite(complexity) & (complexity >= 0)
    if not valid.any() or mse[valid].min() > gap:
        return selected_row
    return select_simplicity(equations.loc[valid], gap)


def select_precise_profile_row(equations, y_train, *, selected_row):
    """Prefer the simplest row with original-scale relative MSE at most 1e-18.

    Among equally simple eligible rows, choose the lower loss, retaining row
    order on exact ties. Use ordinary profile selection when no such row exists.
    """
    target = np.asarray(y_train)
    if target.ndim == 1 and target.size:
        with np.errstate(invalid="ignore", over="ignore"):
            cutoff = 1e-18 * float(np.var(target))
        if np.isfinite(cutoff) and cutoff > 0:
            loss = equations["loss"].to_numpy(dtype=float)
            complexity = equations["complexity"].to_numpy(dtype=float)
            eligible = ((loss >= 0) & (loss <= cutoff) & np.isfinite(complexity)
                        & (complexity >= 0))
            if np.any(eligible):
                return select_simplicity(equations.loc[eligible], cutoff)
    return select_profile_row(equations, y_train, selected_row=selected_row)
