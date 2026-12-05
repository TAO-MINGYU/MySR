# Modified from PySR 2.0.0-beta.3 for MySR.
"""Code for exporting discovered expressions to numpy"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sympy import Expr, Symbol, lambdify  # type: ignore
from sympy.printing.numpy import NumPyPrinter

from ._sympy_pickle import _preserve_expression


def _restricted_power(base, exponent):
    base = np.asarray(base)
    if not np.issubdtype(base.dtype, np.floating):
        base = base.astype(float)
    exponent = np.asarray(exponent, dtype=base.dtype)
    valid = np.isfinite(base) & (
        ((exponent == np.floor(exponent)) | (base >= 0))
        & ~((base == 0) & (exponent < 0))
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        value = np.power(base, exponent)
    return np.where(valid & np.isfinite(value), value, np.nan)


class _RestrictedPowerPrinter(NumPyPrinter):
    def _print_Pow(self, expr):
        return (
            f"mysr_restricted_power({self._print(expr.base)}, {self._print(expr.exp)})"
        )


def sympy2numpy(eqn, sympy_symbols, *, selection=None, guarded_power=False):
    return CallableEquation(
        eqn, sympy_symbols, selection=selection, guarded_power=guarded_power
    )


class CallableEquation:
    """Simple wrapper for numpy lambda functions built with sympy"""

    _sympy: Expr
    _sympy_symbols: list[Symbol]
    _selection: NDArray[np.bool_] | None

    def __init__(self, eqn, sympy_symbols, selection=None, guarded_power=False):
        self._sympy = eqn
        self._sympy_symbols = sympy_symbols
        self._selection = selection
        self._guarded_power = guarded_power

    def __repr__(self):
        return f"MySRFunction(X=>{self._sympy})"

    def __getstate__(self):
        # lambdify creates a runtime function that ordinary pickle cannot save.
        # Old checkpoints have no cache; both old and new objects rebuild lazily.
        state = {
            key: value for key, value in self.__dict__.items() if key != "_lambda_cache"
        }
        state["_sympy"] = _preserve_expression(state["_sympy"])
        return state

    def __call__(self, X):
        expected_shape = (X.shape[0],)
        if isinstance(X, pd.DataFrame):
            # Lambda function takes as argument:
            return self._lambda(
                **{k: X[k].values for k in map(str, self._sympy_symbols)}
            ) * np.ones(expected_shape)

        if self._selection is not None and X.shape[1] != self._selection.sum():
            warnings.warn(
                "`X` should be of shape (n_samples, len(self._selection)). "
                "Automatically filtering `X` to selection. "
                "Note: Filtered `X` column order may not match column order in fit "
                "this may lead to incorrect predictions and other errors."
            )
            X = X[:, self._selection]

        return self._lambda(*X.T) * np.ones(expected_shape)

    @property
    def _lambda(self):
        guarded_power = getattr(self, "_guarded_power", False)
        key = (self._sympy, tuple(self._sympy_symbols), guarded_power)
        cached = getattr(self, "_lambda_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        if guarded_power:
            compiled = lambdify(
                self._sympy_symbols,
                self._sympy,
                modules=[
                    {
                        "mysr_restricted_power": _restricted_power,
                        "functools": functools,
                    },
                    "numpy",
                    "scipy",
                ],
                printer=_RestrictedPowerPrinter(),
            )
        else:
            compiled = lambdify(self._sympy_symbols, self._sympy)
        self._lambda_cache = (key, compiled)
        return compiled
