"""Validation and exact export of the opt-in constant-exponent domain."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real

import numpy as np
import sympy


@dataclass(frozen=True)
class ExponentPolicy:
    mode: str
    bounds: tuple[float, float]
    max_denominator: int
    candidates: tuple[Fraction, ...]
    precision: int

    def fraction(self, value: float) -> Fraction | None:
        dtype = np.float32 if self.precision == 32 else np.float64
        cast_value = dtype(value)
        # Only exact equality at the search precision is allowed. No rounding
        # to the nearest fraction and no tolerance-based rationalization.
        return next((q for q in self.candidates if dtype(float(q)) == cast_value), None)


def build_exponent_policy(
    mode, bounds, max_denominator, *, operators, precision=32
) -> ExponentPolicy | None:
    if mode is None:
        if bounds is not None or max_denominator is not None:
            raise ValueError("Set exponent_mode when specifying exponent limits.")
        return None
    if mode not in ("integer", "fractional", "rational"):
        raise ValueError(
            "exponent_mode must be None, 'integer', 'fractional', or 'rational'."
        )
    if not any(op in ("^", "pow") for op in operators.get(2, ())):
        raise ValueError("exponent_mode requires the built-in binary '^' or 'pow'.")
    bounds = (-4.0, 4.0) if bounds is None else bounds
    if (
        not isinstance(bounds, (tuple, list))
        or len(bounds) != 2
        or any(
            isinstance(x, (bool, np.bool_))
            or not isinstance(x, Real)
            or not math.isfinite(x)
            for x in bounds
        )
    ):
        raise ValueError("exponent_range must contain two finite real bounds.")
    lo, hi = map(float, bounds)
    if not -1e6 <= lo <= hi <= 1e6:
        raise ValueError("exponent_range must be ordered and within [-1e6, 1e6].")
    qmax = (
        (1 if mode == "integer" else 8) if max_denominator is None else max_denominator
    )
    if (
        isinstance(qmax, (bool, np.bool_))
        or not isinstance(qmax, Integral)
        or not 1 <= qmax <= 256
    ):
        raise ValueError("exponent_max_denominator must be an integer in [1, 256].")
    if mode == "integer" and qmax != 1:
        raise ValueError(
            "Integer exponents require exponent_max_denominator=1 or None."
        )
    candidates = []
    for q in range(2 if mode == "fractional" else 1, qmax + 1):
        first, last = math.ceil(lo * q), math.floor(hi * q)
        if last - first > 1_000_000:
            raise ValueError("Exponent range is too large.")
        for p in range(first, last + 1):
            if math.gcd(abs(p), q) == 1:
                candidates.append(Fraction(p, q))
                if len(candidates) > 100_000:
                    raise ValueError("Exponent policy exceeds 100000 candidates.")
    if not candidates:
        raise ValueError("The exponent policy has no legal candidates.")
    if precision not in (32, 64):
        raise ValueError("Exponent restrictions require precision=32 or precision=64.")
    candidates.sort()
    dtype = np.float32 if precision == 32 else np.float64
    values = np.asarray([float(q) for q in candidates], dtype=dtype)
    if len(np.unique(values)) != len(values):
        raise ValueError(
            "Distinct exponent fractions collide at the selected precision."
        )
    return ExponentPolicy(mode, (lo, hi), int(qmax), tuple(candidates), precision)


def exact_exponent_export(expr, policy: ExponentPolicy | None):
    """Preserve constrained exponent identity without changing ordinary coefficients.

    Integer/rational exponents already printed exactly by the backend need no
    conversion. Floating exponents (including older equation-table formats)
    are converted only when they exactly match a legal candidate at the search
    precision. Unary operators such as sqrt are outside this API's scope.
    """
    if policy is None or not expr.args:
        return expr
    args = tuple(exact_exponent_export(arg, policy) for arg in expr.args)
    if isinstance(expr, sympy.Pow) and args[1].is_number:
        exponent = sympy.cancel(args[1])
        if isinstance(exponent, sympy.Float):
            fraction = policy.fraction(float(exponent))
            if fraction is None:
                raise ValueError(
                    "Exported power has an exponent outside the fitted policy."
                )
            exponent = sympy.Rational(fraction.numerator, fraction.denominator)
        if isinstance(exponent, sympy.Rational):
            args = (args[0], exponent)
    if isinstance(expr, (sympy.Pow, sympy.Add, sympy.Mul)):
        return expr.func(*args, evaluate=False)
    return expr.func(*args)


def allows_feature_node(node, policy: ExponentPolicy | None) -> bool:
    """Apply the same exponent domain to explicit AFE power nodes."""
    if policy is None:
        return True
    if node.operator == "power" and (
        node.value is None or policy.fraction(float(node.value)) is None
    ):
        return False
    return all(allows_feature_node(child, policy) for child in node.children)
