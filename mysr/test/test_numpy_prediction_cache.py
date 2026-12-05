"""Independent prediction oracles and compilation-cache lifetime checks."""

import copy
import pickle
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import sympy

from mysr import MySRRegressor, export_numpy


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("expression", ["linear", "nonlinear", "constant"])
def test_numpy_prediction_matches_independent_oracle(dtype, expression):
    X = np.array([[0.2, -0.5], [1.2, 0.3], [-0.8, 0.7]], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        X += 0.2j
    a, b = sympy.symbols("a b")
    if expression == "linear":
        expr = a + 2 * b
        expected = X[:, 0] + 2 * X[:, 1]
    elif expression == "nonlinear":
        expr = sympy.sin(a) + sympy.exp(b) / (1 + a * a)
        expected = np.sin(X[:, 0]) + np.exp(X[:, 1]) / (1 + X[:, 0] ** 2)
    else:
        expr = sympy.Integer(3)
        expected = np.full(len(X), 3)
    equation = export_numpy.sympy2numpy(expr, [a, b])
    for _ in range(3):
        np.testing.assert_allclose(equation(X), expected, rtol=2e-7, atol=2e-7)
        np.testing.assert_allclose(
            equation(pd.DataFrame(X[:, ::-1], columns=["b", "a"])),
            expected,
            rtol=2e-7,
            atol=2e-7,
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "exponent", [sympy.Rational(1, 2), sympy.Integer(-1), sympy.Integer(2)]
)
def test_guarded_power_matches_independent_domain_oracle(dtype, exponent):
    X = np.array([[-2], [0], [0.2], [4], [np.inf], [np.nan]], dtype=dtype)
    x = sympy.Symbol("x")
    equation = export_numpy.sympy2numpy(x**exponent, [x], guarded_power=True)
    values = X[:, 0]
    power = float(exponent)
    with np.errstate(all="ignore"):
        expected = np.power(values, power)
    valid = np.isfinite(values) & np.isfinite(expected)
    valid &= ((power == np.floor(power)) | (values >= 0)) & ~(
        (values == 0) & (power < 0)
    )
    expected = np.where(valid, expected, np.nan)
    for _ in range(3):
        np.testing.assert_allclose(
            equation(X), expected, rtol=2e-7, atol=2e-7, equal_nan=True
        )


def test_repeated_prediction_compiles_once_per_equation():
    a, b = sympy.symbols("a b")
    equation = export_numpy.sympy2numpy(sympy.sin(a) + b, [a, b])
    with patch.object(
        export_numpy, "lambdify", wraps=export_numpy.lambdify
    ) as compile_equation:
        for _ in range(5):
            equation(np.ones((3, 2)))
        assert compile_equation.call_count == 1


def test_changed_expression_symbol_order_and_guard_invalidate_cache():
    a, b = sympy.symbols("a b")
    equation = export_numpy.sympy2numpy(a + 2 * b, [a, b])
    X = np.array([[2.0, 5.0]])
    with patch.object(
        export_numpy, "lambdify", wraps=export_numpy.lambdify
    ) as compile_equation:
        np.testing.assert_array_equal(equation(X), [12])
        equation._sympy = a - b
        np.testing.assert_array_equal(equation(X), [-3])
        equation._sympy_symbols[:] = [b, a]
        np.testing.assert_array_equal(equation(X), [3])
        equation._guarded_power = True
        np.testing.assert_array_equal(equation(X), [3])
        assert compile_equation.call_count == 4


@pytest.mark.parametrize(
    "roundtrip", [copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj))]
)
@pytest.mark.parametrize("guarded", [False, True])
def test_compiled_equations_remain_serializable(roundtrip, guarded):
    x = sympy.Symbol("x")
    equation = export_numpy.sympy2numpy(x**2 + 1, [x], guarded_power=guarded)
    X = np.array([[0.2], [2]])
    expected = X[:, 0] ** 2 + 1
    np.testing.assert_array_equal(equation(X), expected)
    restored = roundtrip(equation)
    with patch.object(
        export_numpy, "lambdify", wraps=export_numpy.lambdify
    ) as compile_equation:
        for _ in range(2):
            np.testing.assert_array_equal(restored(X), expected)
        assert compile_equation.call_count == 1


def test_legacy_equation_without_guard_or_cache_remains_usable():
    x = sympy.Symbol("x")
    equation = export_numpy.CallableEquation.__new__(export_numpy.CallableEquation)
    equation.__dict__.update(_sympy=x + 1, _sympy_symbols=[x], _selection=None)
    restored = pickle.loads(pickle.dumps(equation))
    np.testing.assert_array_equal(restored(np.array([[1], [2]])), [2, 3])


def test_refresh_rebuilds_compiled_predictions_after_mapping_change(tmp_path):
    pd.DataFrame({"Complexity": [2], "Loss": [0.1], "Equation": ["custom(x0)"]}).to_csv(
        tmp_path / "hall_of_fame.csv",
        index=False,
    )
    model = MySRRegressor.from_file(
        run_directory=tmp_path,
        binary_operators=["+"],
        n_features_in=1,
        extra_sympy_mappings={"custom": lambda x: x + 1},
    )
    X = np.array([[2.0], [4.0]])
    np.testing.assert_array_equal(model.predict(X), [3, 5])
    model.set_params(extra_sympy_mappings={"custom": lambda x: 2 * x})
    np.testing.assert_array_equal(model.predict(X), [3, 5])
    model.refresh()
    with patch.object(
        export_numpy, "lambdify", wraps=export_numpy.lambdify
    ) as compile_equation:
        np.testing.assert_array_equal(model.predict(X), [4, 8])
        np.testing.assert_array_equal(model.predict(X), [4, 8])
        assert compile_equation.call_count == 1
