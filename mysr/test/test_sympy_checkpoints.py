"""Check arithmetic order and checkpoint compatibility without searching."""

import copy
from concurrent.futures import ThreadPoolExecutor
import pickle

import numpy as np
import pandas as pd
import pytest
import sympy as sp
from sympy.core.parameters import global_parameters

from mysr import MySRRegressor
from mysr._sympy_pickle import _preserve_expression
from mysr.export_numpy import CallableEquation


EXPRESSIONS = [
    "x", "1.125", "x+0.43", "(x+1.0e16)-1.0e16",
    "(x-1.0e16)+1.0e16", "(x+1.0e-170)*1.0e170",
    "(x+1.0e170)*1.0e-170", "(x+0.37)*1.41", "sin(x+x)",
    "sin((x+0.17)*1.33)+0.25", "(cos(x)+0.21)*1.77",
    "exp((x+0.2)*0.3)", "log(z+x*x)", "sqrt(x)", "x**(-1)",
    "x**(1/3)", "x**(3/2)", "Abs(x)*z",
    "Piecewise(((x+.37)*1.41,x>0),(x+x,True))",
    "Max(x+0.37,z*.7)", "Min(x*x,z+.2)", "atan2(x,z)",
    "tanh((x+.31)*1.73)", "((x+.5)**2+(z+.2)**2)*.3",
]


def _fingerprint(value):
    if not isinstance(value, sp.Basic) or not value.args:
        return type(value), sp.srepr(value)
    return type(value), tuple(_fingerprint(v) for v in value.args)


def _assert_bits(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("expression", EXPRESSIONS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("protocol", [4, 5])
@pytest.mark.parametrize("compiled", [False, True])
def test_expression_checkpoint_retains_order_and_prediction_bits(
    expression, dtype, protocol, compiled
):
    x, z = sp.Symbol("x", real=True), sp.Symbol("z", positive=True)
    expr = sp.sympify(expression, locals={"x": x, "z": z}, evaluate=False)
    X = np.column_stack([
        np.linspace(-2, 2, 41, dtype=dtype),
        np.linspace(.2, 2.2, 41, dtype=dtype),
    ])
    before = X.copy()
    equation = CallableEquation(expr, [x, z], guarded_power=True)
    if compiled:
        with np.errstate(all="ignore"):
            equation(X)
    evaluation_policy = global_parameters.evaluate
    restored = pickle.loads(pickle.dumps(equation, protocol=protocol))
    assert not hasattr(restored, "_lambda_cache")
    assert _fingerprint(restored._sympy) == _fingerprint(expr)
    with np.errstate(all="ignore"):
        _assert_bits(restored(X), equation(X))
    _assert_bits(before, X)
    assert global_parameters.evaluate is evaluation_policy
    deep = copy.deepcopy(equation)
    assert _fingerprint(deep._sympy) == _fingerprint(expr)


def test_cancellation_keeps_the_original_two_step_numeric_result():
    x = sp.Symbol("x")
    expr = sp.sympify("(x+1.0e16)-1.0e16", locals={"x": x}, evaluate=False)
    X = np.array([[-3.0], [-1.0], [.25], [0.0], [2.0], [3.0]])
    expected = np.subtract(np.add(X[:, 0], 1e16), 1e16)
    original = CallableEquation(expr, [x])
    restored = pickle.loads(pickle.dumps(original))
    _assert_bits(original(X), expected)
    _assert_bits(restored(X), expected)
    assert not np.array_equal(expected, X[:, 0])


@pytest.mark.parametrize("expression", ["x*1.0", "x**0.5"])
def test_nonfinite_payloads_and_signed_zero_keep_prediction_bits(expression):
    x = sp.Symbol("x")
    X = np.array([
        0x8000000000000000, 0, 0x7FF8000000000042,
        0xFFF8000000000043, 0x7FF0000000000000,
    ], dtype=np.uint64).view(np.float64).reshape(-1, 1)
    equation = CallableEquation(
        sp.sympify(expression, locals={"x": x}, evaluate=False),
        [x], guarded_power=True,
    )
    with np.errstate(all="ignore"):
        expected = equation(X)
        _assert_bits(pickle.loads(pickle.dumps(equation))(X), expected)


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["min", "max"])
def test_minmax_namespace_matches_independent_oracle(guarded, dtype, kind):
    x, z = sp.symbols("x z")
    X = np.array([[-2, .2], [0, .7], [.5, 1.3], [2, 2.2]], dtype=dtype)
    if kind == "min":
        expr = sp.sympify("Min(x*x,z+.2)", locals={"x": x, "z": z}, evaluate=False)
        expected = np.minimum(X[:, 0]*X[:, 0], X[:, 1]+.2)
    else:
        expr = sp.sympify("Max(x+.37,z*.7)", locals={"x": x, "z": z}, evaluate=False)
        expected = np.maximum(X[:, 0]+.37, X[:, 1]*.7)
    equation = CallableEquation(expr, [x, z], guarded_power=guarded)
    np.testing.assert_allclose(equation(X), expected, rtol=2e-6, atol=1e-7)
    _assert_bits(pickle.loads(pickle.dumps(equation))(X), equation(X))


class _TaggedExpression(sp.Expr):
    def __new__(cls, argument, tag):
        result = sp.Expr.__new__(cls, argument)
        result.tag = tag
        return result

    def __getnewargs__(self):
        return self.args[0], self.tag


class _UnpicklableExpression(sp.Expr):
    def __reduce_ex__(self, protocol):
        raise RuntimeError("intentional custom reducer failure")


def test_custom_reducer_state_and_symbol_assumptions_are_retained():
    x = sp.Symbol("x", positive=True)
    held = sp.Add(x, x, evaluate=False)
    tagged = _TaggedExpression(held, "outside_args")
    restored = pickle.loads(pickle.dumps(_preserve_expression(tagged)))
    assert restored.tag == "outside_args"
    assert _fingerprint(restored.args[0]) == _fingerprint(held)
    assert restored.args[0].args[0].is_positive is True


def test_custom_serialization_failure_leaves_evaluation_policy_unchanged():
    policy = global_parameters.evaluate
    with pytest.raises(RuntimeError, match="intentional custom reducer failure"):
        _preserve_expression(_UnpicklableExpression(sp.Symbol("x")))
    assert global_parameters.evaluate is policy


def test_an_existing_unevaluated_context_is_retained():
    x = sp.Symbol("x")
    with sp.evaluate(False):
        held = sp.Add(x, x, evaluate=False)
        restored = pickle.loads(pickle.dumps(_preserve_expression(held)))
        assert global_parameters.evaluate is False
        assert _fingerprint(restored) == _fingerprint(held)
    assert global_parameters.evaluate is True


def test_concurrent_restoration_does_not_change_default_evaluation():
    x = sp.Symbol("x")

    def roundtrip(_):
        held = sp.Add(x, x, evaluate=False)
        restored = pickle.loads(pickle.dumps(_preserve_expression(held)))
        assert _fingerprint(restored) == _fingerprint(held)
        assert global_parameters.evaluate is True
        assert x+x == 2*x

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(roundtrip, range(64)))


@pytest.mark.parametrize("protocol", [4, 5])
@pytest.mark.parametrize("outputs", [1, 2])
def test_model_exports_and_predictions_survive_checkpoint(tmp_path, protocol, outputs):
    pd.DataFrame({
        "Complexity": [9], "Loss": [.25],
        "Equation": ["(sin(x0+x0)+0.371)*1.517"],
    }).to_csv(tmp_path / "hall_of_fame.csv", index=False)
    model = MySRRegressor.from_file(
        run_directory=tmp_path, n_features_in=1,
        binary_operators=["+", "*"], unary_operators=["sin"], precision=64,
    )
    if outputs == 2:
        model.equations_ = [model.equations_.copy(), model.equations_.copy()]
        model.nout_ = 2
    index = 0 if outputs == 1 else [0, 0]
    X = np.linspace(-2, 2, 41).reshape(-1, 1)
    expected = model.predict(X, index=index)
    frames = [model.equations_] if outputs == 1 else model.equations_
    trees = [_fingerprint(frame.loc[0, "sympy_format"]) for frame in frames]
    payload = pickle.dumps(model, protocol=protocol)
    restored = pickle.loads(payload)
    _assert_bits(restored.predict(X, index=index), expected)
    loaded_frames = [restored.equations_] if outputs == 1 else restored.equations_
    assert [_fingerprint(frame.loc[0, "sympy_format"]) for frame in loaded_frames] == trees
    assert [_fingerprint(frame.loc[0, "sympy_format"]) for frame in frames] == trees
    deep = copy.deepcopy(model)
    deep_frames = [deep.equations_] if outputs == 1 else deep.equations_
    assert all(isinstance(v, sp.Basic) for frame in deep_frames for v in frame["sympy_format"])
    assert [_fingerprint(frame.loc[0, "sympy_format"]) for frame in deep_frames] == trees
    _assert_bits(deep.predict(X, index=index), expected)


def test_custom_mapping_checkpoint_keeps_its_already_exported_expression(tmp_path):
    pd.DataFrame({"Complexity": [5], "Loss": [.1], "Equation": ["custom(x0)"]}).to_csv(
        tmp_path / "hall_of_fame.csv", index=False,
    )
    model = MySRRegressor.from_file(
        run_directory=tmp_path, n_features_in=1, binary_operators=["+", "*"],
        extra_sympy_mappings={
            "custom": lambda x: sp.Mul(
                sp.Add(x, sp.Float(.37), evaluate=False), sp.Float(1.517), evaluate=False,
            ),
        },
    )
    X = np.linspace(-2, 2, 41).reshape(-1, 1)
    expected = model.predict(X, index=0)
    with pytest.warns(UserWarning, match="extra_sympy_mappings.*cannot be pickled"):
        restored = pickle.loads(pickle.dumps(model))
    assert restored.extra_sympy_mappings is None
    _assert_bits(restored.predict(X, index=0), expected)


def test_non_expression_metadata_is_not_interpreted():
    for value in (None, 3.0, "metadata", {"source": "legacy"}):
        assert _preserve_expression(value) is value
