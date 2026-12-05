import numpy as np
import pytest
import sympy
from sklearn.base import clone

from mysr import MySRRegressor
from mysr.exponent_policy import build_exponent_policy, exact_exponent_export


@pytest.mark.parametrize(
    "mode,count", [("integer", 9), ("fractional", 168), ("rational", 177)]
)
@pytest.mark.parametrize("precision", [32, 64])
def test_exact_domains(mode, count, precision):
    policy = build_exponent_policy(
        mode, None, None, operators={2: ["^"]}, precision=precision
    )
    assert len(policy.candidates) == count
    assert (policy.fraction(2.0) is not None) == (mode != "fractional")
    assert (policy.fraction(1 / 3) is not None) == (mode != "integer")
    assert policy.fraction(2.037) is None
    assert policy.fraction(float("nan")) is None
    model = MySRRegressor(
        binary_operators=["^"], exponent_mode=mode, precision=precision
    )
    assert clone(model)._validate_exponent_policy() == policy
    assert model.get_params()["exponent_mode"] == mode


@pytest.mark.parametrize(
    "overrides",
    [
        {"mode": "unknown"},
        {"mode": "rational", "operators": {2: ["+"]}},
        {"bounds": (1, -1)},
        {"bounds": (0, np.inf)},
        {"bounds": (True, 2)},
        {"max_denominator": 1.5},
        {"max_denominator": True},
        {"max_denominator": 257},
        {"mode": "fractional", "max_denominator": 1},
        {"mode": "integer", "max_denominator": 2},
        {"mode": None, "bounds": (-1, 1)},
        {"precision": 16},
    ],
)
def test_invalid_policy(overrides):
    args = {
        "mode": "rational",
        "bounds": None,
        "max_denominator": None,
        "operators": {2: ["^"]},
    }
    args.update(overrides)
    with pytest.raises(ValueError):
        build_exponent_policy(**args)


def test_warm_start_rejects_policy_change_before_state_reset():
    model = MySRRegressor(
        binary_operators=["^"], exponent_mode="integer", warm_start=True
    )
    model._fitted_exponent_policy_ = model._validate_exponent_policy()
    model.julia_state_stream_ = b"preserve-state"
    model.equations_ = "preserve-results"
    model.set_params(exponent_mode="fractional")
    with pytest.raises(ValueError, match="warm-start"):
        model.fit(np.arange(4).reshape(-1, 1), np.arange(4))
    assert model.julia_state_stream_ == b"preserve-state"
    assert model.equations_ == "preserve-results"


def test_fraction_export_preserves_coefficients_and_nested_powers():
    policy = build_exponent_policy(
        "rational", None, None, operators={2: ["^"]}, precision=64
    )
    x = sympy.Symbol("x")
    coefficient = sympy.Float(1 / 3)
    expr = sympy.Mul(
        coefficient, sympy.Pow(x, sympy.Float(1 / 3), evaluate=False), evaluate=False
    )
    exported = exact_exponent_export(expr, policy)
    assert exported.args[0] == coefficient
    assert isinstance(exported.args[0], sympy.Float)
    assert exported.args[1].exp == sympy.Rational(1, 3)
    nested = sympy.Pow(
        sympy.Pow(x, sympy.Float(0.5), evaluate=False), sympy.Float(0.5), evaluate=False
    )
    exported = exact_exponent_export(nested, policy)
    assert exported.exp == sympy.Rational(1, 2)
    assert exported.base.exp == sympy.Rational(1, 2)


@pytest.mark.parametrize("precision", [32, 64])
def test_numpy_torch_jax_export_domains_and_frozen_exponents(precision):
    jax = pytest.importorskip("jax", reason="JAX export is an optional dependency")
    import pandas as pd
    import torch

    from mysr.export import add_export_formats

    jax.config.update("jax_enable_x64", True)
    policy = build_exponent_policy(
        "rational", None, None, operators={2: ["^"]}, precision=precision
    )
    # The reciprocal of an undefined intermediate power must stay undefined.
    equations = pd.DataFrame({"equation": ["1.7*x0^(1/3)+0.4", "1/(x0^(-1))"]})
    exports = add_export_formats(
        equations,
        feature_names_in=["x0"],
        exponent_policy=policy,
        output_jax_format=True,
        output_torch_format=True,
    )
    dtype = np.float64 if precision == 64 else np.float32
    X = np.array([-8, -1, 0, 0.25, 1, 8], dtype=dtype).reshape(-1, 1)
    tolerances = (
        {"rtol": 1e-8, "atol": 1e-10}
        if precision == 64
        else {"rtol": 1e-4, "atol": 1e-5}
    )
    for row, expected_invalid in zip(
        exports.itertuples(),
        (
            [True, True, False, False, False, False],
            [False, False, True, False, False, False],
        ),
    ):
        numpy_result = row.lambda_format(X)
        module = row.torch_format
        torch_result = module(torch.from_numpy(X)).detach().numpy()
        jax_result = np.asarray(
            row.jax_format["callable"](X, row.jax_format["parameters"])
        )
        for result in (numpy_result, torch_result, jax_result):
            assert (~np.isfinite(result)).tolist() == expected_invalid
            np.testing.assert_allclose(
                result, numpy_result, equal_nan=True, **tolerances
            )
    assert len(list(exports.iloc[0].torch_format.parameters())) == 2
    assert len(exports.iloc[0].jax_format["parameters"]) == 2
    x = X[3:, 0]
    np.testing.assert_allclose(
        exports.iloc[0].lambda_format(X)[3:], 1.7 * x ** (1 / 3) + 0.4, **tolerances
    )


def test_afe_uses_shared_power_domain():
    from mysr.feat_engine import FEATLikeFeatureEngineer
    from mysr.feature_engineering import FeatureNode, SurrogateFeatureEngineer

    policy = build_exponent_policy("integer", None, None, operators={2: ["^"]})
    for engineer_type in (SurrogateFeatureEngineer, FEATLikeFeatureEngineer):
        engineer = engineer_type(exponent_policy=policy)
        assert engineer._dimension_check(FeatureNode.power(FeatureNode.variable(0), 2))[
            0
        ]
        assert engineer._dimension_check(
            FeatureNode.power(FeatureNode.variable(0), 0.5)
        ) == (False, "exponent_policy")


def test_pow_alias_and_precision_collision():
    assert MySRRegressor(
        binary_operators=["pow"], exponent_mode="integer"
    )._validate_exponent_policy()
    args = {
        "mode": "rational",
        "bounds": (999999, 999999.02),
        "max_denominator": 256,
        "operators": {2: ["^"]},
    }
    with pytest.raises(ValueError, match="precision"):
        build_exponent_policy(**args, precision=32)
    assert build_exponent_policy(**args, precision=64)


@pytest.mark.parametrize("precision", [32, 64])
def test_export_matches_julia_pointwise(precision):
    import pandas as pd

    from mysr.export import add_export_formats
    from mysr.julia_import import jl

    evaluate = jl.seval("""
    function(source, values, precision)
        SR = MySRCore.SymbolicRegression
        T = precision == 32 ? Float32 : Float64
        options = SR.Options(binary_operators=[+, *, /, ^], exponent_mode=:rational)
        syntax = SR.CoreModule.ExponentPolicyModule.normalize_exponent_input(source, options, T)
        ex = SR.parse_expression(syntax; operators=options.operators,
            variable_names=["x0"], node_type=SR.Node{T,2})
        return [begin
            prediction, valid = SR.eval_tree_array(ex, reshape(T[x], 1, 1), options)
            valid ? Float64(only(prediction)) : NaN
        end for x in values]
    end
    """)
    equations = ["1.7*x0^(1/3)+0.4", "1/(x0^(-1))", "x0^0", "x0^(-2)"]
    policy = build_exponent_policy(
        "rational", None, None, operators={2: ["^"]}, precision=precision
    )
    exports = add_export_formats(
        pd.DataFrame({"equation": equations}),
        feature_names_in=["x0"],
        exponent_policy=policy,
    )
    X = np.array(
        [-8, -1, 0, 0.25, 1, 8], dtype=np.float32 if precision == 32 else np.float64
    ).reshape(-1, 1)
    for i, source in enumerate(equations):
        expected = np.asarray(evaluate(source, X[:, 0].tolist(), precision))
        actual = exports.iloc[i].lambda_format(X)
        assert np.array_equal(np.isfinite(actual), np.isfinite(expected))
        np.testing.assert_allclose(
            actual,
            expected,
            equal_nan=True,
            rtol=1e-5 if precision == 32 else 1e-10,
            atol=1e-7 if precision == 32 else 1e-12,
        )
