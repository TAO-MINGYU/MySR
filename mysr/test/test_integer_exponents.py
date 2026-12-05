from fractions import Fraction

import pytest
from sklearn.base import clone

from mysr import MySRRegressor
from mysr.exponent_policy import build_exponent_policy


@pytest.mark.parametrize("precision", [32, 64])
@pytest.mark.parametrize(
    "bounds,expected",
    [
        (None, range(-4, 5)),
        ((-3, -1), range(-3, 0)),
        ((1, 3), range(1, 4)),
        ((-2.8, 3.2), range(-2, 4)),
        ((0, 0), [0]),
    ],
)
def test_signed_integer_domain_and_clone(precision, bounds, expected):
    model = MySRRegressor(
        binary_operators=["^"],
        exponent_mode="integer",
        exponent_range=bounds,
        precision=precision,
    )
    policy = model._validate_exponent_policy()
    assert policy.mode == "integer"
    assert policy.max_denominator == 1
    assert policy.candidates == tuple(Fraction(value) for value in expected)
    assert policy == build_exponent_policy(
        "integer", bounds, None, operators={2: ["^"]}, precision=precision
    )
    assert policy.fraction(-1.5) is None
    assert policy.fraction(0.5) is None
    assert clone(model)._validate_exponent_policy() == policy
    assert clone(model).get_params()["exponent_mode"] == "integer"


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"bounds": (0.1, 0.9)}, "no legal candidates"),
        ({"max_denominator": 2}, "Integer exponents"),
        ({"operators": {2: ["+"]}}, "built-in binary"),
    ],
)
def test_integer_validation(overrides, match):
    args = {
        "mode": "integer",
        "bounds": None,
        "max_denominator": None,
        "operators": {2: ["^"]},
    }
    args.update(overrides)
    with pytest.raises(ValueError, match=match):
        build_exponent_policy(**args)


@pytest.mark.parametrize("mode", ["integral", "intergral"])
def test_extra_names_are_rejected(mode):
    with pytest.raises(ValueError, match="exponent_mode"):
        MySRRegressor(
            binary_operators=["^"], exponent_mode=mode
        )._validate_exponent_policy()
