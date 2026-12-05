import numpy as np
import pytest

from mysr.profile_directional_guesses import _calc, _integer_ratio, plan_profile_directional_guesses


@pytest.mark.parametrize("op,link", [("sin","identity"),("tanh","identity"),("exp","identity"),("sin","exp")])
def test_free_direction_and_additive_background_generalize(op,link):
    x = np.random.default_rng(188).uniform(-1.2,1.2,(384,4))
    def truth(x):
        a,b,c,d=x.T
        z = .45 + .3*c*d + 1.2*getattr(np,op)(1.34*a - .73*b + .27)
        return np.exp(z) if link=="exp" else z
    names = list("abcd")
    guesses, report = plan_profile_directional_guesses(
        x,truth(x),names,groups={"signal":{"features":["a","b"]},"background":{"features":["c","d"]}},
        unary_operators=["sin","cos","tanh","exp"],binary_operators=["+","*","/"],grouped=True)
    assert report["directional_fits"] > 0 and len(guesses) <= 6
    fresh = np.random.default_rng(21).uniform(-1.2,1.2,(220,4))
    assert min(np.max(abs(_calc(g,fresh,names)-truth(fresh))) for g in guesses)<1e-6
    assert all(r["complexity"]<=38 and r["depth"]<=13 for r in report["selected"])


def test_joint_integer_normalization_preserves_function_and_small_coefficients():
    text = "((0.5 + (0.75 * a)) / (1.0 + (0.25 * b)))"
    variant = _integer_ratio(text)
    x = np.random.default_rng(8).normal(size=(80,2))
    assert ".0" not in variant
    np.testing.assert_allclose(_calc(text,x,["a","b"]),_calc(variant,x,["a","b"]))
