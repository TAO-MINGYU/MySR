import numpy as np
import pytest

from mysr.profile_directional_guesses import _calc
from mysr.profile_partial_rational_guesses import _verified, plan_profile_partial_rational_guesses
from mysr.profile_verified_guesses import plan_profile_verified_guesses


@pytest.mark.parametrize("family", ["quadratic_denominator", "nonlinear_background", "outer_link"])
def test_background_and_fraction_recover_on_independent_rows(family):
    def truth(x):
        a, b, c, d = x.T
        if family == "quadratic_denominator":
            return .3*b*c + (.1 + .4*d*d)/(1 + .55*a*a + .22*b*b)
        if family == "nonlinear_background":
            return .32*b*c + .71*np.sin(d) + (1.42 - .45*c)/(1 + .87*a*a)
        return np.tanh(.2*b*c + (.6 + .14*d)/(1 + .81*a*a))

    rng = np.random.default_rng(9752)
    train = rng.uniform(-1.7, 1.7, (460, 4))
    independent = rng.uniform(-1.9, 1.9, (1024, 4))
    names = list("abcd")
    stats = dict(denominator_screens=0, partial_ratio_fits=0)
    item = _verified(train, truth(train), names, {"tanh", "sin", "cos", "exp"},
                     {"+", "*", "-", "/"}, 38, 13, stats)
    assert item is not None and stats["partial_ratio_fits"] >= 3
    assert item["complexity"] <= 38 and item["depth"] <= 13
    assert np.max(abs(_calc(item["equation"], independent, names)-truth(independent))) < 2e-8


def test_train_noise_retains_the_old_exploration_and_verified_short_forms_keep_order():
    rng = np.random.default_rng(71)
    x = rng.uniform(-1, 1, (180, 3))
    args = dict(groups={}, unary_operators=[], binary_operators=["+", "*", "/"],
                grouped=True)
    for y, verified in ((rng.normal(size=len(x)), False), (x[:, 0]*x[:, 1], True)):
        expected, previous = plan_profile_verified_guesses(x, y, list("abc"), **args)
        actual, report = plan_profile_partial_rational_guesses(x, y, list("abc"), **args)
        assert bool(previous["verified_count"]) == verified
        assert actual == expected
        assert report["verified_partial_ratios"] == 0
        if verified:
            assert report["denominator_screens"] == 0
