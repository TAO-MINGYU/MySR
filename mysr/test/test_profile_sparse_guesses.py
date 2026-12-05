import json

import numpy as np
import pytest

from mysr.profile_sparse_guesses import _limits, plan_profile_sparse_guesses


def settings(grouped):
    return dict(groups={"first": {"features": ["a","b"]}, "second": {"features": ["c","d"]}},
                unary_operators=["sin","cos","exp","tanh"], binary_operators=["+","-","*","/"],
                grouped=grouped, max_guesses=6)


@pytest.mark.parametrize("family", ["polynomial", "rational", "tanh_rational", "exp", "sine"])
def test_heldout_recovery_and_legal_size(family):
    rng = np.random.default_rng(1221)
    x = rng.uniform(-1, 1, (480,4))
    def truth(x):
        a,b,c,d = x.T
        if family == "polynomial":
            return .3 + 1.1*a*b - 2.7*c*d + .7*a*a*c + .8*d
        if family == "exp":
            return np.exp(.23 + .4*a - 1.13*c + .2*b*d)
        if family == "sine":
            return 1.2 + 1.7*np.sin(2.43*a) + .3*b
        rational = (1.7 + .41*a - .7*c*d) / (1 + .15*b*d)
        return np.tanh(rational) if family == "tanh_rational" else rational
    guesses, report = plan_profile_sparse_guesses(x, truth(x), ["a","b","c","d"], **settings(True))
    assert len(guesses) <= 6 and report["selected"][0]["cv_relative_mse"] < 1e-12
    heldout = rng.uniform(-1, 1, (200,4))
    env = dict(zip(["a","b","c","d"], heldout.T))
    env.update(sin=np.sin, cos=np.cos, exp=np.exp, tanh=np.tanh)
    assert np.max(abs(eval(guesses[0], {"__builtins__":{}}, env) - truth(heldout))) < 1e-6
    for r in report["selected"]:
        assert 0 < r["complexity"] <= 38 and 0 < r["depth"] <= 13
    json.dumps(report, allow_nan=False)


def test_modes_match_budget_and_enforce_nesting():
    x = np.random.default_rng(7).normal(size=(140,4))
    y = x[:,0] + x[:,2]**2
    reports = [plan_profile_sparse_guesses(x,y,list("abcd"),**settings(mode))[1] for mode in (True,False)]
    assert all(reports[0][k] == reports[1][k] for k in (
        "primitive_sha256", "supports_scored", "refined_supports"))
    assert _limits("sin(a + cos(b))", {"sin","cos"}, {"+"})[0] > 38
