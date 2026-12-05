import json

import numpy as np
import pytest

from mysr.profile_directional_guesses import _calc
from mysr.profile_nonlinear_rational_guesses import plan_profile_nonlinear_rational_guesses


@pytest.mark.parametrize("family", ["ratio","outside","inverse","product_direction"])
def test_nonlinear_rational_heldout_guesses(family):
    def truth(x):
        a,b,c=x.T
        if family=="ratio":
            return (.6+.35*b*c+1.4*np.tanh(1.24*a-.62*c+.2))/(1+.28*b)
        if family=="outside":
            return .23+.9*np.sin(1.45*a+.35*b)+(.7+.4*b*b)/(1+.35*c)
        if family=="inverse":
            return (1+.21*c)/(1.7+.45*np.exp(.8*a-.6*b))
        return (.7+.25*c+1.3*np.sin(1.64*a*b))/(1+.32*c)
    names=list("abc")
    x=np.random.default_rng(961).uniform(-1.2,1.2,(384,3))
    guesses,report=plan_profile_nonlinear_rational_guesses(
        x,truth(x),names,groups={"joint":{"features":["a","b"]},"other":{"features":["c"]}},
        unary_operators=["exp","tanh","sin","cos"],binary_operators=["+","*","/"],grouped=True)
    assert report["nonlinear_ratio_fits"]>0 and 0<len(guesses)<=6
    fresh=np.random.default_rng(935).uniform(-1.2,1.2,(200,3))
    assert min(max(abs(_calc(g,fresh,names)-truth(fresh))) for g in guesses)<2e-6
    assert all(r["complexity"]<=38 and r["depth"]<=13 for r in report["selected"])
    json.dumps(report,allow_nan=False)
