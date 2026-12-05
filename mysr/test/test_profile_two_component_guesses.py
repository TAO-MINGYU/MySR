import json

import numpy as np
import pytest

from mysr.profile_directional_guesses import _calc
from mysr.profile_two_component_guesses import plan_profile_two_component_guesses


@pytest.mark.parametrize("link",["identity","exp","tanh"])
def test_weak_nonlinear_residual_recovered_on_fresh_coordinates(link):
    def truth(x):
        a,b,c=x.T
        y=.23+1.2*np.sin(1.51*a+.17)+.19*np.tanh(1.37*b-.32)+.1*c
        return y if link=="identity" else getattr(np,link)(y)
    names=list("abc")
    x=np.random.default_rng(123).uniform(-1.5,1.5,(384,3))
    guesses,report=plan_profile_two_component_guesses(
        x,truth(x),names,groups={"strong":{"features":["a"],"operators":["sin"]},
                                 "weak":{"features":["b"],"operators":["tanh"]}},
        unary_operators=["sin","cos","exp","tanh"],binary_operators=["+","*","/"],grouped=True)
    assert report["pair_fits"]>0 and 0<len(guesses)<=6
    fresh=np.random.default_rng(878).uniform(-1.5,1.5,(180,3))
    assert min(max(abs(_calc(g,fresh,names)-truth(fresh))) for g in guesses)<2e-6
    assert any(r["family"].endswith("two_component") for r in report["selected"])
    assert all(r["complexity"]<=38 and r["depth"]<=13 for r in report["selected"])
    json.dumps(report,allow_nan=False)
