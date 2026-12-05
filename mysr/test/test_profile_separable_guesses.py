import json

import numpy as np
import pytest

from mysr.profile_directional_guesses import _calc
from mysr.profile_separable_guesses import plan_profile_separable_guesses


@pytest.mark.parametrize("family", ["linear_sin", "gaussian", "envelope"])
def test_separable_component_generalizes_with_native_guesses(family):
    names=list("abc")
    def target(x):
        a,b,c=x.T
        if family=="linear_sin":
            return .6 + .2*b*c + (.4+.7*c)*np.sin(1.5*a+.8*b+.31)
        if family=="gaussian":
            return .2 + .4*b + (.6+.7*c)*np.exp(-(1.25*a+.35*b-.12)**2)
        return .35 + 1.25*np.exp(-(.8*a)**2)*np.sin(1.6*b+.2)
    x=np.random.default_rng(97).uniform(-1.3,1.3,(460,3))
    guesses,report=plan_profile_separable_guesses(
        x,target(x),names,groups={"carrier":{"features":["a","b"]},"amplitude":{"features":["c"]}},
        unary_operators=["sin","cos","tanh","exp"],binary_operators=["+","*","/"],grouped=True)
    assert 0<len(guesses)<=6 and report["separable_fits"]>0
    fresh=np.random.default_rng(55).uniform(-1.3,1.3,(160,3))
    assert min(np.max(abs(_calc(g,fresh,names)-target(fresh))) for g in guesses)<2e-6
    assert all(r["complexity"]<=38 and r["depth"]<=13 for r in report["selected"])
    json.dumps(report,allow_nan=False)


def test_preserves_exact_existing_candidate_without_new_fits():
    x=np.random.default_rng(19).uniform(-1,1,(160,2))
    y=1.1*x[:,0] + .7*x[:,0]*x[:,1]
    opts=dict(groups={},unary_operators=["exp"],binary_operators=["+","*","/"],grouped=False)
    guesses,report=plan_profile_separable_guesses(x,y,["a","b"],**opts)
    assert report["separable_fits"]==0 and guesses
    assert report["selected"][0]["cv_relative_mse"]<1e-12
