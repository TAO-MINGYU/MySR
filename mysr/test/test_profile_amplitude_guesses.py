import json

import numpy as np
import pytest

from mysr.profile_amplitude_guesses import plan_profile_amplitude_guesses
from mysr.profile_directional_guesses import _calc


@pytest.mark.parametrize("kind,grouped",[("gaussian",True),("reciprocal",False)])
def test_free_multiple_amplitudes_recover_on_fresh_coordinates(kind,grouped):
    def truth(x):
        a,b,c=x.T
        v=1.34*a-.24
        gate=np.exp(-v*v) if kind=="gaussian" else 1/(1+v*v)
        return .34+.2*b+(1.2+.7*b-.6*c)*gate
    x=np.random.default_rng(714).uniform(-1.5,1.5,(420,3))
    names=list("abc")
    guesses,report=plan_profile_amplitude_guesses(
        x,truth(x),names,groups={"gate":{"features":["a"]},"amplitude":{"features":["b","c"]}},
        unary_operators=["exp"],binary_operators=["+","*","/"],grouped=grouped)
    fresh=np.random.default_rng(606).uniform(-1.5,1.5,(160,3))
    assert len(guesses)<=6 and any(max(abs(_calc(g,fresh,names)-truth(fresh)))<1e-6 for g in guesses)
    if kind=="gaussian":
        assert report["verified_amplitudes"]>0
    assert all(r["complexity"]<=38 and r["depth"]<=13 for r in report["selected"])
    json.dumps(report,allow_nan=False)


def test_old_verified_candidates_keep_exact_order():
    from mysr.profile_verified_guesses import plan_profile_verified_guesses
    x=np.random.default_rng(41).uniform(-1.,1.,(100,2))
    y=.2+x[:,0]*x[:,1]
    args=dict(groups={},unary_operators=["exp"],binary_operators=["+","*","/"],grouped=False)
    expected,original=plan_profile_verified_guesses(x,y,["a","b"],**args)
    actual,report=plan_profile_amplitude_guesses(x,y,["a","b"],**args)
    assert original["verified_count"]>0 and actual==expected
    assert report["amplitude_fits"]==0
