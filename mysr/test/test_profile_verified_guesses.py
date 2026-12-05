import numpy as np

from mysr import profile_verified_guesses as V
from mysr.profile_seed_guesses import plan_profile_guesses


def test_rank_one_with_residual_linear_term_is_equivalent_and_indefinite_form_is_retained():
    x=np.random.default_rng(713).normal(size=(120,3))
    text="tanh(1.4 + a*a + 4*a*b + 4*b*b - 2*a - 4*b + 0.5*c)"
    result=V._compact(text)
    assert result and "tanh" in result
    np.testing.assert_allclose(V._calc(text,x,list("abc")),V._calc(result,x,list("abc")),rtol=1e-12,atol=1e-12)
    assert V._compact("a*a + b*b") is None


def test_weak_advanced_queue_preserves_simple_workflow_order(monkeypatch):
    x=np.random.default_rng(221).normal(size=(200,3))
    y=x[:,0]+x[:,1]+np.random.default_rng(719).normal(size=len(x))
    args=dict(groups={"left":{"features":["a"]},"right":{"features":["b","c"]}},
              unary_operators=["tanh"],binary_operators=["+","*","/"],grouped=True)
    monkeypatch.setattr(V,"plan_profile_nonlinear_rational_guesses",lambda *a,**k:
                        (["a"],{"selected":[dict(equation="a",cv_relative_mse=1e-6)]}))
    expected,_=plan_profile_guesses(x,y,list("abc"),**args)
    guesses,report=V.plan_profile_verified_guesses(x,y,list("abc"),**args)
    assert guesses==expected and report["reason"]=="simple_without_verified_candidate"


def test_verified_queue_retains_simple_exploration_and_checks_rewrite():
    names=list("abc")
    x=np.random.default_rng(442).uniform(-1,1,(384,3))
    y=np.tanh(.7 + .3*(x[:,0]+2*x[:,1])**2+.2*x[:,2])
    args=dict(groups={},unary_operators=["tanh"],binary_operators=["+","*","/"],grouped=False)
    guesses,report=V.plan_profile_verified_guesses(x,y,names,**args)
    assert len(guesses)==6 and sum(r["source"]=="simple" for r in report["selected"])>=3
    assert report["selected"][0]["source"]=="verified"
    assert any(r["source"]=="verified_rewrite" for r in report["selected"])
    for r in report["selected"]:
        if r["source"].startswith("verified"):
            np.testing.assert_allclose(V._calc(r["equation"],x,names),y,atol=1e-7)
