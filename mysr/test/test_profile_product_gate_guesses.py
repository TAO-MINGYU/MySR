import numpy as np

from mysr.profile_directional_guesses import _calc
from mysr.profile_product_gate_guesses import plan_profile_product_gate_guesses


def test_activated_product_modulates_a_gaussian_on_new_coordinates():
    def truth(x):
        a, b, c, d = x.T
        return .33*c + (.11 + .59*np.sin(1.85*a*b))*np.exp(-.73*(c-.60*d)**2)

    names = list("abcd")
    rng = np.random.default_rng(9200)
    train = rng.uniform(-1.6, 1.6, (460, 4))
    independent = rng.uniform(-1.8, 1.8, (384, 4))
    guesses, report = plan_profile_product_gate_guesses(
        train, truth(train), names, groups={}, unary_operators=["exp", "sin", "cos", "tanh"],
        binary_operators=["+", "-", "*", "/"], grouped=True)
    assert report["verified_product_gates"] == 1 and 1 <= len(guesses) <= 6
    assert 0 < report["product_gates_screened"] <= 12
    assert report["selected"][0]["complexity"] <= 38
    assert report["selected"][0]["depth"] <= 13
    assert np.max(abs(_calc(guesses[0], independent, names)-truth(independent))) < 1e-8
