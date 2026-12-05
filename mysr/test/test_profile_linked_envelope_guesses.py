import numpy as np

from mysr.profile_directional_guesses import _calc
from mysr.profile_linked_envelope_guesses import plan_profile_linked_envelope_guesses


def test_linked_gaussian_recovers_on_new_coordinates():
    def truth(x):
        a, b, c = x.T
        return np.tanh(.47*b + .63*np.exp(-.75*(a-.5*c+.2)**2))

    rng = np.random.default_rng(182)
    train = rng.uniform(-1.6, 1.6, (500, 3))
    fresh = rng.uniform(-1.8, 1.8, (160, 3))
    names = list("abc")
    guesses, report = plan_profile_linked_envelope_guesses(
        train, truth(train), names, groups={}, unary_operators=["tanh", "exp"],
        binary_operators=["+", "*", "/"], grouped=False)
    assert report["verified_linked_envelopes"] == 1
    assert report["linked_envelope_fits"] >= 3 and 1 <= len(guesses) <= 6
    assert np.max(abs(_calc(guesses[0], fresh, names)-truth(fresh))) < 1e-8
    assert report["selected"][0]["complexity"] <= 38
