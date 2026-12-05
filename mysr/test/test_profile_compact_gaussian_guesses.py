import numpy as np

from mysr import profile_compact_gaussian_guesses as compact
from mysr.profile_directional_guesses import _calc
from mysr.profile_sparse_guesses import _limits


def _parent(monkeypatch, text, names, cv_loss):
    size, depth = _limits(text, {"exp"}, {"+", "*"})
    parent = dict(equation=text, complexity=size, depth=depth, cv_relative_mse=cv_loss,
                  source="verified_amplitude", family="multicolumn_gaussian")
    rows = [parent, dict(equation=names[0], source="simple")]
    monkeypatch.setattr(compact, "plan_profile_product_gate_guesses",
                        lambda *a, **kw: ([row["equation"] for row in rows], {"selected": rows}))


def _run(x, y, names):
    return compact.plan_profile_compact_gaussian_guesses(
        x, y, names, groups={}, unary_operators=["exp"], binary_operators=["+", "*"],
        grouped=False, max_guesses=2)


def test_constant_amplitude_is_independently_refitted_and_parent_is_retained(monkeypatch):
    names = ["x", "z"]
    def truth(x):
        return .13*x[:, 1] + .77*np.exp(-.65*(x[:, 0] - .4*x[:, 1] + .18)**2)
    rng = np.random.default_rng(1712)
    train = rng.uniform(-1.4, 1.4, (512, 2))
    fresh = rng.uniform(-1.8, 1.8, (300, 2))
    k = np.sqrt(.65)
    # An affine amplitude can compensate for a small error in the Gaussian
    # center to first order. Its near-exact parent need not be the shortest form.
    delta = .0002
    axis = f"(({k} * (x + (-0.4*z))) + {k*(.18+delta)})"
    amp = f"(.77 * (1.0 + ({2*.65*delta} * (x + ((-.4*z) + .18)))))"
    original = f"((.13*z) + ({amp} * exp((-1.0 * ({axis} * {axis})))))"
    _parent(monkeypatch, original, names, 1e-14)
    guesses, report = _run(train, truth(train), names)
    assert guesses[0] == original and len(guesses) == 2
    assert report["selected"][1]["source"] == "verified_constant_gaussian"
    assert report["compact_gaussian_fits"] >= 3
    assert max(abs(_calc(guesses[1], fresh, names)-truth(fresh))) < 1e-9


def test_nonconstant_amplitude_keeps_its_shape_under_square_normalization(monkeypatch):
    names = ["x", "z"]
    rng = np.random.default_rng(1834)
    train = rng.uniform(-1.6, 1.6, (400, 2))
    fresh = rng.uniform(-2., 2., (180, 2))
    k = np.sqrt(.71)
    axis = f"(({k} * x) + ({-.35*k} * z))"
    original = f"((1.2 + ((0.4 * x) + (-0.3 * z))) * exp((-1.0 * ({axis} * {axis}))))"
    _parent(monkeypatch, original, names, 1e-26)
    guesses, report = _run(train, _calc(original, train, names), names)
    assert guesses[0] == original and report["selected"][1]["source"] == "verified_gaussian_rewrite"
    assert max(abs(_calc(guesses[1], fresh, names)-_calc(original, fresh, names))) < 1e-12
