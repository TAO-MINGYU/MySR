"""Training-only priors retain input support and the default RNG contract."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor
from mysr.feature_sampling import _relevance_distribution, _u_distance_kernel, fit_feature_sampling


def test_u_centered_signed_statistic_and_scaling():
    a = np.array([1., 5., 9., 13.])
    b = np.array([1., 0., 0., 1.])
    ka, kb = _u_distance_kernel(a), _u_distance_kernel(b)
    assert np.allclose(ka.sum(axis=0), 0, atol=1e-14)
    assert np.array_equal(np.diag(ka), np.zeros(4))
    assert np.sum(ka * ka) == pytest.approx(1)
    assert np.sum(ka * kb) == pytest.approx(-.5)
    assert np.allclose(ka, _u_distance_kernel(-100 * a))
    assert _u_distance_kernel(np.ones(4)) is None


@pytest.mark.parametrize('mode', ['relevance', 'relevance_adaptive'])
def test_nonlinear_relevance_full_support_and_private_rng(mode):
    rng = np.random.default_rng(48)
    X = rng.uniform(-1, 1, (1200, 8))
    y = X[:, 0] ** 2
    original = np.random.get_state()
    try:
        np.random.seed(118)
        before = pickle.dumps(np.random.get_state())
        prior, report = fit_feature_sampling(X, y, mode)
        assert pickle.dumps(np.random.get_state()) == before
    finally:
        np.random.set_state(original)
    assert prior[0] > max(prior[1:])
    assert .1 <= report['uniform_mixture'] <= .5
    assert np.all(prior >= report['uniform_mixture'] / X.shape[1] - 1e-16)
    assert prior.sum() == pytest.approx(1)
    assert report['sampled_rows'] == 256
    assert report['effective'] == 'relevance'
    assert np.array_equal(prior, fit_feature_sampling(X, y, mode)[0])
    # Reordering input columns reorders the same learned probabilities.
    order = [7, 1, 0, 2, 3, 4, 5, 6]
    assert np.allclose(prior[order], fit_feature_sampling(X[:, order], y, mode)[0])
    assert np.allclose(prior, fit_feature_sampling(-X * 1e200, y * 1e-200, mode)[0])
    scores = np.array(report['scores'])
    masses = scores**2 / np.sum(scores**2)
    concentration = (len(masses) * np.sum(masses**2) - 1) / (len(masses) - 1)
    mixture = .5 if mode == 'relevance' else .5 - .4 * concentration
    assert report['normalized_concentration'] == pytest.approx(concentration)
    assert report['uniform_mixture'] == pytest.approx(mixture)
    assert np.allclose(prior, mixture / len(masses) + (1-mixture)*masses)


@pytest.mark.parametrize('features', [2, 6, 100])
def test_adaptive_exploration_diffuse_and_concentrated_limits(features):
    prior, mixture, concentration = _relevance_distribution(np.ones(features), adaptive=True)
    assert mixture == pytest.approx(.5) and concentration == pytest.approx(0)
    assert np.allclose(prior, 1 / features)
    masses = np.zeros(features)
    masses[0] = 1
    prior, mixture, concentration = _relevance_distribution(masses, adaptive=True)
    assert mixture == pytest.approx(.1) and concentration == pytest.approx(1)
    assert prior[0] == pytest.approx(.9 + .1 / features)
    assert np.allclose(prior[1:], .1 / features)
    fixed, mixture, concentration = _relevance_distribution(masses)
    assert mixture == .5 and concentration == 1
    assert fixed[0] == pytest.approx(.5 + .5 / features)
    assert np.allclose(fixed[1:], .5 / features)


@pytest.mark.parametrize('kind', ['uniform', 'constant', 'complex', 'weights', 'scope', 'single'])
@pytest.mark.parametrize('prior_mode', ['relevance', 'relevance_adaptive'])
def test_unsupported_or_unnecessary_priors_preserve_uniform_mode(kind, prior_mode):
    X = np.arange(48.).reshape(16, 3)
    y = X[:, 0] ** 2
    kwargs = {}
    mode = prior_mode
    if kind == 'uniform':
        mode = 'uniform'
    elif kind == 'constant':
        y = np.ones(16)
    elif kind == 'complex':
        y = y + 1j
    elif kind == 'weights':
        kwargs['sample_weight'] = np.arange(-1., 15)
    elif kind == 'scope':
        kwargs['supported'] = False
    elif kind == 'single':
        X = X[:, :1]
    prior, report = fit_feature_sampling(X, y, mode, **kwargs)
    assert prior is None
    assert report['effective'] == 'uniform'
    assert report['weights'] is None


def test_multioutput_includes_every_target_and_constant_outputs():
    rng = np.random.default_rng(161)
    X = rng.normal(size=(200, 6))
    y = np.column_stack([X[:, 0] ** 2, X[:, 1] ** 2, np.ones(200)])
    prior, report = fit_feature_sampling(X, y, 'relevance')
    assert report['active_outputs'] == 2
    assert prior[:2].min() > prior[2:].max()


@pytest.mark.parametrize('mode', ['relevance', 'relevance_adaptive'])
def test_feature_sampling_constructor_clone_and_validation(mode):
    assert MySRRegressor().feature_sampling == 'uniform'
    model = MySRRegressor(feature_sampling=mode)
    assert clone(model).feature_sampling == mode
    assert 'feature_sampling' in model.get_params()
    for invalid in [None, True, 'automatic', [1., 2.]]:
        with pytest.raises(ValueError, match='feature_sampling'):
            MySRRegressor(feature_sampling=invalid)


@pytest.mark.parametrize('mode', ['relevance', 'relevance_adaptive'])
def test_real_prior_bridge_pickle_prediction_and_warm_fit(tmp_path, mode):
    from mysr.julia_helpers import jl_deserialize
    rng = np.random.default_rng(121)
    X = rng.uniform(-1, 1, (48, 3))
    y = X[:, 0] ** 2
    model = MySRRegressor(
        feature_sampling=mode, optimizer_algorithm='LeastSquaresBFGS',
        niterations=1, populations=1, population_size=8, tournament_selection_n=2,
        ncycles_per_iteration=1, max_evals=200, maxsize=10,
        binary_operators=['+', '*'], unary_operators=[],
        guesses=['x0'], parallelism='serial', deterministic=True,
        random_state=9, progress=False, verbosity=0,
        output_directory=str(tmp_path),
    )
    model.fit(X, y)
    report = model.feature_sampling_report_
    assert report['effective'] == 'relevance'
    options = jl_deserialize(model.julia_options_stream_)
    weights = np.array(options.feature_sampling_weights)
    assert np.all(weights > 0) and weights.sum() == pytest.approx(1)
    assert weights[0] > max(weights[1:])
    assert np.isfinite(model.predict(X)).all()
    restored = pickle.loads(pickle.dumps(model))
    assert restored.feature_sampling == mode
    assert restored.feature_sampling_report_ == report
    assert np.allclose(restored.predict(X), model.predict(X))
    model.warm_start = True
    model.fit(X, y)
    assert np.array_equal(np.array(jl_deserialize(model.julia_options_stream_).feature_sampling_weights), weights)


@pytest.mark.parametrize('mode', ['uniform', 'relevance', 'relevance_adaptive'])
def test_uniform_fallback_native_view_pickle_and_legacy_plain_warm_fit(tmp_path, mode):
    from mysr import SymbolicRegression as SR, jl
    from mysr.julia_helpers import jl_deserialize, jl_serialize

    X = np.linspace(-1, 1, 48).reshape(-1, 1)
    y = X[:, 0] ** 2
    model = MySRRegressor(
        feature_sampling=mode, optimizer_algorithm='LeastSquaresBFGS',
        niterations=1, populations=1, population_size=8, tournament_selection_n=2,
        ncycles_per_iteration=1, max_evals=200, maxsize=10,
        binary_operators=['+', '*'], unary_operators=[], guesses=['x0'],
        parallelism='serial', deterministic=True, random_state=9,
        progress=False, verbosity=0, output_directory=str(tmp_path),
    )
    model.fit(X, y)
    report = model.feature_sampling_report_
    assert report['effective'] == 'uniform' and report['weights'] is None
    assert report['requested'] == mode
    assert report['reason'] == ('requested_uniform' if mode == 'uniform'
                                else 'single_feature_or_insufficient_rows')
    OS = SR.CoreModule.OptionsStructModule
    options = jl_deserialize(model.julia_options_stream_)
    assert bool(jl.isa(options, OS.FeatureSamplingOptions)) == (mode != 'uniform')
    assert OS.feature_sampling_weights(options, 1) is None
    if mode != 'uniform':
        assert len(options.feature_sampling_weights) == 0
    restored = pickle.loads(pickle.dumps(model))
    assert restored.feature_sampling_report_ == report
    assert np.allclose(restored.predict(X), model.predict(X))
    restored_options = jl_deserialize(restored.julia_options_stream_)
    assert bool(jl.isa(restored_options, OS.FeatureSamplingOptions)) == (mode != 'uniform')

    # Old relevance fallbacks stored plain options. Only comparison may peel the new view.
    model.julia_options_stream_ = jl_serialize(OS._feature_sampling_compatibility_view(options))
    model.warm_start = True
    model.fit(X, y)
    resumed = jl_deserialize(model.julia_options_stream_)
    assert bool(jl.isa(resumed, OS.FeatureSamplingOptions)) == (mode != 'uniform')
    assert OS.feature_sampling_weights(resumed, 1) is None
    assert model.feature_sampling_report_['effective'] == 'uniform'
    assert model.feature_sampling_report_['weights'] is None
    # The normalized comparison still reaches the existing base-policy checker.
    model.maxsize = 11
    with pytest.raises(Exception, match='maxsize'):
        model.fit(X, y)
