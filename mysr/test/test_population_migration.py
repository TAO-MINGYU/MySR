"""User-defined Profile API and real Python-to-Julia configuration."""

import numpy as np
import pytest

from mysr import MySRRegressor
from mysr.julia_import import SymbolicRegression as SR


def groups():
    return [{"name": "\u81ea\u5b9a\u4e49\u4e00", "share": 0.3}, {"name": "anything", "share": 0.7}]


def test_profiles_reach_real_julia_search(tmp_path):
    model = MySRRegressor(
        binary_operators=["+", "*", "/"],
        unary_operators=[],
        populations=2,
        population_size=6,
        niterations=1,
        ncycles_per_iteration=2,
        maxsize=7,
        tournament_selection_n=2,
        population_profiles=[
            {
                "name": "\u81ea\u5b9a\u4e49\u4e00",
                "share": 0.5,
                "operator_affinity": {1: np.zeros((0, 0)), 2: np.ones((3, 3))},
                "feature_affinity": [[1, 9], [2, 1]],
            },
            {"name": "anything", "share": 0.5},
        ],
        migration_policy="best_plus_novelty",
        mutation_affinity="none",
        migration=True,
        fraction_replaced=1.0,
        hof_migration=True,
        parallelism="serial",
        random_state=71,
        deterministic=True,
        should_optimize_constants=False,
        output_directory=str(tmp_path),
        progress=False,
        verbosity=0,
    )
    X = np.random.RandomState(71).uniform(-1, 1, (32, 2))
    model.fit(X, X[:, 0] + X[:, 1])
    assert len(model.equations_) > 0
    first = SR.profiled_options(model.julia_options_, 1)
    np.testing.assert_array_equal(np.asarray(first.feature_affinity), [[1, 9], [2, 1]])
    assert SR.random_migration_source(model.julia_options_, 1) == 2
    assert SR.random_migration_source(model.julia_options_, 2) == 1


def test_new_profile_pickle_and_warm_start(tmp_path):
    import pickle

    rng = np.random.RandomState(72)
    X = rng.uniform(-1, 1, (32, 2))
    model = MySRRegressor(
        binary_operators=["+", "*"],
        populations=2,
        population_size=6,
        tournament_selection_n=2,
        niterations=1,
        ncycles_per_iteration=2,
        population_profiles=[
            {"name": "first", "share": 0.5, "feature_affinity": [[1, 7], [2, 1]]},
            {"name": "second", "share": 0.5},
        ],
        parallelism="serial",
        deterministic=True,
        random_state=72,
        should_optimize_constants=False,
        output_directory=str(tmp_path),
        verbosity=0,
        progress=False,
    )
    model.fit(X, X[:, 0] + X[:, 1])
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(
        restored.predict(X), model.predict(X), rtol=5e-6, atol=1e-7
    )
    restored.set_params(warm_start=True)
    restored.fit(X, X[:, 0] + X[:, 1])
    changed = [
        {"name": "first", "share": 0.5, "feature_affinity": [[1, 8], [2, 1]]},
        {"name": "second", "share": 0.5},
    ]
    restored.set_params(population_profiles=changed)
    with pytest.raises(Exception, match="Warm start incompatible"):
        restored.fit(X, X[:, 0] + X[:, 1])


def test_local_affinity_with_template_without_afe_or_bans(tmp_path):
    from mysr import TemplateExpressionSpec

    rng = np.random.RandomState(543)
    X = rng.uniform(-1, 1, (32, 3))
    model = MySRRegressor(
        expression_spec=TemplateExpressionSpec(
            combine="f(z, x)", expressions=["f"], variable_names=["x", "y", "z"]
        ),
        binary_operators=["+", "*"],
        populations=2,
        population_size=6,
        tournament_selection_n=2,
        niterations=1,
        ncycles_per_iteration=3,
        population_profiles=[
            {
                "name": "weighted",
                "share": 0.5,
                "feature_affinity": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            },
            {"name": "plain", "share": 0.5},
        ],
        parallelism="serial",
        random_state=543,
        deterministic=True,
        should_optimize_constants=False,
        output_directory=str(tmp_path),
        progress=False,
        verbosity=0,
    )
    model.fit(X, X[:, 2] + X[:, 0], variable_names=["x", "y", "z"])
    assert np.isfinite(model.predict(X)).all()


@pytest.mark.parametrize(
    "populations,shares,counts",
    [
        (10, [0.3, 0.7], [3, 7]),
        (5, [0.5, 0.5], [3, 2]),
        (3, [0.2, 0.3, 0.5], [1, 1, 1]),
    ],
)
def test_public_shares_allocate_actual_backend_populations(
    tmp_path, populations, shares, counts
):
    model = MySRRegressor(
        populations=populations,
        population_profiles=[
            {"name": str(i), "share": share} for i, share in enumerate(shares)
        ],
        binary_operators=["+"],
        population_size=5,
        tournament_selection_n=2,
        niterations=1,
        ncycles_per_iteration=1,
        should_optimize_constants=False,
        parallelism="serial",
        deterministic=True,
        random_state=117,
        output_directory=str(tmp_path),
        verbosity=0,
        progress=False,
    )
    X = np.random.RandomState(117).normal(size=(24, 2))
    model.fit(X, X[:, 0] + X[:, 1])
    actual = [str(profile.name) for profile in model.julia_options_.population_profiles]
    assert actual == [str(i) for i, count in enumerate(counts) for _ in range(count)]
    assert len(model.julia_state_[0][0]) == populations
    assert np.isfinite(model.predict(X)).all()
