import pickle

import numpy as np
import pytest

from mysr import MySRRegressor, TemplateExpressionSpec
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureEngineeringConfig,
    SurrogateEngineConfig,
)
from mysr.julia_import import SymbolicRegression as SR
from mysr.julia_import import jl


def generated_affinity(names):
    matrix = np.ones((len(names), len(names)))
    matrix[:, -1] = 37.0
    return matrix


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("parallelism", ["serial", "multithreading", "multiprocessing"])
def test_actual_afe_profiles_search_replay_and_visibility(
    tmp_path, parallelism, weighted
):
    rng = np.random.RandomState(41)
    X = rng.uniform(-2, 2, (320, 3))
    y = np.sin(X[:, 0]) + X[:, 1] ** 2
    model = MySRRegressor(
        binary_operators=["+", "*"],
        unary_operators=["sin"],
        populations=4,
        population_size=10,
        tournament_selection_n=3,
        population_profiles=[
            {
                "name": "raw",
                "share": 0.5,
                "annealing": False,
                "crossover_probability": 1.0,
                "mutation_affinity": "none",
            },
            {
                "name": "generated custom",
                "afe": True,
                "share": 0.5,
                "feature_affinity": generated_affinity if weighted else None,
                "annealing": True,
                "alpha": 0.75,
                "weight_add_node": 0.0,
                "crossover_probability": 0.0,
            },
        ],
        auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(
            surrogate_engine=SurrogateEngineConfig(enabled=False),
            feat_engine=FEATEngineConfig(
                enabled=True,
                population_size=16,
                generations=4,
                max_evaluations=100,
                max_depth=2,
                max_bundle_size=3,
                max_seed_nodes=48,
            ),
        ),
        migration=True,
        annealing=False,
        fraction_replaced=1.0,
        niterations=2,
        ncycles_per_iteration=5,
        should_optimize_constants=False,
        random_state=41,
        deterministic=False,
        parallelism=parallelism,
        procs=2 if parallelism == "multiprocessing" else None,
        output_directory=str(tmp_path),
        run_id=parallelism,
        progress=False,
        verbosity=0,
    )
    model.fit(
        X, y, variable_names=["x", "y", "noise"],
        feature_affinity=np.array(
            [[1.0, 1000.0, 1.0], [1.0, 1.0, 1000.0], [1000.0, 1.0, 1.0]]
        ),
    )
    assert model.engineered_feature_names_
    report = model.feature_engineering_report_["profile_feature_scope"]
    assert set(report["raw"]["available_features"]) == {"x", "y", "noise"}
    assert set(model.engineered_feature_names_) <= set(
        report["generated custom"]["available_features"]
    )
    checker = jl.seval("""(state, opts) -> all(enumerate(state[1][1])) do (i, pop)
        local_options = MySRCore.profiled_options(opts, i)
        all(m -> MySRCore.SymbolicRegression.check_constraints(m.tree, local_options, opts.maxsize), pop.members)
    end""")
    assert checker(model.julia_state_, model.julia_options_)
    afe = SR.profiled_options(model.julia_options_, 3)
    raw = SR.profiled_options(model.julia_options_, 1)
    assert afe.annealing and afe.alpha == 0.75
    assert not raw.annealing
    assert raw.crossover_probability == 1.0 and afe.crossover_probability == 0.0
    if weighted:
        np.testing.assert_array_equal(
            np.asarray(afe.feature_affinity),
            generated_affinity(model.search_feature_names_),
        )
        assert not report["generated custom"]["uniform_feature_sampling"]
    else:
        assert afe.feature_affinity is None
        assert report["generated custom"]["uniform_feature_sampling"]
    prediction = model.predict(X[:12])
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(
        restored.predict(X[:12]), prediction, rtol=5e-6, atol=1e-7
    )
    assert restored.sympy() == model.sympy()


def test_actual_afe_template_parameters_and_reversed_inputs(tmp_path):
    rng = np.random.RandomState(41)
    X = rng.uniform(-2, 2, (320, 3))
    y = np.sin(X[:, 0]) + X[:, 1] ** 2
    model = MySRRegressor(
        expression_spec=TemplateExpressionSpec(
            combine="f(y, x, noise) + p[1]",
            expressions=["f"],
            variable_names=["x", "y", "noise"],
            parameters={"p": 1},
        ),
        binary_operators=["+", "*"],
        populations=2,
        population_size=8,
        tournament_selection_n=3,
        population_profiles=[
            {"name": "raw", "share": 0.5},
            {"name": "generated custom", "share": 0.5, "afe": True},
        ],
        auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(
            surrogate_engine=SurrogateEngineConfig(enabled=False),
            feat_engine=FEATEngineConfig(
                enabled=True,
                population_size=16,
                generations=4,
                max_evaluations=100,
                max_depth=2,
                max_bundle_size=3,
                max_seed_nodes=48,
            ),
        ),
        niterations=2,
        ncycles_per_iteration=4,
        should_optimize_constants=False,
        random_state=41,
        deterministic=True,
        parallelism="serial",
        output_directory=str(tmp_path),
        verbosity=0,
        progress=False,
    )
    model.fit(
        X, y, variable_names=["x", "y", "noise"],
        feature_affinity=np.array(
            [[1.0, 1000.0, 1.0], [1.0, 1.0, 1000.0], [1000.0, 1.0, 1.0]]
        ),
    )
    assert model.engineered_feature_names_
    checker = jl.seval("""(state, opts) -> all(enumerate(state[1][1])) do (i, pop)
        local_options = MySRCore.profiled_options(opts, i)
        all(m -> MySRCore.SymbolicRegression.check_constraints(m.tree, local_options, opts.maxsize), pop.members)
    end""")
    assert checker(model.julia_state_, model.julia_options_)
    prediction = model.predict(X[:12])
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(
        restored.predict(X[:12]), prediction, rtol=5e-6, atol=1e-7
    )
