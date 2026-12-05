"""Public early-stop checkpoints retain units, predictions and warm continuation."""
import pickle

import numpy as np
import pytest

from mysr import MySRRegressor


@pytest.mark.parametrize(("cycles", "expected"), [(None, 80), (380, 380)])
def test_time_limit_uses_core_cycles_only_when_omitted(tmp_path, cycles, expected):
    x = np.linspace(-1.0, 1.0, 32).reshape(-1, 1)
    cycle_options = {} if cycles is None else {"ncycles_per_iteration": cycles}
    model = MySRRegressor(
        timeout_in_seconds=20,
        populations=30,
        population_size=8,
        tournament_selection_n=2,
        niterations=1,
        binary_operators=["+", "*"],
        unary_operators=[],
        guesses=["x0"],
        early_stop_condition=1e-12,
        parallelism="serial",
        deterministic=True,
        random_state=42,
        progress=False,
        verbosity=0,
        output_directory=tmp_path,
        **cycle_options,
    )
    model.fit(x, x[:, 0])
    assert model.julia_options_.ncycles_per_iteration == expected


@pytest.mark.parametrize('formula_type',['empirical','theoretical','semi_theoretical'])
def test_known_initial_target_stops_before_cycles_and_preserves_checkpoint(tmp_path,formula_type):
    rng=np.random.default_rng(34917)
    X=rng.normal(size=(24,3));y=.7*X[:,0]
    length=[1.,0,0,0,0,0,0]
    metadata={} if formula_type=='empirical' else dict(X_dimensions=[length]*3,
        y_dimensions=length if formula_type=='theoretical' else [1.,1,-2,0,0,0,0])
    model=MySRRegressor(
        formula_type=formula_type,guesses=['0.7*x0'],early_stop_condition=1e-20,
        niterations=3,populations=3,population_size=6,tournament_selection_n=2,
        ncycles_per_iteration=1,maxsize=10,binary_operators=['+','*'],unary_operators=[],
        optimizer_iterations=4,optimizer_f_calls_limit=32,optimizer_nrestarts=0,
        precision=64,parallelism='serial',deterministic=True,random_state=34919,
        return_statistics=True,progress=False,verbosity=0,output_directory=str(tmp_path),
    )
    # Supplied structure is a stopping/checkpoint fixture, never discovery evidence.
    before=X.tobytes(),y.tobytes()
    model.fit(X,y,**metadata)
    stats=model.search_stats_
    assert stats['stop_reason']=='loss_threshold'
    assert stats['stop_scope']=='initial_population_search'
    assert np.sum(stats['dispatches']['initial_submitted'])==0
    assert np.sum(stats['dispatches']['continuation_submitted'])==0
    assert np.sum(stats['dispatches']['received'])==0
    # The empirical polynomial seed checks its fit and scores the expression before dispatch.
    seed_evaluations = 2 if formula_type == 'empirical' else 0
    assert stats['reported_evaluations_by_output_population'] == [[seed_evaluations, 0, 0]]
    assert not stats['evaluation_accounting']['physical_work_complete']
    prediction=model.predict(X)
    np.testing.assert_allclose(prediction,y,rtol=1e-12,atol=1e-12)
    restored=pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X),prediction)
    restored.warm_start=True
    restored.niterations=0
    restored.fit(X,y,**metadata)
    assert restored.search_stats_['stop_reason']=='iterations'
    assert np.sum(restored.search_stats_['dispatches']['initial_submitted'])==0
    np.testing.assert_array_equal(restored.predict(X),prediction)
    restored.niterations=1
    restored.fit(X,y,**metadata)
    assert restored.search_stats_['stop_scope']=='initial_population_search'
    assert np.sum(restored.search_stats_['dispatches']['initial_submitted'])==0
    np.testing.assert_array_equal(restored.predict(X),prediction)
    assert before==(X.tobytes(),y.tobytes())
