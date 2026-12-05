"""Dimensional searches retain hard constraints with training-only priors."""
import pickle

import numpy as np
import pytest

from mysr import MySRRegressor
from mysr.feature_sampling import fit_feature_sampling
from mysr.julia_helpers import jl_deserialize
from mysr.julia_import import jl


@pytest.mark.parametrize('formula_type,mode,weighted', [
    ('theoretical','relevance',False),
    ('semi_theoretical','relevance',False),
    ('theoretical','relevance_adaptive',True),
    ('semi_theoretical','relevance_adaptive',True),
])
def test_dimensional_native_prior_constraints_checkpoint_and_warm_fit(
    tmp_path, formula_type, mode, weighted,
):
    rng=np.random.default_rng(34811)
    X=rng.normal(size=(48,6)); y=1.2*X[:,0]+.01*rng.normal(size=48)
    weights=np.linspace(.3,1.7,len(X)) if weighted else None
    dims=[[1.,0,0,0,0,0,0],[1.,0,0,0,0,0,0],
          [0.,0,1,0,0,0,0],[0.,1,0,0,0,0,0],
          [1.,0,0,0,0,0,0],[0.,0,1,0,0,0,0]]
    target=[1.,0,0,0,0,0,0] if formula_type=='theoretical' else [1.,1,-2,0,0,0,0]
    model=MySRRegressor(
        formula_type=formula_type,feature_sampling=mode,
        niterations=1,populations=1,population_size=8,tournament_selection_n=2,
        ncycles_per_iteration=1,max_evals=200,maxsize=12,
        binary_operators=['+','*'],unary_operators=[],precision=64,
        optimizer_algorithm='LeastSquaresBFGS',optimizer_iterations=4,
        optimizer_f_calls_limit=32,optimizer_nrestarts=0,
        guesses=['x0'],parallelism='serial',deterministic=True,random_state=34813,
        progress=False,verbosity=0,output_directory=str(tmp_path),
    )
    # Supplied x0 is a bridge/units fixture, never a discovery benchmark.
    original=X.tobytes(),y.tobytes(),None if weights is None else weights.tobytes()
    model.fit(X,y,weights=weights,X_dimensions=dims,y_dimensions=target)
    report=model.feature_sampling_report_
    assert report['effective']=='relevance' and report['input_features']==6
    assert report['input_rows']==48 and model.n_features_in_==6
    expected,_=fit_feature_sampling(X,y,mode,sample_weight=weights)
    expected/=np.max(expected);expected/=np.sum(expected)
    options=jl_deserialize(model.julia_options_stream_)
    actual=np.asarray(options.feature_sampling_weights)
    np.testing.assert_array_equal(actual,expected)
    assert np.all(actual>0) and actual.sum()==pytest.approx(1)
    assert actual[0]>np.max(actual[1:])
    assert np.all(actual>=report['uniform_mixture']/6-1e-15)
    assert original==(X.tobytes(),y.tobytes(),None if weights is None else weights.tobytes())
    # Check a dimensionally invalid internal addition under the actual weighted
    # Options wrapper. The sampling prior must not bypass static validity.
    valid,invalid=jl.seval('''function (options)
        SR=MySRCore.SymbolicRegression
        dims=[[1.,0,0,0,0,0,0],[1.,0,0,0,0,0,0],
              [0.,0,1,0,0,0,0],[0.,1,0,0,0,0,0],
              [1.,0,0,0,0,0,0],[0.,0,1,0,0,0,0]]
        data=SR.Dataset(zeros(6,2),zeros(2);X_dimensions=dims,
            y_dimensions=options.formula_type===:theoretical ? [1.,0,0,0,0,0,0] : [1.,1,-2,0,0,0,0])
        names=["x$j" for j in 0:5]
        tree(s)=SR.get_tree(SR.parse_expression(s;operators=options.operators,
            variable_names=names,node_type=SR.Node{Float64,2}))
        check(s)=SR.DimensionalAnalysisModule.infer_dimension_static(tree(s),data,options).valid
        return check("x0"),check("x0+x2")
    end''')(options)
    assert valid and not invalid
    prediction=model.predict(X)
    assert np.isfinite(prediction).all()
    restored=pickle.loads(pickle.dumps(model))
    assert restored.feature_sampling_report_==report
    np.testing.assert_array_equal(restored.predict(X),prediction)
    model.warm_start=True
    model.fit(X,y,weights=weights,X_dimensions=dims,y_dimensions=target)
    np.testing.assert_array_equal(np.asarray(jl_deserialize(model.julia_options_stream_).feature_sampling_weights),actual)
    old_state=model.julia_state_stream_.tobytes(),model.julia_options_stream_.tobytes()
    with pytest.raises(Exception,match='feature_sampling'):
        model.fit(X,X[:,1],weights=weights,X_dimensions=dims,y_dimensions=target)
    assert old_state==(model.julia_state_stream_.tobytes(),model.julia_options_stream_.tobytes())


@pytest.mark.parametrize('mode',['relevance','relevance_adaptive'])
def test_unit_rescaling_does_not_change_training_dependence_or_input_support(mode):
    rng=np.random.default_rng(34817)
    X=rng.normal(size=(80,8));y=1.2*X[:,0]-.4*X[:,3]
    weights=np.linspace(.2,1.8,len(X))
    # This is a change of units, with factors of different signs and scales;
    # relevance magnitudes and positive exploration support remain invariant.
    scale=np.array([1e3,1e-3,-1e2,1e6,-1e-6,1.,1e-2,1e2])
    for w in [None,weights]:
        prior,report=fit_feature_sampling(X,y,mode,sample_weight=w)
        changed,other=fit_feature_sampling(X*scale,y*1e-3,mode,sample_weight=w)
        np.testing.assert_allclose(changed,prior,rtol=1e-12,atol=1e-14)
        assert other['effective']==report['effective']=='relevance'
        assert np.all(changed>0)
