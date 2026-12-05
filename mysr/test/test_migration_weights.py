"""Public migration channel weights, inheritance and continuation contracts."""

import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest
from sklearn.base import clone

from mysr import SymbolicRegression as SR
from mysr import TemplateExpressionSpec, jl
from mysr.afe_profile import normalize_profiles
from mysr.test.test_search_controls_api import small_model

FIELDS = ["migration_intra_profile_weight", "migration_inter_profile_weight"]


def profiles(**fields):
    return [dict(name="a", share=0.3, **fields), {"name": "b", "share": 0.7}]


@pytest.mark.parametrize("key", FIELDS)
@pytest.mark.parametrize("value", [-1, True, None, "0.5", float("inf"), float("nan")])
def test_bad_global_channel_weights(key, value, tmp_path):
    with pytest.raises((TypeError, ValueError), match=key):
        small_model(tmp_path, **{key: value})


@pytest.mark.parametrize("key", FIELDS)
@pytest.mark.parametrize("value", [-1, True, "0.5", float("inf"), float("nan")])
def test_bad_local_channel_weights(key, value, tmp_path):
    with pytest.raises((TypeError, ValueError), match=key):
        small_model(
            tmp_path, populations=10, population_profiles=profiles(**{key: value})
        )


@pytest.mark.parametrize("key", FIELDS)
def test_none_inherits_without_mutating_input(key):
    source = profiles(**{key: None})
    before = copy.deepcopy(source)
    assert key not in normalize_profiles(source, 10)[0]
    assert source == before


def test_public_weights_clone_pickle_and_zero(tmp_path):
    model = small_model(
        tmp_path, migration_intra_profile_weight=0, migration_inter_profile_weight=0
    )
    assert clone(model).get_params() == model.get_params()
    assert pickle.loads(pickle.dumps(model)).get_params() == model.get_params()
    x = np.arange(16, dtype=np.float32).reshape(8, 2)
    model.fit(x, x[:, 0])
    assert SR.random_migration_source(model.julia_options_, 1) is None


def test_default_ratio_ignores_group_size_and_local_zero_overrides(tmp_path):
    x = np.arange(32, dtype=np.float32).reshape(16, 2)
    model = small_model(tmp_path, populations=10, population_profiles=profiles()).fit(
        x, x[:, 0]
    )
    assert model.migration_intra_profile_weight == 0.6
    assert model.migration_inter_profile_weight == 0.4
    sample = jl.seval("""(options, destination, seed) -> begin
        rng=MySRCore.SymbolicRegression.MersenneTwister(seed)
        [MySRCore.random_migration_source(options,destination;rng) for _ in 1:5000]
    end""")
    sources = np.asarray(sample(model.julia_options_, 1, 1903))
    assert np.all((sources >= 2) & (sources <= 10))
    assert 0.56 < np.mean(sources <= 3) < 0.64
    model = small_model(
        tmp_path,
        populations=10,
        migration_intra_profile_weight=0.8,
        migration_inter_profile_weight=0.2,
        population_profiles=profiles(
            migration_intra_profile_weight=None, migration_inter_profile_weight=0
        ),
    ).fit(x, x[:, 0])
    local, inherited = (SR.profiled_options(model.julia_options_, i) for i in (1, 4))
    assert (
        local.migration_intra_profile_weight
        == inherited.migration_intra_profile_weight
        == 0.8
    )
    assert local.migration_inter_profile_weight == 0
    assert inherited.migration_inter_profile_weight == 0.2
    assert set(sample(model.julia_options_, 1, 1904)) == {2, 3}


@pytest.mark.parametrize("key", FIELDS)
def test_invalid_update_retains_fitted_predictions(tmp_path, key):
    x = np.arange(8, dtype=np.float32).reshape(-1, 1)
    model = small_model(tmp_path, niterations=1).fit(x, x[:, 0])
    before = model.predict(x).copy()
    model.set_params(**{key: -1})
    with pytest.raises(ValueError, match=key):
        model.fit(x, x[:, 0])
    np.testing.assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("template", [False, True])
def test_weighted_migration_checkpoint_and_configuration_rejection(tmp_path, template):
    x = np.linspace(-1, 1, 12, dtype=np.float32).reshape(-1, 1)
    extra = (
        {
            "expression_spec": TemplateExpressionSpec(
                expressions=["f"], variable_names=["x"], combine="f(x)"
            )
        }
        if template
        else {}
    )
    model = small_model(
        tmp_path,
        populations=4,
        niterations=1,
        warm_start=True,
        migration_intra_profile_weight=0.8,
        migration_inter_profile_weight=0.2,
        population_profiles=[
            {"name": "a", "share": 0.5, "migration_inter_profile_weight": 0},
            {"name": "b", "share": 0.5},
        ],
        **extra,
    ).fit(x, x[:, 0] + 1)
    path = tmp_path / "weighted.pkl"
    path.write_bytes(pickle.dumps(model))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pickle,sys,numpy as np
from mysr import SymbolicRegression as SR
m=pickle.load(open(sys.argv[1],'rb'));x=np.linspace(-1,1,12,dtype=np.float32).reshape(-1,1)
assert m.migration_intra_profile_weight==0.8
assert SR.profiled_options(m.julia_options_,1).migration_inter_profile_weight==0
assert SR.profiled_options(m.julia_options_,3).migration_inter_profile_weight==0.2
m.fit(x,x[:,0]+1)
assert np.isfinite(m.predict(x)).all()
""",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    prediction, stream = model.predict(x).copy(), model.julia_options_stream_.copy()
    model.migration_inter_profile_weight = 0.3
    with pytest.raises(Exception, match="profile_migration"):
        model.fit(x, x[:, 0] + 1)
    np.testing.assert_array_equal(model.predict(x), prediction)
    np.testing.assert_array_equal(model.julia_options_stream_, stream)
