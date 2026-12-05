"""Actual fixed-cycle searches for the opt-in statistics bridge.

The dedicated bridge runner supplies a frozen Core and asserts its capability.
Ordinary collection requires the supported Core; the older-Core runner selects
the four compatibility cases explicitly. No positive search result is mocked.
"""

import copy
import json
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mysr import MySRRegressor, sr


def assert_plain(value):
    if type(value) is dict:
        assert all(type(key) is str for key in value)
        for item in value.values():
            assert_plain(item)
    elif type(value) is list:
        for item in value:
            assert_plain(item)
    else:
        assert type(value) in (str, int, float, bool, type(None))


def assert_native_pair(value):
    assert sr.jl.seval("x -> x isa Tuple && !(x isa NamedTuple) && length(x) == 2")(
        value
    )


@pytest.fixture(scope="module")
def actual_backend():
    mode = os.environ.get("MYSR_STATS_BRIDGE_MODE", "supported")
    assert mode in ("supported", "old")
    marker = getattr(sr.SymbolicRegression, "search_statistics_schema_version", None)
    if mode == "supported":
        assert marker is not None, (
            "Positive S1 bridge tests require the real capability"
        )
        assert type(marker()) is int and marker() == 1
    else:
        assert marker is None, "Old-Core evidence must load the actual pre-S1 Core"
    core_path = Path(str(sr.jl.seval("pathof(MySRCore)"))).resolve()
    expected = os.environ.get("MYSR_STATS_EXPECTED_CORE")
    if expected:
        assert core_path == Path(expected).resolve() / "src/MySRCore.jl"
    assert int(sr.jl.seval("Threads.nthreads()")) == 1
    assert int(sr.jl.seval("using LinearAlgebra; BLAS.get_num_threads()")) == 1
    return mode, sr.SymbolicRegression


class RecordingSearch:
    """Record the boundary, while delegating every search to the real Core."""

    def __init__(self, backend, *, forbid_probe=False, corrupt_report=False):
        self.backend = backend
        self.forbid_probe = forbid_probe
        self.corrupt_report = corrupt_report
        self.capability_probes = 0
        self.calls = []

    def __getattr__(self, name):
        if name == "search_statistics_schema_version":
            self.capability_probes += 1
            assert not self.forbid_probe, "Disabled statistics probed the capability"
        return getattr(self.backend, name)

    def equation_search(self, *args, **kwargs):
        self.calls.append(
            {
                "statistics_keyword_present": "return_statistics" in kwargs,
                "return_statistics": kwargs.get("return_statistics"),
                "saved_state_present": kwargs["saved_state"] is not None,
                "niterations": kwargs["niterations"],
            }
        )
        out = self.backend.equation_search(*args, **kwargs)
        if self.corrupt_report:
            statistics = sr._plain_search_statistics(out.statistics)
            statistics["schema_version"] = 2
            return SimpleNamespace(result=out.result, statistics=statistics)
        return out


@pytest.fixture
def arrays():
    X = np.linspace(-1.0, 1.0, 16, dtype=np.float64).reshape(-1, 1)
    return X, X[:, 0].copy()


def estimator(tmp_path, **kwargs):
    options = {
        "niterations": 1,
        "populations": 2,
        "population_size": 6,
        "ncycles_per_iteration": 1,
        "tournament_selection_n": 2,
        "maxsize": 8,
        "binary_operators": ["+", "*"],
        "unary_operators": [],
        "guesses": ["x0"],
        "parallelism": "serial",
        "deterministic": True,
        "random_state": 17,
        "batching": False,
        "precision": 64,
        "child_refinement": "none",
        "should_optimize_constants": False,
        "progress": False,
        "verbosity": 0,
        "output_directory": str(tmp_path),
        "run_id": "search",
    }
    options.update(kwargs)
    return MySRRegressor(**options)


def fit_once(model, arrays, mode, proxy):
    before = len(proxy.calls)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        assert model.fit(*arrays) is model
    unavailable = [
        warning
        for warning in observed
        if "cannot return search statistics" in str(warning.message)
    ]
    assert len(unavailable) == int(mode == "old" and model.return_statistics)
    assert len(proxy.calls) == before + 1
    call = proxy.calls[-1]
    enabled = mode == "supported" and model.return_statistics
    assert call["statistics_keyword_present"] is enabled
    assert call["return_statistics"] is (True if enabled else None)
    assert_native_pair(sr.jl_deserialize(model.julia_state_stream_))
    if enabled:
        assert model.search_stats_status_ == "available"
        assert_plain(model.search_stats_)
        assert (
            json.loads(json.dumps(model.search_stats_, allow_nan=False))
            == model.search_stats_
        )
        assert (
            model.search_stats_["requested_limits"]["niterations"] == model.niterations
        )
        assert model.search_stats_["dispatches"]["received"] == [
            [model.niterations] * 2
        ]
        assert (
            model.search_stats_["evaluation_accounting"]["physical_work_complete"]
            is False
        )
    else:
        assert model.search_stats_ is None
        assert model.search_stats_status_ == (
            "backend_unavailable" if model.return_statistics else "disabled"
        )


def test_actual_default_omits_flag_and_capability_probe(
    tmp_path, monkeypatch, actual_backend, arrays
):
    mode, backend = actual_backend
    proxy = RecordingSearch(backend, forbid_probe=True)
    monkeypatch.setattr(sr, "SymbolicRegression", proxy)
    model = estimator(tmp_path)
    fit_once(model, arrays, mode, proxy)
    assert proxy.capability_probes == 0
    np.testing.assert_allclose(model.predict(arrays[0]), arrays[1], rtol=0, atol=0)


def test_actual_requested_report_checkpoint_and_fresh_process(
    tmp_path, monkeypatch, actual_backend, arrays
):
    mode, backend = actual_backend
    proxy = RecordingSearch(backend)
    monkeypatch.setattr(sr, "SymbolicRegression", proxy)
    seen_hof = []
    get_hof = MySRRegressor.get_hof

    def record_hof(self, search_output=None):
        if search_output is not None:
            assert_native_pair(search_output)
            seen_hof.append(True)
        return get_hof(self, search_output)

    monkeypatch.setattr(MySRRegressor, "get_hof", record_hof)
    model = estimator(tmp_path, return_statistics=True)
    fit_once(model, arrays, mode, proxy)
    assert seen_hof == [True]
    assert proxy.capability_probes == 1
    expected = copy.deepcopy(model.search_stats_)
    prediction = model.predict(arrays[0])
    for restored in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        assert restored.search_stats_ == expected
        assert restored.search_stats_status_ == model.search_stats_status_
        assert_native_pair(sr.jl_deserialize(restored.julia_state_stream_))
        np.testing.assert_array_equal(restored.predict(arrays[0]), prediction)
        restored.refresh()
        assert restored.search_stats_ == expected
        np.testing.assert_array_equal(restored.predict(arrays[0]), prediction)
    checkpoint = model.get_pkl_filename()
    assert checkpoint.is_file()
    np.save(tmp_path / "X.npy", arrays[0])
    np.save(tmp_path / "prediction.npy", prediction)
    (tmp_path / "expected.json").write_text(
        json.dumps({"statistics": expected, "status": model.search_stats_status_})
    )
    code = """
import json, os, sys
from pathlib import Path
import numpy as np
from mysr import MySRRegressor, sr
root = Path(sys.argv[1])
model = MySRRegressor.from_file(run_directory=str(root / 'search'))
expected = json.loads((root / 'expected.json').read_text())
assert model.search_stats_ == expected['statistics']
assert model.search_stats_status_ == expected['status']
assert sr.jl.seval('x -> x isa Tuple && !(x isa NamedTuple) && length(x) == 2')(sr.jl_deserialize(model.julia_state_stream_))
np.testing.assert_array_equal(model.predict(np.load(root / 'X.npy')), np.load(root / 'prediction.npy'))
core = Path(str(sr.jl.seval('pathof(MySRCore)'))).resolve()
if os.environ.get('MYSR_STATS_EXPECTED_CORE'):
    assert core == Path(os.environ['MYSR_STATS_EXPECTED_CORE']).resolve() / 'src/MySRCore.jl'
(root / 'fresh-receipt.json').write_text(json.dumps({'pid': os.getpid(), 'core_path': str(core), 'status': model.search_stats_status_, 'native_tuple_length': 2, 'prediction_equal': True}))
print('S1_FRESH_CHECKPOINT_REPLAY=true', flush=True)
"""
    with (tmp_path / "fresh-process.log").open("x") as log:
        child = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path)],
            env=os.environ.copy(),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    assert child.returncode == 0, (tmp_path / "fresh-process.log").read_text()
    receipt = json.loads((tmp_path / "fresh-receipt.json").read_text())
    assert receipt["pid"] != os.getpid() and receipt["prediction_equal"]
    assert len(proxy.calls) == 1
    assert model.search_stats_ == expected


def test_actual_warm_start_replaces_invocation_report(
    tmp_path, monkeypatch, actual_backend, arrays
):
    mode, backend = actual_backend
    proxy = RecordingSearch(backend)
    monkeypatch.setattr(sr, "SymbolicRegression", proxy)
    model = estimator(tmp_path, return_statistics=True, warm_start=True)
    fit_once(model, arrays, mode, proxy)
    previous = model.search_stats_
    model.niterations = 2
    fit_once(model, arrays, mode, proxy)
    assert len(proxy.calls) == 2 and proxy.calls[1]["saved_state_present"]
    if mode == "supported":
        assert model.search_stats_ is not previous
        assert previous["requested_limits"]["niterations"] == 1
        assert model.search_stats_["requested_limits"]["niterations"] == 2
        assert previous["dispatches"]["received"] == [[1, 1]]


def test_actual_search_error_runs_once_and_restores_warm_state(
    tmp_path, monkeypatch, actual_backend, arrays
):
    mode, backend = actual_backend
    sr.jl.seval("global S1_BRIDGE_FAIL = Ref(false)")
    proxy = RecordingSearch(backend)
    monkeypatch.setattr(sr, "SymbolicRegression", proxy)
    model = estimator(
        tmp_path,
        return_statistics=True,
        warm_start=True,
        loss_function="""
            function s1_bridge_throwing_loss(expression, dataset, options)
                Main.S1_BRIDGE_FAIL[] && error("S1 bridge actual search failure")
                prediction, complete = eval_tree_array(expression, dataset.X, options)
                complete || return Inf
                return sum(abs2, prediction .- dataset.y) / dataset.n
            end
        """,
    )
    fit_once(model, arrays, mode, proxy)
    previous = copy.deepcopy(model.search_stats_)
    status = model.search_stats_status_
    native = model.julia_state_stream_.copy()
    prediction = model.predict(arrays[0])
    checkpoint = model.get_pkl_filename().read_bytes()
    sr.jl.seval("S1_BRIDGE_FAIL[] = true")
    try:
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            with pytest.raises(Exception, match="S1 bridge actual search failure"):
                model.fit(*arrays)
        unavailable = [
            w for w in observed if "cannot return search statistics" in str(w.message)
        ]
        assert len(unavailable) == int(mode == "old")
    finally:
        sr.jl.seval("S1_BRIDGE_FAIL[] = false")
    assert len(proxy.calls) == 2 and proxy.calls[-1]["saved_state_present"]
    assert proxy.calls[-1]["statistics_keyword_present"] is (mode == "supported")
    assert model.search_stats_ == previous and model.search_stats_status_ == status
    np.testing.assert_array_equal(model.julia_state_stream_, native)
    np.testing.assert_array_equal(model.predict(arrays[0]), prediction)
    assert model.get_pkl_filename().read_bytes() == checkpoint


def test_actual_completed_search_with_malformed_report_never_retries(
    tmp_path, monkeypatch, actual_backend, arrays
):
    mode, backend = actual_backend
    assert mode == "supported", "Select explicit compatibility cases for the old Core"
    proxy = RecordingSearch(backend)
    monkeypatch.setattr(sr, "SymbolicRegression", proxy)
    model = estimator(tmp_path, return_statistics=True, warm_start=True)
    fit_once(model, arrays, mode, proxy)
    previous = copy.deepcopy(model.search_stats_)
    native = model.julia_state_stream_.copy()
    prediction = model.predict(arrays[0])
    proxy.corrupt_report = True
    with pytest.raises(ValueError, match="schema|statistics"):
        model.fit(*arrays)
    assert len(proxy.calls) == 2 and proxy.calls[-1]["return_statistics"] is True
    assert model.search_stats_ == previous
    assert model.search_stats_status_ == "available"
    np.testing.assert_array_equal(model.julia_state_stream_, native)
    np.testing.assert_array_equal(model.predict(arrays[0]), prediction)
