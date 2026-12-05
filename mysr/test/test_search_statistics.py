"""Search report compatibility without changing the estimator's result stream."""

import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor, sr


def report():
    return {
        "schema_version": 1,
        "scope": "equation_search_invocation",
        "parallelism": "serial",
        "n_outputs": 1,
        "populations": 2,
        "requested_limits": {
            "niterations": 1,
            "timeout_in_seconds": None,
            "max_evals": None,
            "early_stop_condition_enabled": False,
        },
        "stop_reason": "iterations",
        "stop_flags": dict.fromkeys(
            ("loss_threshold", "user_quit", "timeout", "max_evals"),
            False,
        ),
        "iterations_exhausted": True,
        "elapsed_seconds": dict.fromkeys(
            (
                "validation",
                "worker_setup",
                "initialization",
                "initial_population_search",
                "main_search_loop",
                "final_refinement",
                "teardown",
                "output",
                "internal_search_envelope",
            ),
            0.1,
        ),
        "dispatches": {
            "scope": "search_cycles_only",
            "initial_submitted": [[1, 1]],
            "continuation_submitted": [[1, 0]],
            "received": [[1, 1]],
            "uncollected_at_stop": [[1, 0]],
            "uncollected_work_unmeasured": True,
        },
        "reported_evaluations_by_output_population": [[10.0, 20.0]],
        "evaluation_accounting": {
            "basis": "native_received_bookkeeping",
            "optimizer_budget_basis": "scalar_calls_plus_ad_request_proxy",
            "physical_work_complete": False,
        },
    }


def finalization_report():
    value = report()
    value["numerical_finalization"] = {
        "schema_version": 1,
        "scope": "numerical_finalization",
        "rewritten_members": 1,
        "loss_evaluations": 1,
        "declined_members": 0,
        "final_minimum_losses": [0.002],
        "stop_reason_scope": "search_loop",
        "loss_threshold_rechecked": False,
    }
    return value


def test_numerical_finalization_retains_loop_stop_and_received_work():
    value = finalization_report()
    validated = sr._validate_search_statistics(value)
    assert validated == value
    assert validated["reported_evaluations_by_output_population"] == [[10.0, 20.0]]
    assert validated["numerical_finalization"]["loss_evaluations"] == 1
    model = MySRRegressor(return_statistics=True)
    model.search_stats_ = validated
    recovered = pickle.loads(pickle.dumps(model))
    assert recovered.search_stats_ == validated


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema_version", True),
        ("scope", "search_cycles"),
        ("rewritten_members", -1),
        ("rewritten_members", 2),
        ("loss_evaluations", True),
        ("declined_members", -1),
        ("final_minimum_losses", []),
        ("final_minimum_losses", [float("nan")]),
        ("final_minimum_losses", [float("inf")]),
        ("final_minimum_losses", [True]),
        ("stop_reason_scope", "final_model"),
        ("loss_threshold_rechecked", True),
    ],
)
def test_numerical_finalization_rejects_stale_or_malformed_claims(key, value):
    value_report = finalization_report()
    value_report["numerical_finalization"][key] = value
    with pytest.raises(ValueError, match="numerical finalization"):
        sr._validate_search_statistics(value_report)


def test_numerical_finalization_empty_frontier_is_explicit():
    value = finalization_report()
    value["numerical_finalization"].update(
        rewritten_members=0, declined_members=1, final_minimum_losses=[None]
    )
    assert sr._validate_search_statistics(value) == value


@pytest.mark.parametrize("flag", [0, 1, None, "yes", np.bool_(True)])
def test_statistics_flag_requires_bool(flag):
    with pytest.raises(TypeError, match="return_statistics.*bool"):
        MySRRegressor(return_statistics=flag)


def test_statistics_estimator_clone_and_pickle():
    model = MySRRegressor(return_statistics=True)
    assert clone(model).return_statistics is True
    model.search_stats_ = report()
    model.search_stats_status_ = "available"
    recovered = pickle.loads(pickle.dumps(model))
    assert recovered.search_stats_ == model.search_stats_
    assert recovered.search_stats_status_ == "available"


def test_changed_statistics_flag_is_checked_before_fit_work(tmp_path, monkeypatch):
    model = MySRRegressor(output_directory=str(tmp_path / "new"))
    model.set_params(return_statistics=1)

    def unexpected(*args, **kwargs):
        raise AssertionError("Invalid flag reached backend")

    monkeypatch.setattr(model, "_run", unexpected)
    with pytest.raises(TypeError, match="return_statistics.*bool"):
        model.fit(np.arange(8.0).reshape(-1, 1), np.arange(8.0))
    assert not (tmp_path / "new").exists()


def test_disabled_statistics_do_not_probe_backend(monkeypatch):
    class NoAccess:
        def __getattr__(self, name):
            raise AssertionError(f"Default path probed {name}")

    monkeypatch.setattr(sr, "SymbolicRegression", NoAccess())
    assert MySRRegressor()._search_statistics_options() == ({}, "disabled")


def test_old_backend_statistics_fallback(monkeypatch):
    monkeypatch.setattr(sr, "SymbolicRegression", SimpleNamespace())
    with pytest.warns(UserWarning, match="cannot return search statistics") as warnings:
        options, status = MySRRegressor(
            return_statistics=True
        )._search_statistics_options()
    assert len(warnings) == 1
    assert options == {} and status == "backend_unavailable"


def test_new_backend_statistics_capability(monkeypatch):
    calls = []

    def capability():
        calls.append(True)
        return 1

    monkeypatch.setattr(
        sr,
        "SymbolicRegression",
        SimpleNamespace(
            search_statistics_schema_version=capability,
        ),
    )
    assert MySRRegressor(return_statistics=True)._search_statistics_options() == (
        {"return_statistics": True},
        "available",
    )
    assert len(calls) == 1


@pytest.mark.parametrize("version", [True, 0, 2, "1", None])
def test_unknown_backend_statistics_schema_never_falls_back(monkeypatch, version):
    monkeypatch.setattr(
        sr,
        "SymbolicRegression",
        SimpleNamespace(
            search_statistics_schema_version=lambda: version,
        ),
    )
    with pytest.raises(ValueError, match="schema version"):
        MySRRegressor(return_statistics=True)._search_statistics_options()


def test_capability_exception_propagates(monkeypatch):
    def capability():
        raise RuntimeError("probe failed")

    monkeypatch.setattr(
        sr,
        "SymbolicRegression",
        SimpleNamespace(
            search_statistics_schema_version=capability,
        ),
    )
    with pytest.raises(RuntimeError, match="probe failed"):
        MySRRegressor(return_statistics=True)._search_statistics_options()


def test_legacy_checkpoint_statistics_are_explicitly_unavailable():
    state = MySRRegressor().__getstate__()
    for key in (
        "return_statistics", "search_stats_", "search_stats_status_",
        "_search_stats", "_search_stats_status",
    ):
        state.pop(key, None)
    model = MySRRegressor.__new__(MySRRegressor)
    model.__setstate__(state)
    assert model.return_statistics is False
    assert model.search_stats_ is None
    assert model.search_stats_status_ == "legacy_checkpoint"


def test_public_statistics_fields_from_earlier_checkpoint_are_migrated():
    state = MySRRegressor(return_statistics=True).__getstate__()
    state.pop("_search_stats")
    state.pop("_search_stats_status")
    state["search_stats_"] = report()
    state["search_stats_status_"] = "available"
    model = MySRRegressor.__new__(MySRRegressor)
    model.__setstate__(state)
    assert model.search_stats_ == report()
    assert model.search_stats_status_ == "available"
    assert "search_stats_" not in model.__dict__
    assert "search_stats_status_" not in model.__dict__


@pytest.mark.parametrize("roundtrip", ["fresh", "pickle", "clone"])
def test_statistics_do_not_mark_a_fresh_estimator_fitted(roundtrip):
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.estimator_checks import check_no_attributes_set_in_init
    from sklearn.utils.validation import check_is_fitted

    model = MySRRegressor(return_statistics=True)
    if roundtrip == "pickle":
        model = pickle.loads(pickle.dumps(model))
    elif roundtrip == "clone":
        model = clone(model)
    assert model.search_stats_ is None
    assert model.search_stats_status_ == "disabled"
    check_no_attributes_set_in_init("MySRRegressor", model)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)


def test_failed_warm_start_restores_nested_statistics():
    model = MySRRegressor(warm_start=True, return_statistics=True)
    model.julia_state_stream_ = np.array([1, 2], dtype=np.uint8)
    model.search_stats_ = report()
    model.search_stats_status_ = "available"
    before = copy.deepcopy(model.search_stats_)

    @sr._rollback_failed_warm_start
    def failed_fit(self):
        self.search_stats_["dispatches"]["received"][0][0] += 99
        self.search_stats_status_ = "disabled"
        raise RuntimeError("search failed")

    with pytest.raises(RuntimeError, match="search failed"):
        failed_fit(model)
    assert model.search_stats_ == before
    assert model.search_stats_status_ == "available"


def test_statistics_conversion_detaches_python_arrays():
    original = report()
    original["dispatches"]["received"] = np.array([[1, 1]], dtype=np.int64)
    detached = sr._validate_search_statistics(original)
    original["dispatches"]["received"][0, 0] = 99
    assert detached["dispatches"]["received"] == [[1, 1]]
    assert pickle.loads(pickle.dumps(detached)) == report()


def test_julia_statistics_conversion_preserves_matrix_orientation():
    value = sr.jl.seval("""(
        schema_version=1, scope=:equation_search_invocation,
        matrix=[1 2 3; 4 5 6], nested=[[1.0, 2.0], [3.0, 4.0]],
        flag=false, absent=nothing, seconds=0.25,
    )""")
    converted = sr._plain_search_statistics(value)
    assert converted == {
        "schema_version": 1,
        "scope": "equation_search_invocation",
        "matrix": [[1, 2, 3], [4, 5, 6]],
        "nested": [[1.0, 2.0], [3.0, 4.0]],
        "flag": False,
        "absent": None,
        "seconds": 0.25,
    }
    assert pickle.loads(pickle.dumps(converted)) == converted


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 2),
        ("schema_version", True),
        ("scope", "whole_fit"),
        ("n_outputs", 0),
        ("populations", True),
        ("stop_reason", "unknown"),
        ("stop_flags", {"timeout": False}),
        ("iterations_exhausted", 1),
        ("elapsed_seconds", {"output": -1.0}),
        ("evaluation_accounting", {"physical_work_complete": True}),
        ("dispatches", {}),
    ],
)
def test_malformed_statistics_are_errors(field, value):
    statistics = report()
    statistics[field] = value
    with pytest.raises(ValueError, match="statistics|accounting"):
        sr._validate_search_statistics(statistics)


def test_csv_recovery_has_no_statistics(tmp_path):
    (tmp_path / "hall_of_fame.csv").write_text(
        'Complexity,Loss,Equation\n1,0.0,"x0"\n',
    )
    model = MySRRegressor.from_file(
        run_directory=str(tmp_path),
        binary_operators=["+"],
        n_features_in=1,
        return_statistics=True,
    )
    assert model.search_stats_ is None
    assert model.search_stats_status_ == "csv_recovery"


@pytest.mark.parametrize(
    "field,value",
    [
        ("parallelism", "unknown"),
        ("requested_limits", {}),
        ("reported_evaluations_by_output_population", [[float("nan"), 1.0]]),
        ("reported_evaluations_by_output_population", [[1.0]]),
    ],
)
def test_malformed_work_or_configuration_is_rejected(field, value):
    statistics = report()
    statistics[field] = value
    with pytest.raises(ValueError, match="statistics"):
        sr._validate_search_statistics(statistics)


def test_inconsistent_uncollected_counts_are_rejected():
    statistics = report()
    statistics["dispatches"]["uncollected_at_stop"][0][0] = 0
    with pytest.raises(ValueError, match="Inconsistent.*dispatch"):
        sr._validate_search_statistics(statistics)


@pytest.mark.parametrize(
    "algorithm,budget_basis",
    [
        ("BFGS", "scalar_calls_plus_ad_request_proxy"),
        ("LinearBFGS", "scalar_calls_plus_linear_basis_trees_plus_ad_request_proxy"),
        ("LeastSquaresBFGS", "scalar_calls_plus_linear_basis_trees_plus_residual_trees_plus_ad_request_proxy"),
        ("FrontierLeastSquaresBFGS", "scalar_calls_plus_linear_basis_trees_plus_residual_trees_plus_ad_request_proxy"),
    ],
)
def test_actual_native_optimizer_accounting_reports_are_accepted(algorithm, budget_basis):
    # Exercise the real producer without spending a search on each optimizer.
    make_report = sr.jl.seval("""algorithm -> begin
        source = MySRCore.SymbolicRegression
        options = source.Options(;
            binary_operators=[+], unary_operators=[], populations=2,
            optimizer_algorithm=algorithm, verbosity=0, progress=false,
        )
        observer = source.SearchStatisticsObserver(1, 2)
        source._format_search_statistics(
            observer, (;parallelism=:serial, niterations=0), options,
        )
    end""")
    statistics = sr._validate_search_statistics(make_report(algorithm))
    assert statistics["evaluation_accounting"] == {
        "basis": "native_received_bookkeeping",
        "optimizer_budget_basis": budget_basis,
        "physical_work_complete": False,
    }
    assert pickle.loads(pickle.dumps(statistics)) == statistics


@pytest.mark.parametrize("budget_basis", [None, True, 1, [], {}, "", "all_physical_work"])
def test_unknown_optimizer_accounting_is_still_rejected(budget_basis):
    statistics = report()
    statistics["evaluation_accounting"]["optimizer_budget_basis"] = budget_basis
    with pytest.raises(ValueError, match="evaluation accounting"):
        sr._validate_search_statistics(statistics)


@pytest.mark.parametrize(
    "algorithm_budget_basis",
    [
        "scalar_calls_plus_ad_request_proxy",
        "scalar_calls_plus_linear_basis_trees_plus_ad_request_proxy",
        "scalar_calls_plus_linear_basis_trees_plus_residual_trees_plus_ad_request_proxy",
    ],
)
def test_all_optimizer_reports_reject_complete_physical_accounting(algorithm_budget_basis):
    statistics = report()
    statistics["evaluation_accounting"].update(
        optimizer_budget_basis=algorithm_budget_basis, physical_work_complete=True,
    )
    with pytest.raises(ValueError, match="evaluation accounting"):
        sr._validate_search_statistics(statistics)
