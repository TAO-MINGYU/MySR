"""Checkpoint state contracts that require no fit or Julia-state deserialization."""

import copy
import logging
import pickle
import warnings

import pandas as pd
import pytest
import sympy as sp

from mysr import ExpressionSpec, MySRRegressor, TemplateExpressionSpec


@pytest.mark.parametrize("private_value", [None, {"source": "current"}])
def test_current_checkpoint_fields_win_over_legacy_aliases(private_value):
    streams = {
        "julia_state_stream_": b"opaque state",
        "julia_options_stream_": b"opaque options",
    }
    unknown = {"preserved": object()}
    private_status = None if private_value is None else "current_status"
    state = {
        "_checkpoint_schema_version": 3,
        "_custom_loss_api_version": 1,
        "_search_stats": private_value,
        "_search_stats_status": private_status,
        "_feature_selection_report": private_value,
        "search_stats_": {"source": "legacy"},
        "search_stats_status_": "legacy_status",
        "feature_selection_report_": {"source": "legacy"},
        "operator_generation_weights": None,
        "unknown_metadata": unknown,
        **streams,
    }
    original = state.copy()
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)

    assert restored._search_stats is private_value
    assert restored._search_stats_status is private_status
    assert restored._feature_selection_report is private_value
    assert restored.operator_generation_weights is None
    assert restored.unknown_metadata is unknown
    for key, value in streams.items():
        assert restored.__dict__[key] is value
    assert not {
        "search_stats_", "search_stats_status_", "feature_selection_report_"
    } & restored.__dict__.keys()
    assert state == original


@pytest.mark.parametrize(
    "changes,expected",
    [
        (
            {"_checkpoint_schema_version": 2},
            "Unsupported MySR checkpoint schema: expected 3, found 2.",
        ),
        (
            {"_checkpoint_schema_version": None},
            "Unsupported MySR checkpoint schema: expected 3, found None.",
        ),
        (
            {"_checkpoint_schema_version": 2, "operators": {3: ["muladd"]}},
            "Numeric checkpoints with operators of arity above two are no longer supported.",
        ),
        (
            {
                "_checkpoint_schema_version": 2,
                "operators": {3: ["muladd"]},
                "type_spec": "unsupported",
            },
            "Custom-value TypeSpec checkpoints are no longer supported by the Python frontend.",
        ),
    ],
)
def test_rejected_checkpoint_is_atomic_and_preserves_error_priority(changes, expected):
    state = {
        "_checkpoint_schema_version": 3,
        "elementwise_loss": "(prediction, target) -> abs(prediction - target)",
        "operators": {1: ["sin"], 2: ["+"]},
        "unknown_metadata": {"keep": [1, 2]},
        **changes,
    }
    original = copy.deepcopy(state)
    restored = MySRRegressor.__new__(MySRRegressor)
    sentinel = object()
    restored.__dict__.update(retained=sentinel, loss_function="unchanged")

    with pytest.raises(ValueError) as error:
        restored.__setstate__(state)

    assert str(error.value) == expected
    assert restored.__dict__ == {"retained": sentinel, "loss_function": "unchanged"}
    assert state == original


@pytest.mark.parametrize("modern_loss_api", [False, True])
def test_loss_source_precedence_preserves_modern_or_expression_objective(
    modern_loss_api,
):
    current = "(expression, dataset, options) -> 41"
    expression_objective = "(expression, dataset, options) -> 17"
    state = {
        "_checkpoint_schema_version": 3,
        "loss_function": current,
        "loss_function_expression": expression_objective,
        "elementwise_loss": "(prediction, target) -> 99",
    }
    if modern_loss_api:
        state["_custom_loss_api_version"] = 1
    original = state.copy()
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)

    expected = current if modern_loss_api else expression_objective
    assert restored.loss_function == expected
    assert "elementwise_loss" not in restored.__dict__
    assert "loss_function_expression" not in restored.__dict__
    assert state == original


@pytest.mark.parametrize("template", [False, True])
def test_multioutput_encoding_keeps_original_tables_and_only_drops_runtime_columns(
    template,
):
    spec = (
        TemplateExpressionSpec(expressions=["f"], variable_names=["x"], combine="f(x)")
        if template else ExpressionSpec()
    )
    model = MySRRegressor(expression_spec=spec)
    model.nout_ = 2
    x = sp.Symbol("x")
    expression = sp.sympify("(x + 1.0e16) - 1.0e16", locals={"x": x}, evaluate=False)
    frames = [pd.DataFrame({
        "complexity": [3], "loss": [0.25], "sympy_format": [expression],
        "lambda_format": ["ordinary callable metadata"],
        "julia_expression": ["live expression metadata"],
        "jax_format": [object()], "torch_format": [object()],
    }) for _ in range(2)]
    originals = [frame.copy(deep=True) for frame in frames]
    model.equations_ = frames
    model.logger_ = object()

    state = model.__getstate__()
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    expected_columns = {"complexity", "loss", "sympy_format"}
    if not template:
        expected_columns |= {"lambda_format", "julia_expression"}
    assert state["logger_"] is None and model.logger_ is not None
    for original, frame, encoded, decoded in zip(
        originals, frames, state["equations_"], restored.equations_
    ):
        pd.testing.assert_frame_equal(frame, original)
        assert frame.loc[0, "sympy_format"] is expression
        assert set(encoded.columns) == expected_columns
        assert set(decoded.columns) == expected_columns
        assert encoded is not frame and decoded is not encoded
        assert not isinstance(encoded.loc[0, "sympy_format"], sp.Basic)
        assert sp.srepr(decoded.loc[0, "sympy_format"]) == sp.srepr(expression)
    assert type(pickle.loads(pickle.dumps(MySRRegressor()))) is MySRRegressor
    assert MySRRegressor.__module__ == "mysr.sr"


@pytest.mark.parametrize("show_warnings", [True, False])
def test_mapping_warning_policy_keeps_message_and_input_mappings(show_warnings, caplog):
    mapping = {"custom": sp.sin}
    model = MySRRegressor(extra_sympy_mappings=mapping)
    model.show_pickle_warnings_ = show_warnings
    message = (
        "`extra_sympy_mappings` cannot be pickled and will be removed from the "
        "serialized instance. When loading the model, please redefine "
        "`extra_sympy_mappings` at runtime."
    )
    with caplog.at_level(logging.DEBUG, logger="mysr.sr"):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            state = model.__getstate__()
    if show_warnings:
        assert [(str(item.message), item.category) for item in captured] == [
            (message, UserWarning)
        ]
    else:
        assert not captured
        assert message in caplog.messages
    assert state["extra_sympy_mappings"] is None
    assert model.extra_sympy_mappings is mapping
