# Includes checkpoint compatibility code adapted from PySR 2.0.0-beta.3 for MySR.
"""Private checkpoint encoding and legacy-state migration, without Julia loading."""

from __future__ import annotations

import logging
import warnings
from typing import Any

import pandas as pd

from ._sympy_pickle import _preserve_expression, _restore_expression

_CHECKPOINT_SCHEMA_VERSION = 3
_REMOVED_DIMENSION_PARAMETERS = (
    "X_units",
    "y_units",
    "dimensional_constraint_penalty",
    "dimensionless_constants_only",
)
_LEGACY_DIMENSION_STATE_FIELDS = (
    *_REMOVED_DIMENSION_PARAMETERS,
    "X_units_",
    "y_units_",
)

def encode_checkpoint_state(model: Any, *, logger: logging.Logger) -> dict[str, Any]:
    """Prepare estimator state without mutating its attributes or equation tables."""
    state = model.__dict__
    show_pickle_warning = not (
        "show_pickle_warnings_" in state and not state["show_pickle_warnings_"]
    )
    state_keys_containing_lambdas = ["extra_sympy_mappings", "extra_torch_mappings"]
    for state_key in state_keys_containing_lambdas:
        warn_msg = (
            f"`{state_key}` cannot be pickled and will be removed from the "
            "serialized instance. When loading the model, please redefine "
            f"`{state_key}` at runtime."
        )
        if state[state_key] is not None:
            if show_pickle_warning:
                warnings.warn(warn_msg)
            else:
                logger.debug(warn_msg)
    state_keys_to_clear = [
        *state_keys_containing_lambdas,
        "logger_",
        "_custom_loss_runtime_defined_",
    ]
    pickled_state = {
        key: (None if key in state_keys_to_clear else value)
        for key, value in state.items()
    }
    pickled_state["_checkpoint_schema_version"] = _CHECKPOINT_SCHEMA_VERSION
    pickled_state["_custom_loss_api_version"] = 1
    if ("equations_" in pickled_state) and (
        pickled_state["equations_"] is not None
    ):
        pickled_state["output_torch_format"] = False
        pickled_state["output_jax_format"] = False
        unpicklable_columns = ["jax_format", "torch_format"]
        if model._has_julia_backed_equations():
            # Live Julia objects cannot be unpickled in a fresh process
            # before their Julia definitions exist; these columns are
            # rebuilt from `julia_state_` via `refresh()`.
            unpicklable_columns += ["julia_expression", "lambda_format"]
        if model.nout_ == 1:
            pickled_columns = ~pickled_state["equations_"].columns.isin(
                unpicklable_columns
            )
            pickled_state["equations_"] = (
                pickled_state["equations_"].loc[:, pickled_columns].copy()
            )
        else:
            pickled_columns = [
                ~dataframe.columns.isin(unpicklable_columns)
                for dataframe in pickled_state["equations_"]
            ]
            pickled_state["equations_"] = [
                dataframe.loc[:, signle_pickled_columns]
                for dataframe, signle_pickled_columns in zip(
                    pickled_state["equations_"], pickled_columns
                )
            ]
        frames = (
            [pickled_state["equations_"]]
            if model.nout_ == 1
            else pickled_state["equations_"]
        )
        for frame in frames:
            if "sympy_format" in frame:
                frame["sympy_format"] = frame["sympy_format"].map(
                    _preserve_expression
                )
    return pickled_state


def decode_checkpoint_state(state: dict[str, Any]) -> dict[str, Any]:
    """Migrate a copied state; callers publish it only after all checks succeed."""
    state = state.copy()
    state.setdefault("model_selection_loss_tolerance", 0.0)
    state.setdefault("return_statistics", False)
    old_statistics = state.pop("search_stats_", None)
    old_statistics_status = state.pop("search_stats_status_", "legacy_checkpoint")
    state.setdefault("_search_stats", old_statistics)
    state.setdefault("_search_stats_status", old_statistics_status)
    state.setdefault("rnn_gpsr_seed_strategy", "legacy")
    state.setdefault("rnn_gpsr_diversity_fraction", 0.25)
    state.setdefault("search_surrogate_stages", ("offspring",))
    state.setdefault("search_surrogate_parent_mode", "current_surrogate")
    state.setdefault("search_surrogate_parent_max_samples", 128)
    state.setdefault("search_surrogate_parent_max_bytes", 67108864)
    # Denoising stored no fitted transform used for prediction. Discard its
    # old switch; future fits always use the targets supplied by the caller.
    state.pop("denoise", None)
    state.pop("Xresampled", None)
    legacy_dimensions = [
        state.pop(name, None) for name in _LEGACY_DIMENSION_STATE_FIELDS
    ]
    if any(value is not None for value in legacy_dimensions):
        # Stored expressions remain usable, but removed unit/soft-penalty
        # settings have no equivalent search contract. Never silently
        # resume them under a different formula_type dimensional policy.
        state["_legacy_dimension_configuration_"] = True
    old_default_mutations = state.pop("default_mutations", None)
    old_mutations = state.pop("mutations", None)
    old_default_plugins = state.pop("default_plugins", None)
    old_plugins = state.pop("plugins", None)
    if (
        old_default_mutations is not None
        or old_default_plugins is not None
        or bool(old_mutations)
        or bool(old_plugins)
    ):
        # Keep the serialized model for prediction/export, but never resume
        # a different search after silently discarding object configuration.
        state["_legacy_search_extensions_"] = True
    schema_version = state.pop("_checkpoint_schema_version", None)
    loss_api_version = state.pop("_custom_loss_api_version", None)
    old_elementwise = state.pop("elementwise_loss", None)
    old_expression_loss = state.pop("loss_function_expression", None)
    if loss_api_version is None:
        if old_expression_loss is not None:
            state["loss_function"] = old_expression_loss
        elif old_elementwise is not None:
            state["loss_function"] = f"""
                let loss = ({old_elementwise})
                    function (expression, dataset, options)
                        prediction, valid = eval_tree_array(expression, dataset.X, options)
                        valid || return Inf
                        if dataset.weights === nothing
                            return sum(loss.(prediction, dataset.y)) / dataset.n
                        elseif loss isa Function
                            return sum(loss.(prediction, dataset.y, dataset.weights)) / sum(dataset.weights)
                        else
                            return sum(loss.(prediction, dataset.y) .* dataset.weights) / sum(dataset.weights)
                        end
                    end
                end
                """
            state["_legacy_loss_migration_source_"] = state["loss_function"]
        elif state.get("loss_function") is not None:
            old_objective = state["loss_function"]
            state["loss_function"] = f"""
                let objective = ({old_objective})
                    (expression, dataset, options) ->
                        MySRCore.SymbolicRegression.LossFunctionsModule.evaluator(
                            objective, get_tree(expression), dataset, options, nothing)
                end
                """
            state["_legacy_loss_migration_source_"] = state["loss_function"]
    if (
        state.pop("type_spec", None) is not None
        or state.pop("_type_spec_runtime_definition_", None) is not None
    ):
        raise ValueError(
            "Custom-value TypeSpec checkpoints are no longer supported by the Python frontend."
        )
    old_operators = state.pop("operators", None)
    if old_operators is not None:
        if any(
            arity not in (1, 2) and values
            for arity, values in old_operators.items()
        ):
            raise ValueError(
                "Numeric checkpoints with operators of arity above two are no longer supported."
            )
        state["binary_operators"] = old_operators.get(2, [])
        state["unary_operators"] = old_operators.get(1, [])
    old_groups = state.pop("population_profile_groups", None)
    old_receiver = state.pop("afe_profile", None)
    if old_groups is not None:
        state["population_profiles"] = [
            dict(
                profile,
                afe=bool(
                    state.get("auto_feature_engineering", False)
                    and profile["name"] == old_receiver
                ),
            )
            for profile in old_groups
        ]
    elif state.get("population_profiles") is not None and any(
        "share" not in profile for profile in state["population_profiles"]
    ):
        # Per-population priors cannot always collapse into unique groups.
        # The serialized Julia state still permits prediction and export.
        state["_legacy_profile_configuration_"] = True
        state["population_profiles"] = None
    state.setdefault("exponent_mode", None)
    state.setdefault("semantic_backprop", None)
    state.setdefault("weight_semantic_backprop", 0.0)
    state.setdefault("weight_semantic_crossover", 0.0)
    state.setdefault("migration_intra_profile_weight", 0.6)
    state.setdefault("migration_inter_profile_weight", 0.4)
    state.setdefault("exponent_range", None)
    state.setdefault("exponent_max_denominator", None)
    state.setdefault("parent_selection_diagnostic_", None)
    state.setdefault("feature_sampling", "uniform")
    state.setdefault("operator_generation_weights", None)
    state.setdefault("operator_generation_exploration", 0.2)
    state.setdefault("feature_sampling_report_", None)
    old_selection_report = state.pop("feature_selection_report_", None)
    state.setdefault("_feature_selection_report", old_selection_report)
    if schema_version != _CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported MySR checkpoint schema: "
            f"expected {_CHECKPOINT_SCHEMA_VERSION}, found {schema_version!r}."
        )
    equations = state.get("equations_")
    if equations is not None:
        frames = equations if isinstance(equations, list) else [equations]
        restored_frames = []
        for frame in frames:
            if isinstance(frame, pd.DataFrame) and "sympy_format" in frame:
                frame = frame.copy()
                frame["sympy_format"] = frame["sympy_format"].map(
                    _restore_expression
                )
            restored_frames.append(frame)
        state["equations_"] = (
            restored_frames if isinstance(equations, list) else restored_frames[0]
        )
    return state
