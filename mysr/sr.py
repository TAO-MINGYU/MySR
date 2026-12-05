# Modified from PySR 2.0.0-beta.3 for MySR.
"""Define the MySRRegressor scikit-learn interface."""

from __future__ import annotations

import copy
import logging
import os
import pickle as pkl
import re
import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import wraps
from io import StringIO
from multiprocessing import cpu_count
from numbers import Real
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from numpy import ndarray
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, MultiOutputMixin, RegressorMixin
from sklearn.utils import check_array, check_consistent_length, check_random_state
from sklearn.utils.validation import (
    _check_feature_names_in,  # type: ignore
    check_is_fitted,
)

from ._model_selection import select_simplicity, validate_loss_tolerance
from ._profile_options import attach_profile_search_controls, compile_profile_groups
from ._checkpoint import (
    _CHECKPOINT_SCHEMA_VERSION as _CHECKPOINT_SCHEMA_VERSION,
    _LEGACY_DIMENSION_STATE_FIELDS as _LEGACY_DIMENSION_STATE_FIELDS,
    _REMOVED_DIMENSION_PARAMETERS,
    decode_checkpoint_state as _decode_checkpoint_state,
    encode_checkpoint_state as _encode_checkpoint_state,
)
from .afe_profile import (
    build_feature_scope,
    generated_feature_profile,
    normalize_profiles,
    resolve_profile_feature_affinities,
    validate_profile_features,
)
from .deprecated import DEPRECATED_KWARGS
from .dimensions import (
    DIMENSION_BASIS,
    DimensionVector,
    _looks_like_vector,
    normalize_input_dimensions,
    normalize_output_dimensions,
)
from .exponent_policy import build_exponent_policy
from .export_latex import (
    sympy2latex,
    sympy2latextable,
    sympy2multilatextable,
    with_preamble,
)
from .export_sympy import assert_valid_sympy_symbol
from .expression_specs import (
    AbstractExpressionSpec,
    ExpressionSpec,
    TemplateExpressionSpec,
)
from .feat_engine import FeatureEngineeringEnsemble, _fit_feature_engines
from .feature_engineering import (
    FeatureComplexitySpec,
    FeatureDimensionSpec,
    FeatureEngineeringConfig,
    coerce_feature_engineering_config,
)
from .feature_selection import (
    _feature_selection_weights,
    _fit_feature_selection,
    validate_select_k_features,
)
from .feature_sampling import fit_feature_sampling, validate_feature_sampling
from .operator_generation import (
    attach_operator_generation,
    normalize_generation_exploration,
    normalize_generation_weights,
)
from .julia_extensions import load_required_packages
from .julia_helpers import (
    _escape_filename,
    _load_cluster_manager,
    jl_array,
    jl_deserialize,
    jl_is_function,
    jl_named_tuple,
    jl_serialize,
)
from .julia_import import AnyValue, SymbolicRegression, VectorValue, jl
from .logger_specs import AbstractLoggerSpec
from .migration import attach_migration_options, validate_migration_weights
from .mutations import _LEGACY_MUTATION_PARAMETERS
from .semantic import attach_semantic_options, validate_semantic_options
from .utils import (
    ArrayLike,
    PathLike,
    _preprocess_julia_floats,
    _safe_check_feature_names_in,
    _subscriptify,
    _suggest_keywords,
)

try:
    from sklearn.utils.validation import validate_data

    OLD_SKLEARN = False
except ImportError:
    OLD_SKLEARN = True

ALREADY_RAN = False

_LOSS_PRESETS = {
    "default",
    "l1",
    "l2",
    "huber",
    "pseudo_huber",
    "log_cosh",
    "gaussian_nll",
    "asymmetric_gaussian_nll",
    "asymmetric_huber",
    "asymmetric_pseudo_huber",
    "asymmetric_student_t_nll",
}
_ASYMMETRIC_LOSS_PRESETS = {
    "asymmetric_gaussian_nll",
    "asymmetric_huber",
    "asymmetric_pseudo_huber",
    "asymmetric_student_t_nll",
}

mysr_logger = logging.getLogger(__name__)


def _plain_search_statistics(value: Any) -> Any:
    """Detach the versioned backend report from live Julia objects."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, np.generic):
        return _plain_search_statistics(value.item())
    if isinstance(value, Mapping):
        return {str(key): _plain_search_statistics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_search_statistics(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain_search_statistics(value.tolist())
    if jl.isa(value, jl.NamedTuple):
        return {
            str(key): _plain_search_statistics(getattr(value, str(key)))
            for key in jl.keys(value)
        }
    if jl.isa(value, jl.Symbol):
        return str(value)
    if jl.isa(value, jl.AbstractArray):
        return _plain_search_statistics(np.asarray(value).tolist())
    raise TypeError("Unsupported value in backend search statistics")


def _validate_search_statistics(value: Any) -> dict[str, Any]:
    statistics = _plain_search_statistics(value)
    required = {
        "schema_version",
        "scope",
        "parallelism",
        "n_outputs",
        "populations",
        "requested_limits",
        "stop_reason",
        "stop_flags",
        "iterations_exhausted",
        "elapsed_seconds",
        "dispatches",
        "reported_evaluations_by_output_population",
        "evaluation_accounting",
    }
    if not isinstance(statistics, dict) or not required <= statistics.keys():
        raise ValueError("Malformed backend search statistics report")
    if (
        type(statistics["schema_version"]) is not int
        or statistics["schema_version"] != 1
    ):
        raise ValueError("Unsupported backend search statistics schema")
    if statistics["scope"] != "equation_search_invocation":
        raise ValueError("Unknown backend search statistics scope")
    if statistics["parallelism"] not in {"serial", "multithreading", "multiprocessing"}:
        raise ValueError("Invalid search statistics parallelism")
    for name in ("n_outputs", "populations"):
        if type(statistics[name]) is not int or statistics[name] < 1:
            raise ValueError(f"Invalid search statistics {name}")
    if statistics["stop_reason"] not in {
        "loss_threshold",
        "user_quit",
        "timeout",
        "max_evals",
        "iterations",
    }:
        raise ValueError("Invalid search statistics stop reason")
    flags = statistics["stop_flags"]
    if (
        not isinstance(flags, dict)
        or set(flags)
        != {
            "loss_threshold",
            "user_quit",
            "timeout",
            "max_evals",
        }
        or any(type(flag) is not bool for flag in flags.values())
    ):
        raise ValueError("Invalid search statistics stop flags")
    if type(statistics["iterations_exhausted"]) is not bool:
        raise ValueError("Invalid search statistics iteration flag")
    limits = statistics["requested_limits"]
    if not isinstance(limits, dict) or (
        type(limits.get("niterations")) is not int
        or limits["niterations"] < 0
        or type(limits.get("early_stop_condition_enabled")) is not bool
        or any(
            name not in limits
            or (
                limits[name] is not None
                and (
                    type(limits[name]) not in (int, float)
                    or not np.isfinite(limits[name])
                )
            )
            for name in ("timeout_in_seconds", "max_evals")
        )
    ):
        raise ValueError("Invalid search statistics requested limits")
    times = statistics["elapsed_seconds"]
    phases = {
        "validation",
        "worker_setup",
        "initialization",
        "initial_population_search",
        "main_search_loop",
        "final_refinement",
        "teardown",
        "output",
        "internal_search_envelope",
    }
    if (
        not isinstance(times, dict)
        or not phases <= times.keys()
        or any(
            type(times[name]) not in (float, int)
            or not np.isfinite(times[name])
            or times[name] < 0
            for name in phases
        )
    ):
        raise ValueError("Invalid search statistics phase times")
    accounting = statistics["evaluation_accounting"]
    if not isinstance(accounting, dict) or (
        accounting.get("basis") != "native_received_bookkeeping"
        or accounting.get("optimizer_budget_basis")
        not in (
            "scalar_calls_plus_ad_request_proxy",
            "scalar_calls_plus_linear_basis_trees_plus_ad_request_proxy",
            "scalar_calls_plus_linear_basis_trees_plus_residual_trees_plus_ad_request_proxy",
        )
        or accounting.get("physical_work_complete") is not False
    ):
        raise ValueError("Unknown search statistics evaluation accounting")
    dispatches = statistics["dispatches"]
    if (
        not isinstance(dispatches, dict)
        or dispatches.get("scope") != "search_cycles_only"
    ):
        raise ValueError("Invalid search statistics dispatch scope")
    nout, populations = statistics["n_outputs"], statistics["populations"]
    for name in (
        "initial_submitted",
        "continuation_submitted",
        "received",
        "uncollected_at_stop",
    ):
        matrix = dispatches.get(name)
        if (
            not isinstance(matrix, list)
            or len(matrix) != nout
            or any(
                not isinstance(row, list)
                or len(row) != populations
                or any(type(count) is not int or count < 0 for count in row)
                for row in matrix
            )
        ):
            raise ValueError(f"Invalid search statistics dispatch counts: {name}")
    if type(dispatches.get("uncollected_work_unmeasured")) is not bool:
        raise ValueError("Invalid search statistics uncollected work flag")
    for j in range(nout):
        for i in range(populations):
            uncollected = (
                dispatches["initial_submitted"][j][i]
                + dispatches["continuation_submitted"][j][i]
                - dispatches["received"][j][i]
            )
            if uncollected != dispatches["uncollected_at_stop"][j][i]:
                raise ValueError("Inconsistent search statistics dispatch counts")
    evaluations = statistics["reported_evaluations_by_output_population"]
    if (
        not isinstance(evaluations, list)
        or len(evaluations) != nout
        or any(
            not isinstance(row, list)
            or len(row) != populations
            or any(
                type(count) not in (int, float) or not np.isfinite(count) or count < 0
                for count in row
            )
            for row in evaluations
        )
    ):
        raise ValueError("Invalid search statistics reported evaluations")
    finalization = statistics.get("numerical_finalization")
    if finalization is not None:
        if (
            not isinstance(finalization, dict)
            or type(finalization.get("schema_version")) is not int
            or finalization["schema_version"] != 1
            or finalization.get("scope") != "numerical_finalization"
            or finalization.get("stop_reason_scope") != "search_loop"
            or finalization.get("loss_threshold_rechecked") is not False
            or any(
                type(finalization.get(name)) is not int or finalization[name] < 0
                for name in ("rewritten_members", "loss_evaluations", "declined_members")
            )
        ):
            raise ValueError("Invalid numerical finalization statistics")
        losses = finalization.get("final_minimum_losses")
        if (
            finalization["rewritten_members"] > finalization["loss_evaluations"]
            or not isinstance(losses, list)
            or len(losses) != nout
            or any(
                loss is not None
                and (type(loss) not in (int, float) or not np.isfinite(loss))
                for loss in losses
            )
        ):
            raise ValueError("Invalid numerical finalization losses or counts")
    return statistics


def _process_constraints(
    operators: dict[int, list[str]],
    constraints: dict[str, int | tuple[int, ...]],
    *,
    constant_exponents: bool = False,
) -> dict[str, int | tuple[int, ...]]:
    constraints = constraints.copy()

    for arity, op_list in operators.items():
        for op in op_list:
            if op not in constraints:
                if arity == 1:
                    # Unary operators get complexity -1
                    constraints[op] = -1
                else:
                    # Multi-arity operators (arity >= 2)
                    if op in ["^", "pow"] and not constant_exponents:
                        # Warn user that they should set up constraints
                        warnings.warn(
                            "You are using the `^` operator, but have not set up `constraints` for it. "
                            "This may lead to overly complex expressions. "
                            "One typical constraint is to use `constraints={..., '^': (-1, 1)}`, which "
                            "will allow arbitrary-complexity base (-1) but only powers such as "
                            "a constant or variable (1). "
                            "For more tips, please see https://ai.damtp.cam.ac.uk/pysr/tuning/"
                        )
                    # Create default constraint tuple with -1 for each argument
                    constraints[op] = tuple([-1] * arity)

            # Apply arity-specific validation for existing constraints
            if isinstance(constraints[op], tuple):
                constraint_tuple = cast(tuple[int, ...], constraints[op])
                # Validate that constraint tuple length matches operator arity
                if len(constraint_tuple) != arity:
                    raise ValueError(
                        f"Operator '{op}' has arity {arity} but constraint tuple has "
                        f"length {len(constraint_tuple)}. Expected tuple of length {arity}."
                    )

                # Apply operator-specific rules (only for binary operators for now)
                if arity == 2:
                    if op in ["plus", "sub", "+", "-"]:
                        if constraint_tuple[0] != constraint_tuple[1]:
                            raise NotImplementedError(
                                "You need equal constraints on both sides for - and +, "
                                "due to simplification strategies."
                            )
                    elif op in ["mult", "*"]:
                        # Make sure the complex expression is in the left side.
                        if constraint_tuple[0] == -1:
                            continue
                        if (
                            constraint_tuple[1] == -1
                            or constraint_tuple[0] < constraint_tuple[1]
                        ):
                            constraints[op] = (constraint_tuple[1], constraint_tuple[0])
    return constraints


def _maybe_create_inline_operators(
    operators: dict[int, list[str]],
    extra_sympy_mappings: dict[str, Callable] | None,
    supports_sympy: bool,
) -> dict[int, list[str]]:
    operators = {arity: op_list.copy() for arity, op_list in operators.items()}

    for op_list in operators.values():
        for i, op in enumerate(op_list):
            is_user_defined_operator = "(" in op

            if is_user_defined_operator:
                function = jl.seval(op)
                if not jl_is_function(function):
                    raise ValueError(
                        "Custom operator definitions must evaluate to a Julia function."
                    )
                function_name = str(jl.Base.nameof(function))
                if not re.match(r"^[a-zA-Z0-9_]+$", function_name):
                    raise ValueError(
                        "Custom operators must define a named Julia function whose name "
                        "contains only alphanumeric characters, numbers, and underscores."
                    )
                missing_sympy_mapping = (
                    extra_sympy_mappings is None
                    or function_name not in extra_sympy_mappings
                )
                if missing_sympy_mapping and supports_sympy:
                    raise ValueError(
                        f"Custom function {function_name} is not defined in `extra_sympy_mappings`. "
                        "You can define it with, "
                        "e.g., `model.set_params(extra_sympy_mappings={'inv': lambda x: 1/x})`, where "
                        "`lambda x: 1/x` is a valid SymPy function defining the operator. "
                        "You can also define these at initialization time."
                    )
                op_list[i] = function_name
    return operators


def _create_julia_operators_and_loss_functions(
    operators: dict[int, list[str]],
    extra_sympy_mappings: dict[str, Callable] | None,
    supports_sympy: bool,
    loss_function: str | None,
) -> tuple[dict[int, list[str]], AnyValue | None]:
    operators = _maybe_create_inline_operators(
        operators=operators,
        extra_sympy_mappings=extra_sympy_mappings,
        supports_sympy=supports_sympy,
    )

    custom_objective = None
    if loss_function is not None:
        custom_objective = jl.seval(loss_function)
        _validate_custom_objective(custom_objective)
    return operators, custom_objective


def _check_unique_feature_names(names) -> None:
    if not pd.Index(names).is_unique:
        raise ValueError(
            "Feature names must be unique, including after replacing spaces "
            "with underscores. Rename duplicate columns or variable_names."
        )


def _check_assertions(
    X,
    use_custom_variable_names,
    variable_names,
    complexity_of_variables,
    weights,
    y,
    X_dimensions,
    y_dimensions,
    supports_sympy,
):
    # Check for potential errors before they happen
    assert len(X.shape) == 2
    assert len(y.shape) in [1, 2]
    assert X.shape[0] == y.shape[0]
    if weights is not None:
        assert weights.shape == y.shape
        assert X.shape[0] == weights.shape[0]
    if use_custom_variable_names:
        if len(variable_names) != X.shape[1]:
            raise ValueError("`variable_names` must contain one name per feature.")
        _check_unique_feature_names(variable_names)
        # Check none of the variable names are function names:
        for var_name in variable_names:
            # Check if alphanumeric only:
            if not re.match(r"^[₀₁₂₃₄₅₆₇₈₉a-zA-Z0-9_]+$", var_name):
                raise ValueError(
                    f"Invalid variable name {var_name}. "
                    "Only alphanumeric characters, numbers, "
                    "and underscores are allowed."
                )
            if supports_sympy:
                assert_valid_sympy_symbol(var_name)
    if (
        isinstance(complexity_of_variables, list)
        and len(complexity_of_variables) != X.shape[1]
    ):
        raise ValueError(
            "The number of elements in `complexity_of_variables` must equal the number of features in `X`."
        )
    if X_dimensions is not None:
        if isinstance(X_dimensions, Mapping) or _looks_like_vector(X_dimensions):
            valid_x_dimensions = X.shape[1] == 1
        else:
            valid_x_dimensions = len(X_dimensions) == X.shape[1]
        if not valid_x_dimensions:
            raise ValueError(
                "The number of dimensions in `X_dimensions` must equal the number of features in `X`."
            )
    if y_dimensions is not None:
        good_y_dimensions = False
        if isinstance(y_dimensions, Mapping) or _looks_like_vector(y_dimensions):
            good_y_dimensions = len(y.shape) == 1 or y.shape[1] == 1
        else:
            try:
                expected_outputs = 1 if len(y.shape) == 1 else y.shape[1]
                good_y_dimensions = len(y_dimensions) == expected_outputs
            except TypeError:
                good_y_dimensions = False
        if not good_y_dimensions:
            raise ValueError(
                "The number of dimensions in `y_dimensions` must equal the number of output features in `y`."
            )


def _validate_custom_objective(custom_objective) -> None:
    """Validate the sole public custom-objective contract without executing it."""
    if not jl_is_function(custom_objective):
        raise ValueError("`loss_function` must evaluate to a callable Julia function.")

    methods = jl.collect(jl.methods(custom_objective))

    def _accepts_npos(m, npos: int) -> bool:
        # nargs counts the function itself and, for varargs, the trailing tuple.
        required_npos = int(m.nargs) - 1 - int(bool(m.isva))
        if bool(m.isva):
            return required_npos <= npos
        return required_npos == npos

    if not any(_accepts_npos(m, n) for m in methods for n in (3, 4)):
        raise ValueError(
            "`loss_function` must accept (expression, dataset, options) or "
            "(expression, dataset, options, idx). Evaluate predictions with "
            "eval_tree_array(expression, dataset.X, options), then return a scalar loss."
        )


def _align_legacy_loss_options(old_options, new_options):
    """Translate only the equivalent legacy loss hooks before compatibility checks."""
    return jl.seval("""
        function align_legacy_loss_options(old, new)
            names = fieldnames(typeof(old))
            values = if :base in names
                new_base = hasfield(typeof(new), :base) ? getfield(new, :base) : new
                map(names) do name
                    name === :base ? align_legacy_loss_options(getfield(old, :base), new_base) :
                        getfield(old, name)
                end
            else
                map(names) do name
                    name in (:elementwise_loss, :loss_function, :loss_function_expression) ?
                        getproperty(new, name) : getfield(old, name)
                end
            end
            return typeof(old)(values...)
        end
    """)(old_options, new_options)


def _validate_export_mappings(extra_jax_mappings, extra_torch_mappings):
    # It is expected extra_jax/torch_mappings will be updated after fit.
    # Thus, validation is performed here instead of in _validate_init_params
    if extra_jax_mappings is not None:
        for value in extra_jax_mappings.values():
            if not isinstance(value, str):
                raise ValueError(  # noqa: TRY004 - preserve public validation API
                    "extra_jax_mappings must have keys that are strings! "
                    "e.g., {sympy.sqrt: 'jnp.sqrt'}."
                )
    if extra_torch_mappings is not None:
        for value in extra_torch_mappings.values():
            if not callable(value):
                raise ValueError(  # noqa: TRY004 - preserve public validation API
                    "extra_torch_mappings must be callable functions! "
                    "e.g., {sympy.sqrt: torch.sqrt}."
                )


# Class validation constants
VALID_OPTIMIZER_ALGORITHMS = ["BFGS", "NelderMead", "LinearBFGS", "LeastSquaresBFGS", "FrontierLeastSquaresBFGS"]

_WARM_START_MUTABLE_STATE = (
    "equations_",
    "equation_file_contents_",
    "julia_state_stream_",
    "julia_options_stream_",
    "selection_mask_",
    "_feature_selection_report",
    "feature_sampling_report_",
    "_profile_raw_feature_names_",
    "feature_names_in_",
    "display_feature_names_in_",
    "complexity_of_variables_",
    "feature_affinity_",
    "X_dimensions_",
    "y_dimensions_",
    "rnn_gpsr_initialization_report_",
    "rnn_gpsr_diagnostics_",
    "search_stats_",
    "search_stats_status_",
    "_search_stats",
    "_search_stats_status",
)


def _rollback_failed_warm_start(
    fit_method: Callable[..., Any],
) -> Callable[..., Any]:
    @wraps(fit_method)
    def wrapped(self, *args, **kwargs):
        previous_state = None
        previous_streams = {}
        fitted = (
            getattr(self, "julia_state_stream_", None) is not None
            or getattr(self, "equations_", None) is not None
        )
        selecting = (
            self.select_k_features is not None
            or getattr(self, "selection_mask_", None) is not None
        )
        if fitted and (self.warm_start or selecting):
            previous_state = self.__dict__.copy()
            previous_streams = {
                name: previous_state[name]
                for name in ("julia_state_stream_", "julia_options_stream_")
                if name in previous_state
            }
            for name in _WARM_START_MUTABLE_STATE:
                if name in previous_state:
                    previous_state[name] = copy.deepcopy(previous_state[name])
        try:
            return fit_method(self, *args, **kwargs)
        except BaseException:
            if previous_state is not None:
                # Keep unchanged byte streams owned by the fitted model. If a
                # failing operation mutated one in place, restore its snapshot.
                for name, original in previous_streams.items():
                    if np.array_equal(original, previous_state[name]):
                        previous_state[name] = original
                self.__dict__.clear()
                self.__dict__.update(previous_state)
            raise

    return wrapped


@dataclass
class _DynamicallySetParams:
    """Defines some parameters that are set at runtime."""

    operators: dict[int, list[str]]
    maxdepth: int
    constraints: dict[str, int | tuple[int, ...]]
    batch_size: int | None
    update_verbosity: int
    progress: bool
    warmup_maxsize_by: float


class MySRRegressor(MultiOutputMixin, RegressorMixin, BaseEstimator):
    """
    High-performance symbolic regression algorithm.

    This is the scikit-learn interface for SymbolicRegression.jl.
    This model will automatically search for equations which fit
    a given dataset subject to a particular loss and set of
    constraints.

    Most default parameters have been tuned over several example equations,
    but you should adjust `niterations`, `binary_operators`, `unary_operators`
    to your requirements. You can view more detailed explanations of the options
    on the [options page](https://ai.damtp.cam.ac.uk/pysr/options) of the
    documentation.

    Parameters
    ----------
    model_selection : str
        Model selection criterion when selecting a final expression from
        the list of best expression at each complexity.
        Can be `'accuracy'`, `'best'`, `'score'`, or `'simplicity'`.
        Default is `'best'`.
        `'accuracy'` selects the candidate model with the lowest loss
        (highest accuracy).
        `'score'` selects the candidate model with the highest score.
        Score is defined as the negated derivative of the log-loss with
        respect to complexity - if an expression has a much better
        loss at a slightly higher complexity, it is preferred.
        `'best'` selects the candidate model with the highest score
        among expressions with a loss better than at least 1.5x the
        most accurate model.
        `'simplicity'` selects the lowest-complexity candidate whose native
        training loss is within `model_selection_loss_tolerance` of the best
        finite loss. Ties prefer lower loss, then existing row order. This also
        works with signed losses and without a score column.
    model_selection_loss_tolerance : float
        Absolute extra native training loss allowed by `'simplicity'` selection.
        Must be finite and non-negative. Default is `0.0`, permitting only ties
        at the best loss. Units are those of the configured loss, not NRMSE;
        the same scalar applies to each output. Set it from the scientific
        accuracy requirement or training uncertainty. This selects an existing
        equation; it does not stop or modify search, read validation/test data,
        or change the other model selection strategies.
    binary_operators : list[str]
        List of strings for binary operators used in the search.
        See the [operators page](https://ai.damtp.cam.ac.uk/pysr/operators/)
        for more details.
        Default is `["+", "-", "*", "/"]`.
    unary_operators : list[str]
        Operators which only take a single scalar as input.
        For example, `"cos"` or `"exp"`.
        Default is `None`.
    expression_spec : AbstractExpressionSpec
        The type of expression to search for. By default,
        this is just `ExpressionSpec()`. You can also use
        `TemplateExpressionSpec(...)` which allows you to specify
        a custom template for the expressions.
        Default is `ExpressionSpec()`.
    niterations : int
        Number of iterations of the algorithm to run. The best
        equations are printed and migrate between populations at the
        end of each iteration.
        Default is `100`.
    populations : int
        Number of populations running.
        Default is `31`.
    population_profiles : sequence of mappings
        Share-based profiles with unique ``name`` and positive ``share`` values
        summing to one. Largest-remainder allocation gives each profile at least
        one population. Optional fields are ``operator_affinity``,
        ``feature_affinity``, ``forbidden_features`` and ``afe=False``. With AFE,
        exactly one profile must set ``afe=True`` to receive generated features.
        Names have no built-in meaning. Each profile may independently override
        the 13 ``weight_*`` settings, ``crossover_probability``, ``annealing``,
        ``alpha``, ``perturbation_factor``, ``probability_negate_constant``,
        ``skip_mutation_failures``, ``mutation_affinity``,
        ``mutation_affinity_strength`` and ``mutation_affinity_exploration``.
        Omitted or ``None`` scalar fields inherit effective global values;
        explicit zero and False are retained. Default is ``None``.
    population_size : int
        Number of individuals in each population.
        Default is `27`.
    max_evals : int
        Limits the total number of evaluations of expressions to
        this number.  Default is `None`.
    maxsize : int
        Max complexity of an equation.  Default is `30`.
    maxdepth : int
        Max depth of an equation. You can use both `maxsize` and
        `maxdepth`. `maxdepth` is by default not used.
        Default is `None`.
    warmup_maxsize_by : float
        Whether to slowly increase max size from a small number up to
        the maxsize (if greater than 0).  If greater than 0, says the
        fraction of training time at which the current maxsize will
        reach the user-passed maxsize.
        Default is `0.0`.
    timeout_in_seconds : float
        Make the search return early once this many seconds have passed.
        Default is `None`.
    constraints : dict[str, int | tuple[int,...]]
        Dictionary of int (unary) or tuples (multi-arity), this enforces
        maxsize constraints on the individual arguments of operators.
        E.g., `'pow': (-1, 1)` says that power laws can have any
        complexity left argument, but only 1 complexity in the right
        argument. For arity-3 operators like muladd, use 3-tuples like
        `'muladd': (-1, -1, 1)` to constrain each argument's complexity.
        Use this to force more interpretable solutions.
        Default is `None`.
    exponent_mode : {None, "integer", "fractional", "rational"}
        Restrict each searched binary ``^``/``pow`` exponent to a constant.
        ``integer`` permits integers; ``fractional`` permits non-integer
        rational numbers (including negative and improper fractions);
        ``rational`` permits both. Defaults to ``None`` (unrestricted).
        Constrained exponents vary discretely and are held fixed during
        continuous coefficient optimization. Restricted expressions use finite
        differences over free coefficients even with an AD backend configured.
        Float32 and Float64 are supported. Existing real-domain power rules apply:
        a negative base with a non-integer exponent is invalid.
    exponent_range : tuple[float, float] | None
        Inclusive bounds for restricted exponents. When enabled, ``None``
        resolves to ``(-4, 4)``. Bounds must lie in ``[-1e6, 1e6]``.
        This is a per-power constraint, not a bound on algebraically combined
        exponents of an entire expression. Default is ``None``.
    exponent_max_denominator : int | None
        Maximum denominator after fraction reduction, from 1 to 256. ``None``
        resolves to 1 for integer mode and 8 otherwise. Integer mode requires
        1 or ``None``. Policies are capped at 100000 distinct candidates and
        must remain distinguishable at the selected search precision.
        Exponent limits require an enabled exponent mode and binary power.
    nested_constraints : dict[str, dict]
        Specifies how many times a combination of operators can be
        nested. For example, `{"sin": {"cos": 0}}, "cos": {"cos": 2}}`
        specifies that `cos` may never appear within a `sin`, but `sin`
        can be nested with itself an unlimited number of times. The
        second term specifies that `cos` can be nested up to 2 times
        within a `cos`, so that `cos(cos(cos(x)))` is allowed
        (as well as any combination of `+` or `-` within it), but
        `cos(cos(cos(cos(x))))` is not allowed. When an operator is not
        specified, it is assumed that it can be nested an unlimited
        number of times. This requires that there is no operator which
        is used both in the unary operators and the binary operators
        (e.g., `-` could be both subtract, and negation). For binary
        operators, you only need to provide a single number: both
        arguments are treated the same way, and the max of each
        argument is constrained.
        Default is `None`.
    loss_function : str | None
        Julia source defining a scalar objective with signature
        ``(expression, dataset, options)``. The first argument is the complete
        ordinary or template expression, including its metadata and parameters.
        For example:
        ```julia
        function objective(expression, dataset, options)
            prediction, valid = eval_tree_array(expression, dataset.X, options)
            valid || return Inf
            errors = (prediction .- dataset.y).^2
            return dataset.weights === nothing ? sum(errors) / dataset.n :
                sum(errors .* dataset.weights) / sum(dataset.weights)
        end
        ```
        Write custom per-observation formulas, aggregation and regularization
        inside this function. The three-argument form receives the current
        dataset (a batch when batching is active). An optional fourth argument
        ``idx`` instead receives batch indices with the full dataset; ``idx`` is
        ``nothing`` for full-data evaluations. Use ``get_tree(expression)`` if
        you need the inner node of an ordinary expression. Cannot be combined
        with a non-default ``loss_preset`` or measurement uncertainty.
        Default is ``None`` (use the built-in loss).
    loss_scale : Literal["log", "linear"]
        Determines how loss values are scaled when computing scores.
        "log" (default) uses logarithmic scaling of loss ratios; this mode
        requires non-negative loss values and is ideal for traditional
        loss functions that are always non-negative.
        "linear" uses direct
        differences between losses; this mode handles any loss values
        (including negative) and is useful for custom loss functions,
        especially those based on likelihoods.
        Default is "log".
    loss_preset : str
        Built-in objective family. Supported values include ``default``, ``l1``,
        ``l2``, ``huber``, ``pseudo_huber``, ``log_cosh``, ``gaussian_nll`` and
        the asymmetric uncertainty presets ``asymmetric_gaussian_nll``,
        ``asymmetric_huber``, ``asymmetric_pseudo_huber`` and
        ``asymmetric_student_t_nll``.
    uncertainty_mode : Literal["none", "symmetry", "asymmetry"]
        Selects no uncertainty, one symmetric ``sigma`` per observation, or
        lower/upper ``sigma_minus`` and ``sigma_plus`` widths supplied to fit.
    complexity_of_operators : dict[str, int | float]
        If you would like to use a complexity other than 1 for an
        operator, specify the complexity here. For example,
        `{"sin": 2, "+": 1}` would give a complexity of 2 for each use
        of the `sin` operator, and a complexity of 1 for each use of
        the `+` operator (which is the default). You may specify real
        numbers for a complexity, and the total complexity of a tree
        will be rounded to the nearest integer after computing.
        Default is `None`.
    complexity_of_constants : int | float
        Complexity of constants. Default is `1`.
    complexity_mapping : str
        Alternatively, you can pass a function (a string of Julia code) that
        takes the expression as input and returns the complexity. Make sure that
        this operates on `AbstractExpression` (and unpacks to `AbstractExpressionNode`),
        and returns an integer.
        Default is `None`.
    parsimony : float
        Multiplicative factor for how much to punish complexity.
        Default is `0.0`.
    formula_type : {"empirical", "semi_theoretical", "theoretical"}
        Dimensional search contract passed to MySRCore. ``empirical`` disables
        dimensional rejection; ``theoretical`` enforces dimensional validity
        during search.
        ``semi_theoretical`` enforces dimensional validity inside the internal
        expression ``f(X; θ)`` and represents the public result as
        ``C_dim * f``. It requires ``X_dimensions`` and ``y_dimensions`` at fit time and
        constant optimization enabled.
    mutation_affinity : {"family", "none"}
        Static destination prior used by point operator and feature mutations.
        ``"family"`` favors related built-in operators with uniform exploration;
        ``"none"`` uses uniform destination weights. Default is ``"family"``.
    mutation_affinity_strength : float
        Relative weight assigned to recognized same-family operator destinations.
        Must be positive. Default is ``4.0``.
    mutation_affinity_exploration : float
        Uniform exploration mixture for legal mutation destinations, in ``[0, 1]``.
        Default is ``0.2``.
    operator_affinity : mapping[int, array-like] | None
        Optional arity-to-matrix overrides for operator destination weights. Matrix
        rows are source operators and columns are destination operators.
    operator_generation_weights : mapping[int, array-like] | None
        Optional within-arity birth weights in configured operator order. Vectors
        must be finite, nonnegative, and have positive total weight. Omitted
        arities remain uniform. Profiles may override this mapping; an empty
        local mapping clears the global prior. Default is ``None``.
    operator_generation_exploration : float
        Uniform exploration mixture for weighted operator births, in ``[0, 1]``.
        Profiles may override this independently. Default is ``0.2``.
    search_surrogate_enabled : bool
        Enable the candidate-evaluation surrogate gate in MySRCore. This is
        separate from the feature-engineering ``surrogate_engine``. Default is
        ``False``.
    search_surrogate_model : {"knn"}
        Candidate-evaluation surrogate model family. Default is ``"knn"``.
    search_surrogate_warmup_evals : int
        Minimum retained real observations for a KNN prediction. Rejection also
        requires 8 to 32 fresh prediction-error observations (bounded by this
        setting). Default is ``32``.
    search_surrogate_true_eval_fraction : float
        Minimum fraction of gate proposals that receive real evaluation, checked
        at completed mutation/crossover boundaries. Historical training samples
        do not count toward this quota; ``1.0`` bypasses the gate. Default is
        ``0.25``.
    search_surrogate_exploration_fraction : float
        Probability of exploring a candidate despite the surrogate prediction.
        Default is ``0.15``.
    search_surrogate_uncertainty_scale : float
        Relative uncertainty threshold for forcing a real evaluation. Default is
        ``0.25``.
    search_surrogate_reject_margin : float
        Relative margin required before a candidate can be rejected. Default is
        ``0.05``.
    search_surrogate_probe_size : int
        Maximum deterministic probe rows for normalized candidate phenotypes.
        Positive-weight quantiles are used for weighted data. A probe covering
        the whole current dataset bypasses the gate. Default is ``64``.
    search_surrogate_neighbors : int
        Maximum number of true-evaluation neighbors used by KNN. Default is ``8``.
    search_surrogate_max_samples : int
        Maximum real observations in a local model and shared snapshot. Only
        matching data/objective contexts share observations; custom objectives
        learn within each dispatch. Default is ``2048``.
    search_surrogate_stages : sequence of {"offspring", "parent", "refinement"}
        Stages controlled by the enabled switch. Default ``("offspring",)``
        preserves candidate gating. Add ``"parent"`` for current-data parent
        scoring; ``("parent",)`` leaves offspring evaluation ungated.
        Use ``("refinement",)`` alone to reuse identical completed safe child
        refinements within one population dispatch. Candidates follow native
        selection and scoring, and hits count toward the usual evaluation budget.
    search_surrogate_parent_mode : {"current_surrogate", "current_exact"}
        Approximate current-data parent scoring with exact verification of the
        selected parent, or its fully evaluated comparison mode. Tournament
        uses scalar costs; epsilon-lexicase uses complete case-loss vectors.
        Default is ``"current_surrogate"``; inactive without the parent stage.
    search_surrogate_parent_max_samples : int
        Maximum retained true parent-training observations. Default is ``128``.
    search_surrogate_parent_max_bytes : int
        Byte limit for retained parent-model training and prediction arrays.
        Insufficient capacity falls back to current exact scoring. Existing live
        lexicase case caches are separate. Default is ``67108864`` (64 MiB).
    use_frequency : bool
        Whether to measure the frequency of complexities, and use that
        instead of parsimony to explore equation space. Will naturally
        find equations of all complexities.
        Default is `True`.
    use_frequency_in_tournament : bool
        Whether to use the frequency mentioned above in the tournament,
        rather than just the simulated annealing.
        Default is `True`.
    adaptive_parsimony_scaling : float
        If the adaptive parsimony strategy (`use_frequency` and
        `use_frequency_in_tournament`), this is how much to (exponentially)
        weight the contribution. If you find that the search is only optimizing
        the most complex expressions while the simpler expressions remain stagnant,
        you should increase this value.
        Default is `1040.0`.
    alpha : float
        Initial temperature for simulated annealing
        (requires `annealing` to be `True`).
        Default is `3.17`.
    annealing : bool
        Whether to use annealing.  Default is `True`.
    early_stop_condition : float | str
        Stop the search early if this loss is reached. You may also
        pass a string containing a Julia function which
        takes a loss and complexity as input, for example:
        `"f(loss, complexity) = (loss < 0.1) && (complexity < 10)"`.
        Default is `None`.
    ncycles_per_iteration : int | None
        Number of total mutations to run, per 10 samples of the
        population, per iteration.
        The default, `None`, lets MySRCore use 380 cycles for an untimed
        search and shorten dispatches under a finite time limit.
    fraction_replaced : float
        How much of population to replace with migrating equations from
        other populations.
        Default is `0.00036`.
    fraction_replaced_hof : float
        How much of population to replace with migrating equations from
        hall of fame. Default is `0.0614`.
    fraction_replaced_guesses : float
        How much of the population to replace with migrating equations from
        guesses. Default is `0.001`.
    rnn_gpsr_seeding : bool
        Enable alternating RNN → lightweight GPSR → elite-feedback seeding. A
        trainable PyTorch LSTM/GRU starts from a grammar/dimension-aware corpus;
        later rounds learn from MySRCore GPSR feedback. Default is `False`.
        Requires the `rnn` extra.
    rnn_gpsr_seed_strategy : str
        ``"legacy"`` preserves shared-pool replay. ``"profile_diverse"`` uses
        conserved profile budgets, real-member archives, and unique injection.
        Default is ``"legacy"`` pending quantitative validation of the new policy.
    rnn_gpsr_diversity_fraction : float
        Fraction in [0, 1] reserved for structural diversity after protecting
        the best seed. Zero selects unique expressions by cost. Default is `0.25`.
        Used by ``"profile_diverse"`` only.
    rnn_gpsr_seed_fraction : float
        Maximum fraction of each whole formal population assigned to seeds.
        Guesses take priority; insufficient unique legal seeds leave random
        members in place under ``"profile_diverse"``. Default is `0.5`.
    rnn_gpsr_candidate_count : int
        Total backend-evaluated bootstrap candidates per output, shared across
        active profiles under ``"profile_diverse"``. Default is `160`.
    rnn_gpsr_proposal_count : int
        Number of expression individuals requested from the recurrent generator
        per feedback round. Default is `160`.
    rnn_gpsr_populations : int
        Number of independent lightweight GPSR populations used within each
        RNN-GPSR feedback round. Default is `1`.
    rnn_gpsr_population_size : int
        Number of members in each lightweight GPSR population. Default is `8`.
    rnn_gpsr_niterations : int
        Number of lightweight GPSR iterations per population and feedback round.
        Default is `1`.
    rnn_gpsr_ncycles_per_iteration : int
        Number of regularized-evolution cycles in each lightweight GPSR
        iteration. Default is `4`.
    rnn_hidden_size : int
        Hidden-state width of the PyTorch recurrent generator. Default is `32`.
    rnn_cell : {"lstm", "gru"}
        Recurrent cell used by the PyTorch generator. Default is `"lstm"`.
    rnn_embedding_size : int
        Token embedding width. Default is `16`.
    rnn_num_layers : int
        Number of recurrent layers. Default is `1`.
    rnn_learning_rate : float
        AdamW learning rate. Default is `1e-3`.
    rnn_weight_decay : float
        AdamW weight decay. Default is `1e-4`.
    rnn_epochs : int
        Maximum training epochs per RNN-GPSR round. Early stopping may use fewer.
        Default is `64`.
    rnn_patience : int
        Number of epochs without held-out improvement before stopping RNN training.
        Default is `12`.
    rnn_entropy_weight : float
        Entropy regularization weight used to discourage premature collapse of the
        expression proposal distribution. Default is `0.005`.
    rnn_validation_fraction : float
        Fraction of evaluated expressions held out to validate neural ranking.
        Default is `0.2`.
    rnn_min_validation_spearman : float
        Minimum held-out Spearman rank correlation required before neural scores
        may guide proposal selection. Default is `0.05`.
    rnn_top_fraction : float
        Fraction of best-cost expressions emphasized in the quality-weighted
        autoregressive loss, inspired by risk-seeking DSO training. Default is `0.2`.
    rnn_rank_loss_weight : float
        Weight of pairwise quality-ranking loss over the full feedback batch. Default `0.35`.
    rnn_elite_supervision_weight : float
        Weight of the normalized elite imitation term (PQT-style priority training).
        Default is `0.15`.
    rnn_diversity_weight : float
        Weight of marginal token-entropy regularization to reduce policy collapse. Default `0.02`.
    rnn_length_penalty : float
        Optional normalized sequence-length penalty. Default is `0.0`.
    rnn_sampling_temperature : float
        Temperature used when decoding RNN proposals. Default is `1.0`.
    rnn_sampling_top_k : int
        Optional top-k token truncation; `0` disables it. Default is `0`.
    rnn_sampling_top_p : float
        Nucleus sampling probability. Default is `1.0` (disabled).
    rnn_replay_fraction : float
        Fraction of each proposal batch reserved for the best known training
        sequences (elitist replay). Default is `0.25`.
    rnn_gpsr_cycles : int | None
        Deprecated compatibility alias for
        `rnn_gpsr_ncycles_per_iteration`. If both names are supplied they must
        have the same value.
    rnn_gpsr_rounds : int
        Number of RNN → GP-SR → feedback rounds. Default is `3`.
    rnn_gpsr_feedback_fraction : float
        Fraction of the best lightweight GPSR members appended to the next RNN
        training set after each feedback round. Default is `0.2`.
    rnn_gpsr_quality_gate : bool
        Evaluate a random control group under the same candidate budget and retain
        whichever group has better real-loss quality before GP-SR. Default is `True`.
    rnn_gpsr_maxsize : int | None
        Maximum expression complexity during population seeding. `None` uses
        `min(maxsize, 7)`.
    weight_add_node : float | None
        Relative likelihood for mutation to add a node.
        Default is `None` (mapping to `2.47`).
    weight_insert_node : float | None
        Relative likelihood for mutation to insert a node.
        Default is `None` (mapping to `0.0112`).
    weight_delete_node : float | None
        Relative likelihood for mutation to delete a node.
        Default is `None` (mapping to `0.870`).
    weight_do_nothing : float | None
        Relative likelihood for mutation to leave the individual.
        Default is `None` (mapping to `0.273`).
    weight_mutate_constant : float | None
        Relative likelihood for mutation to change the constant slightly
        in a random direction.
        Default is `None` (mapping to `0.0346`).
    weight_mutate_operator : float | None
        Relative likelihood for mutation to swap an operator.
        Default is `None` (mapping to `0.293`).
    weight_mutate_feature : float | None
        Relative likelihood for mutation to change which feature a variable node references.
        Default is `None` (mapping to `0.1`).
    weight_swap_operands : float | None
        Relative likehood for swapping operands in binary operators.
        Default is `None` (mapping to `0.198`).
    weight_rotate_tree : float | None
        How often to perform a tree rotation at a random node.
        Default is `None` (mapping to `4.26`).
    weight_randomize : float | None
        Relative likelihood for mutation to completely delete and then
        randomly generate the equation
        Default is `None` (mapping to `0.000502`).
    weight_simplify : float | None
        Relative likelihood for mutation to simplify constant parts by evaluation
        Default is `None` (mapping to `0.00209`).
    weight_optimize: float | None
        Constant optimization can also be performed as a mutation, in addition to
        the normal strategy controlled by `optimize_probability` which happens
        every iteration. Using it as a mutation is useful if you want to use
        a large `ncycles_periteration`, and may not optimize very often.
        Default is `None` (mapping to `0.0`).
    weight_backsolve : float | None
        Relative likelihood for backsolve mutation.
    semantic_backprop : mapping | None
        Inverse-semantic replacement configuration. Fields are
        ``mutation_strategy='constant'``, ``library=None``,
        ``library_mode='extend'``, ``library_builder=None``, ``fitter=None``,
        ``max_library_size=500``, ``top_k=10``, ``lambda_=0.01`` and
        ``max_iter=10``. Builders and fitters use Julia anonymous function
        source; ``'builtin'`` resets an inherited callback. Profile mappings
        merge field by field; omitted or None values inherit. Library terms
        use the final search feature names and stay within the profile scope.
    weight_semantic_backprop : float
        Nonnegative relative weight for inverse-semantic mutation. Default
        ``0.0`` keeps it disabled. Independent per-profile overrides are allowed.
    weight_semantic_crossover : float
        Nonnegative relative weight for inverse-semantic donor/library crossover
        within crossover events. Default ``0.0`` keeps it disabled; the overall
        crossover event frequency is still ``crossover_probability``.
        Default is `None` (mapping to `0.0`).
    crossover_probability : float
        Absolute probability of crossover-type genetic operation, instead of a mutation.
        Default is `0.2`.
    skip_mutation_failures : bool
        Whether to skip mutation and crossover failures, rather than
        simply re-sampling the current member.
        Default is `True`.
    migration : bool
        Whether populations receive individuals through ordinary intra/inter
        Profile migration channels. Default is `True`.
    migration_intra_profile_weight : float
        Nonnegative finite relative weight for migration from another population
        with the same Profile name. Default is `0.6`.
    migration_inter_profile_weight : float
        Nonnegative finite relative weight for migration from a different Profile.
        Default is `0.4`. Choose an enabled nonempty channel first, then a uniform
        source population within it. Zero disables a channel; both zero disables
        ordinary migration. Without Profiles, all peers are in the intra channel.
        Both weights support Profile overrides with missing/None inheritance.
    hof_migration : bool
        Whether to inject compatible individuals from the global hall of fame,
        independently of ordinary population migration. Default is `True`.
    migration_policy : {"best_only", "best_plus_novelty"}
        Candidate selection policy inside the selected ordinary migration channel.
        ``"best_only"`` samples
        the source best subpopulation;
        ``"best_plus_novelty"`` keeps the lowest-cost representative of each
        structure and applies destination hard feature visibility. Default is
        ``"best_only"``.
    topn : int
        How many top individuals migrate from each population.
        Default is `12`.
    should_simplify : bool
        Whether to use algebraic simplification in the search. Note that only
        a few simple rules are implemented. Default is `True`.
    should_optimize_constants : bool
        Whether to numerically optimize constants (Nelder-Mead/Newton)
        at the end of each iteration. Default is `True`.
    child_refinement : Literal["none", "safe", "thorough"]
        How to refine a newly generated child before it enters the
        evolutionary acceptance gate. ``"safe"`` uses a bounded optimizer
        and semantics-preserving simplification; ``"thorough"`` uses the
        configured optimizer budget; ``"none"`` preserves the historical
        evaluate-then-optimize timing. Default is ``"safe"``.
    optimizer_algorithm : str
        Optimization scheme to use for optimizing constants. Can currently
        be `NelderMead`, `BFGS`, `LinearBFGS`, `LeastSquaresBFGS`, or
        `FrontierLeastSquaresBFGS`.
        The opt-in `LeastSquaresBFGS` adds bounded native residual least squares
        for ordinary real L2 problems, retaining the ordinary optimizer for
        unsupported objectives. All extra probes are included in accounting.
        `FrontierLeastSquaresBFGS` additionally refits at most two native
        frontier members on the complete training data per dispatch, with
        bounded work and preserved lineage. It is an explicit search change.
        The opt-in `LinearBFGS`
        solves coefficients of structurally affine expressions on training
        data and verifies the native loss, falling back to Newton/BFGS for
        nonlinear or unsupported expressions.
        Default is `"BFGS"`.
    optimizer_nrestarts : int
        Number of time to restart the constants optimization process with
        different initial conditions.
        Default is `2`.
    optimizer_f_calls_limit : int
        How many function calls to allow during optimization.
        Default is `10_000`.
    optimize_probability : float
        Probability of optimizing the constants during a single iteration of
        the evolutionary algorithm.
        Default is `0.14`.
    optimizer_iterations : int
        Number of iterations that the constants optimizer can take.
        Default is `8`.
    perturbation_factor : float
        Constants are perturbed by a max factor of
        (perturbation_factor*T + 1). Either multiplied by this or
        divided by this.
        Default is `0.129`.
    probability_negate_constant : float
        Probability of negating a constant in the equation when mutating it.
        Default is `0.00743`.
    tournament_selection_n : int
        Number of expressions to consider in each tournament.
        Default is `15`.
    tournament_selection_p : float
        Probability of selecting the best expression in each
        tournament. The probability will decay as p*(1-p)^n for other
        expressions, sorted by loss.
        Default is `0.982`.
    parent_selection : Literal["tournament", "epsilon_lexicase"]
        Parent-selection policy. ``"epsilon_lexicase"`` is the current
        default and selects parents from per-case errors for built-in losses,
        including uncertainty-aware presets and the configured data batch.
        Positive sample weights determine case order; zero-weight cases are
        skipped. Frequency penalties resolve final ties. ``"tournament"`` remains available
        as an explicit scalar-cost policy. Unsupported objectives safely fall
        back to tournament selection at runtime.
    epsilon : float | None
        Optional epsilon threshold for epsilon-lexicase selection. With
        ``epsilon_mode="mad"`` or ``"mad_population"`` this is a floor for
        the MAD threshold. Default is `None`.
    epsilon_mode : Literal["mad", "mad_population", "absolute", "relative"]
        ``"mad"`` computes MAD from remaining candidates; ``"mad_population"``
        fixes it from the population at the start of each parent draw.
        ``"absolute"`` uses ``epsilon`` directly. ``"relative"`` multiplies it
        by the larger of the absolute best case loss and surviving-candidate
        MAD. The latter two modes require ``epsilon``.
        Default is ``"mad"``.
    survival_strategy : Literal["regularized_evolution", "age_fitness_pareto"]
        Population-survival policy. ``"regularized_evolution"`` preserves
        oldest-member replacement; ``"age_fitness_pareto"`` applies
        Age-Fitness Pareto survival to parent and offspring candidates.
        Default is ``"age_fitness_pareto"``.
    parallelism: Literal["serial", "multithreading", "multiprocessing"] | None
        Parallelism to use for the search. Can be `"serial"`, `"multithreading"`, or `"multiprocessing"`.
        Default is `"multithreading"`.
    procs: int | None
        Number of processes to use for parallelism. If `None`, defaults to `cpu_count()`.
        Default is `None`.
    cluster_manager : str
        For distributed computing, this sets the job queue system. Set to
        "slurm" to use an existing Slurm allocation, with `procs` equal to
        its task count. Other supported values are "pbs", "lsf", "sge",
        "qrsh", "scyld", and "htc". Default is `None`.
    heap_size_hint_in_bytes : int
        For multiprocessing, this sets the `--heap-size-hint` parameter
        for new Julia processes. This can be configured when using
        multi-node distributed compute, to give a hint to each process
        about how much memory they can use before aggressive garbage
        collection.
    worker_timeout : float | None
        Timeout in seconds for worker processes during multiprocessing to respond.
        If a worker does not respond within this time, it will be restarted.
        Default is `None`.
    worker_imports : list[str] | None
        Module names to import on multiprocessing workers. For example,
        ``["MyPackage", "OtherPackage"]`` runs
        ``using MyPackage, OtherPackage`` on every worker. TypeSpec preambles,
        operators, objectives, and expression specifications may depend on
        packages listed here; arbitrary bindings from ``Main`` are unavailable.
        Default is ``None``.
    batching : bool | "auto"
        Whether to compare population members on small batches during
        evolution. Still uses full dataset for comparing against hall
        of fame. `"auto"` lets SymbolicRegression.jl choose based on the
        dataset. Default is `"auto"`.
    batch_size : int | None
        The batch size to use if batching. If None, uses the
        full dataset when N<=1000, 128 for N<5000, 256 for N<50000,
        or 512 for N≥50000. Default is `None`.
    fast_cycle : bool
        Batch over population subsamples. This is a slightly different
        algorithm than regularized evolution, but does cycles 15%
        faster. May be algorithmically less efficient.
        Default is `False`.
    turbo: bool
        (Experimental) Whether to use LoopVectorization.jl to speed up the
        search evaluation. Certain operators may not be supported.
        Does not support 16-bit precision floats.
        Default is `False`.
    bumper: bool
        (Experimental) Whether to use Bumper.jl to speed up the search
        evaluation. Does not support 16-bit precision floats.
        Default is `False`.
    precision : int
        What precision to use for the data. By default this is `32`
        (float32), but you can select `64` or `16` as well, giving
        you 64 or 16 bits of floating point precision, respectively.
        If you pass complex data, the corresponding complex precision
        will be used (i.e., `64` for complex128, `32` for complex64).
        Default is `32`.
    autodiff_backend : Literal["Zygote", "Mooncake", "Enzyme"] | None
        Which backend to use for automatic differentiation during constant
        optimization. Currently `"Zygote"`, `"Mooncake"`, and `"Enzyme"` are supported.
        The default, `None`, uses forward-mode or finite difference.
        Default is `None`.
    random_state : int, Numpy RandomState instance or None
        Pass an int for reproducible results across multiple function calls.
        See :term:`Glossary <random_state>`.
        Default is `None`.
    deterministic : bool
        Make a MySR search give the same result every run.
        To use this, you must turn off parallelism
        (with `parallelism="serial"`),
        and set `random_state` to a fixed seed.
        Default is `False`.
    warm_start : bool
        Tells fit to continue from where the last call to fit finished.
        If false, each call to fit will be fresh, overwriting previous results.
        Plugin runtime state is reinitialized for each call to `fit`.
        Default is `False`.
    guesses : list[str] | list[list[str]] | list[dict[str, str]] | list[list[dict[str, str]]] | None
        User-provided expressions to inject directly into the formal MySRCore
        initial populations with highest priority. They are not filtered out by
        AI-Feynman-like or RNN-GPSR seeding, but still undergo backend structural
        and dimensional validation. Examples:
        `["x0 + x1", "x0^2"]`, `[["x0"], ["x1"]]` (multi-output),
        `[{"f": "#1 + #2"}]` (TemplateExpressionSpec where `#1`, `#2` are
        placeholders for the 1st, 2nd arguments of expression `f`).
        Default is `None`.
    verbosity : int
        What verbosity level to use. 0 means minimal print statements.
        Default is `1`.
    update_verbosity : int
        What verbosity level to use for package updates.
        Will take value of `verbosity` if not given.
        Default is `None`.
    print_precision : int
        How many significant digits to print for floats. Default is `5`.
    progress : bool
        Whether to use a progress bar instead of printing to stdout.
        Default is `True`.
    return_statistics : bool
        Collect invocation-level backend phase times, stopping information and
        received evaluation bookkeeping in ``search_stats_``. These counters
        do not measure all physical work. ``fit`` still returns this estimator.
        An older backend runs the usual search and reports unavailable statistics.
        Default is `False`.
    logger_spec: AbstractLoggerSpec | None
        Logger specification for the Julia backend. See, for example,
        `TensorBoardLoggerSpec`.
        Default is `None`.
    input_stream : str
        The stream to read user input from. By default, this is `"stdin"`.
        If you encounter issues with reading from `stdin`, like a hang,
        you can simply pass `"devnull"` to this argument. You can also
        reference an arbitrary Julia object in the `Main` namespace.
        Default is `"stdin"`.
    run_id : str
        A unique identifier for the run. Will be generated using the
        current date and time if not provided.
        Default is `None`.
    output_directory : str
        The base directory to save output files to. Files
        will be saved in a subdirectory according to the run ID.
        Will be set to `outputs/` if not provided.
        Default is `None`.
    temp_equation_file : bool
        Whether to put the hall of fame file in the temp directory.
        Deletion is then controlled with the `delete_tempfiles`
        parameter.
        Default is `False`.
    tempdir : str
        directory for the temporary files. Default is `None`.
    delete_tempfiles : bool
        Whether to delete the temporary files after finishing.
        Default is `True`.
    update: bool
        Whether to automatically update Julia packages when `fit` is called.
        You should make sure that MySR is up-to-date itself first, as
        the packaged Julia packages may not necessarily include all
        updated dependencies.
        Default is `False`.
    output_jax_format : bool
        Whether to create a 'jax_format' column in the output,
        containing jax-callable functions and the default parameters in
        a jax array.
        Default is `False`.
    output_torch_format : bool
        Whether to create a 'torch_format' column in the output,
        containing a torch module with trainable parameters.
        Default is `False`.
    extra_sympy_mappings : dict[str, Callable]
        Provides mappings between custom `binary_operators` or
        `unary_operators` defined in julia strings, to those same
        operators defined in sympy.
        E.G if `unary_operators=["inv(x)=1/x"]`, then for the fitted
        model to be export to sympy, `extra_sympy_mappings`
        would be `{"inv": lambda x: 1/x}`.
        Default is `None`.
    extra_jax_mappings : dict[Callable, str]
        Similar to `extra_sympy_mappings` but for model export
        to jax. The dictionary maps sympy functions to jax functions.
        For example: `extra_jax_mappings={sympy.sin: "jnp.sin"}` maps
        the `sympy.sin` function to the equivalent jax expression `jnp.sin`.
        Default is `None`.
    extra_torch_mappings : dict[Callable, Callable]
        The same as `extra_jax_mappings` but for model export
        to pytorch. Note that the dictionary keys should be callable
        pytorch expressions.
        For example: `extra_torch_mappings={sympy.sin: torch.sin}`.
        Default is `None`.
    select_k_features : int | None
        Select exactly k original or AFE-augmented columns before evolution.
        Uses bounded randomized trees and held-out group importance, balancing
        output scales and avoiding duplicate columns consuming the budget.
        Only the ranking proxy samples at most 4096 rows; search uses all rows
        and the supplied targets. k must be positive and no larger than the
        available column count. None disables selection. Warm continuation
        reuses the saved mask; changing k requires a fresh fit.
    feature_sampling : {"uniform", "relevance", "relevance_adaptive"}
        How to sample variables during ordinary expression generation and
        mutation. The default `"uniform"` preserves existing draws.
        `"relevance"` computes a training-only distance-dependence prior on
        at most 256 privately sampled rows, retaining every input column.
        It retains 50% uniform exploration mass. The experimental
        `"relevance_adaptive"` mode uses training concentration to choose
        10%--50%; matched development did not support it as the standard mode.
        Ordinary real expressions support empirical, theoretical and
        semi-theoretical formula modes; native dimension checks remain
        authoritative. Nonuniform row
        weights use separately centered weighted empirical distance kernels,
        bounded to 256 positive rows per output, with explicit effective-row
        and sampled-weight-mass fallbacks. Unweighted and equal-weight inputs
        retain the existing U-centered estimator. The weighted proxy is not an
        unbiased independence statistic and does not replace native weighted
        loss. Setup occurs inside fit and is recorded separately from native
        tree evaluations. A changed prior requires a fresh compatible search.
    auto_feature_engineering : bool
        Whether to run MySR's automatic input feature-engineering stage before
        feature selection. The default is `False`, which preserves
        the existing preprocessing path.
    feature_engineering_config : FeatureEngineeringConfig | dict | None
        Configuration for automatic feature engineering. It is required when
        `auto_feature_engineering=True`. Candidates selected under the global
        feature budget are always appended to the search inputs; there is no
        separate suggest mode. The AI Feynman-inspired surrogate decomposition
        engine and the independent lightweight FEAT-like evolutionary representation
        can be enabled separately. `empirical` skips hard dimensional screening;
        `semi_theoretical` and `theoretical` require `X_dimensions`/`y_dimensions` and
        screen intermediate feature expressions with MySRCore's dimensional
        runtime before injection.
        The FEAT configuration can opt into `seed_search=True` with a bounded
        `seed_max_terms` sparse initialization. This currently uses ordinary
        empirical searches without explicit guesses, RNN seeding or profiles;
        inspect `feature_engineering_report_["search_initialization"]` for the
        effective result. It remains off by default.
    **kwargs : dict
        Supports deprecated keyword arguments. Other arguments will
        result in an error.
    Attributes
    ----------
    equations_ : pandas.DataFrame | list[pandas.DataFrame]
        Processed DataFrame containing the results of model fitting.
    n_features_in_ : int
        Number of features seen during :term:`fit`.
    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.
    display_feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Pretty names of features, used only during printing.
    X_dimensions_ : list[tuple[float, ...]] of length n_features
        Dimension exponent vectors for the input variables.
    y_dimensions_ : tuple[float, ...] | list[tuple[float, ...]]
        Dimension exponent vector(s) for the target variable(s).
    nout_ : int
        Number of output dimensions.
    parent_selection_diagnostic_ : dict | None
        Configuration diagnostic for the latest completed fit: requested and
        effective selection policies, fallback reason, cases per iteration,
        full case count, subset use, epsilon mode and weight use. Shared by all
        outputs. This does not count runtime draws or transient all-invalid
        cases. An enabled parent surrogate adds its configured stages, mode,
        objective support and configuration fallback reason. Older checkpoints
        may have ``None`` until fitted again.
    search_stats_ : dict | None
        Plain, pickleable statistics for the latest successful search when
        ``return_statistics=True`` and the backend supports schema version 1.
        Phase times include real initial-population search separately from the
        main loop. Received bookkeeping excludes uncollected work and is not a
        complete physical evaluation count. This describes one invocation,
        including a warm-start invocation, rather than cumulative fitting.
    search_stats_status_ : str
        ``available``, ``disabled``, ``backend_unavailable``,
        ``legacy_checkpoint`` or ``csv_recovery`` explains statistics availability.
    selection_mask_ : ndarray of shape (n_features_before_selection,)
        Original-order mask of the raw or AFE-augmented columns entering selection.
    feature_selection_report_ : dict | None
        Fitted selector budgets, selected columns, group scores and reuse status.
        None before fitting; reports disabled selection when k is None.
    feature_sampling_report_ : dict | None
        Requested/effective sampling mode, training row count, probabilities,
        setup time and any fallback reason. No validation/test labels are used.
    feature_engineering_report_ : dict | None
        Surrogate quality, candidate scores, acceptance decisions, and rejection
        reasons from the latest automatic feature-engineering run.
    engineered_feature_expressions_ : dict[str, str]
        Mapping from backend-safe generated feature names to expressions in the
        user's original input variables.
    tempdir_ : Path | None
        Path to the temporary equations directory.
    julia_state_stream_ : ndarray
        The serialized state for the julia SymbolicRegression.jl backend (after fitting),
        stored as an array of uint8, produced by Julia's Serialization.serialize function.
    julia_options_stream_ : ndarray
        The serialized julia options, stored as an array of uint8,
    logger_ : AnyValue | None
        The logger instance used for this fit, if any.
    expression_spec_ : AbstractExpressionSpec
        The expression specification used for this fit. This is equal to
        `self.expression_spec` if provided, or `ExpressionSpec()` otherwise.
    equation_file_contents_ : list[pandas.DataFrame]
        Contents of the equation file output by the Julia backend.
    show_pickle_warnings_ : bool
        Whether to show warnings about what attributes can be pickled.

    Examples
    --------
    ```python
    >>> import numpy as np
    >>> from mysr import MySRRegressor
    >>> randstate = np.random.RandomState(0)
    >>> X = 2 * randstate.randn(100, 5)
    >>> # y = 2.5382 * cos(x_3) + x_0 - 0.5
    >>> y = 2.5382 * np.cos(X[:, 3]) + X[:, 0] ** 2 - 0.5
    >>> model = MySRRegressor(
    ...     niterations=40,
    ...     binary_operators=["+", "*"],
    ...     unary_operators=[
    ...         "cos",
    ...         "exp",
    ...         "sin",
    ...         "inv(x) = 1/x",  # Custom operator (julia syntax)
    ...     ],
    ...     model_selection="best",
    ...     loss_preset="l2",  # Built-in mean squared error
    ... )
    >>> model.fit(X, y)
    >>> model
    MySRRegressor.equations_ = [
    0         0.000000                                          3.8552167  3.360272e+01           1
    1         1.189847                                          (x0 * x0)  3.110905e+00           3
    2         0.010626                          ((x0 * x0) + -0.25573406)  3.045491e+00           5
    3         0.896632                              (cos(x3) + (x0 * x0))  1.242382e+00           6
    4         0.811362                ((x0 * x0) + (cos(x3) * 2.4384754))  2.451971e-01           8
    5  >>>>  13.733371          (((cos(x3) * 2.5382) + (x0 * x0)) + -0.5)  2.889755e-13          10
    6         0.194695  ((x0 * x0) + (((cos(x3) + -0.063180044) * 2.53...  1.957723e-13          12
    7         0.006988  ((x0 * x0) + (((cos(x3) + -0.32505524) * 1.538...  1.944089e-13          13
    8         0.000955  (((((x0 * x0) + cos(x3)) + -0.8251649) + (cos(...  1.940381e-13          15
    ]
    >>> model.score(X, y)
    1.0
    >>> model.predict(np.array([1,2,3,4,5]))
    array([-1.15907818, -1.15907818, -1.15907818, -1.15907818, -1.15907818])
    ```
    """

    equations_: pd.DataFrame | list[pd.DataFrame] | None
    n_features_in_: int
    feature_names_in_: ArrayLike[str]
    display_feature_names_in_: ArrayLike[str]
    complexity_of_variables_: int | float | list[int | float] | None
    feature_affinity_: ndarray | None
    formula_type: Literal["empirical", "semi_theoretical", "theoretical"]
    X_dimensions_: list[DimensionVector] | None
    y_dimensions_: DimensionVector | list[DimensionVector] | None
    nout_: int
    selection_mask_: NDArray[np.bool_] | None
    raw_feature_names_in_: ArrayLike[str]
    augmented_feature_names_: ArrayLike[str]
    feature_engineer_: FeatureEngineeringEnsemble | None
    feature_engineering_report_: dict[str, Any] | None
    engineered_feature_names_: list[str]
    engineered_feature_complexities_: list[float]
    engineered_feature_dimensions_: list[str | None]
    engineered_feature_metadata_: list[dict[str, Any]]
    run_id_: str
    output_directory_: str
    julia_state_stream_: NDArray[np.uint8] | None
    julia_options_stream_: NDArray[np.uint8] | None
    logger_: AnyValue | None
    equation_file_contents_: list[pd.DataFrame] | None
    show_pickle_warnings_: bool
    search_stats_: dict[str, Any] | None
    search_stats_status_: str

    def __init__(
        self,
        model_selection: Literal["best", "accuracy", "score", "simplicity"] = "best",
        *,
        model_selection_loss_tolerance: float = 0.0,
        binary_operators: list[str] | None = None,
        unary_operators: list[str] | None = None,
        expression_spec: AbstractExpressionSpec | None = None,
        niterations: int = 100,
        populations: int = 31,
        population_profiles: Sequence[Mapping[str, Any]] | None = None,
        population_size: int = 27,
        max_evals: int | None = None,
        maxsize: int = 30,
        maxdepth: int | None = None,
        warmup_maxsize_by: float | None = None,
        timeout_in_seconds: float | None = None,
        constraints: dict[str, int | tuple[int, ...]] | None = None,
        nested_constraints: dict[str, dict[str, int]] | None = None,
        exponent_mode: Literal["integer", "fractional", "rational"] | None = None,
        exponent_range: tuple[float, float] | None = None,
        exponent_max_denominator: int | None = None,
        loss_function: str | None = None,
        loss_scale: Literal["log", "linear"] = "log",
        loss_preset: str = "default",
        uncertainty_mode: Literal["none", "symmetry", "asymmetry"] = "none",
        robust_delta: float = 1.0,
        student_nu: float = 4.0,
        complexity_of_operators: dict[str, int | float] | None = None,
        complexity_of_constants: float | None = None,
        complexity_mapping: str | None = None,
        parsimony: float = 0.0,
        formula_type: Literal[
            "empirical", "semi_theoretical", "theoretical"
        ] = "empirical",
        mutation_affinity: Literal["family", "none"] = "family",
        mutation_affinity_strength: float = 4.0,
        mutation_affinity_exploration: float = 0.2,
        operator_affinity: Mapping[int, ArrayLike] | None = None,
        operator_generation_weights: Mapping[int, ArrayLike] | None = None,
        operator_generation_exploration: float = 0.2,
        search_surrogate_enabled: bool = False,
        search_surrogate_model: Literal["knn"] = "knn",
        search_surrogate_warmup_evals: int = 32,
        search_surrogate_true_eval_fraction: float = 0.25,
        search_surrogate_exploration_fraction: float = 0.15,
        search_surrogate_uncertainty_scale: float = 0.25,
        search_surrogate_reject_margin: float = 0.05,
        search_surrogate_probe_size: int = 64,
        search_surrogate_neighbors: int = 8,
        search_surrogate_max_samples: int = 2048,
        search_surrogate_stages: Sequence[str] = ("offspring",),
        search_surrogate_parent_mode: Literal[
            "current_surrogate", "current_exact"
        ] = "current_surrogate",
        search_surrogate_parent_max_samples: int = 128,
        search_surrogate_parent_max_bytes: int = 67108864,
        use_frequency: bool = True,
        use_frequency_in_tournament: bool = True,
        adaptive_parsimony_scaling: float = 1040.0,
        alpha: float = 3.17,
        annealing: bool = True,
        early_stop_condition: float | str | None = None,
        ncycles_per_iteration: int | None = None,
        fraction_replaced: float = 0.00036,
        fraction_replaced_hof: float = 0.0614,
        fraction_replaced_guesses: float = 0.001,
        rnn_gpsr_seeding: bool = False,
        rnn_gpsr_seed_strategy: str = "legacy",
        rnn_gpsr_diversity_fraction: float = 0.25,
        rnn_gpsr_seed_fraction: float = 0.5,
        rnn_gpsr_candidate_count: int = 160,
        rnn_gpsr_proposal_count: int = 160,
        rnn_gpsr_populations: int = 1,
        rnn_gpsr_population_size: int = 8,
        rnn_gpsr_niterations: int = 1,
        rnn_gpsr_ncycles_per_iteration: int | None = None,
        rnn_hidden_size: int = 32,
        rnn_cell: Literal["lstm", "gru"] = "lstm",
        rnn_embedding_size: int = 16,
        rnn_num_layers: int = 1,
        rnn_learning_rate: float = 1.0e-3,
        rnn_weight_decay: float = 1.0e-4,
        rnn_epochs: int = 64,
        rnn_patience: int = 12,
        rnn_entropy_weight: float = 0.005,
        rnn_validation_fraction: float = 0.2,
        rnn_min_validation_spearman: float = 0.05,
        rnn_top_fraction: float = 0.2,
        rnn_rank_loss_weight: float = 0.35,
        rnn_elite_supervision_weight: float = 0.15,
        rnn_diversity_weight: float = 0.02,
        rnn_length_penalty: float = 0.0,
        rnn_sampling_temperature: float = 1.0,
        rnn_sampling_top_k: int = 0,
        rnn_sampling_top_p: float = 1.0,
        rnn_replay_fraction: float = 0.25,
        rnn_gpsr_cycles: int | None = None,
        rnn_gpsr_rounds: int = 3,
        rnn_gpsr_feedback_fraction: float = 0.2,
        rnn_gpsr_quality_gate: bool = True,
        rnn_gpsr_maxsize: int | None = None,
        weight_add_node: float | None = None,
        weight_insert_node: float | None = None,
        weight_delete_node: float | None = None,
        weight_do_nothing: float | None = None,
        weight_mutate_constant: float | None = None,
        weight_mutate_operator: float | None = None,
        weight_mutate_feature: float | None = None,
        weight_swap_operands: float | None = None,
        weight_rotate_tree: float | None = None,
        weight_randomize: float | None = None,
        weight_simplify: float | None = None,
        weight_optimize: float | None = None,
        weight_backsolve: float | None = None,
        semantic_backprop: Mapping[str, Any] | None = None,
        weight_semantic_backprop: float = 0.0,
        weight_semantic_crossover: float = 0.0,
        crossover_probability: float = 0.2,
        skip_mutation_failures: bool = True,
        migration: bool = True,
        hof_migration: bool = True,
        migration_policy: Literal["best_only", "best_plus_novelty"] = "best_only",
        migration_intra_profile_weight: float = 0.6,
        migration_inter_profile_weight: float = 0.4,
        topn: int = 12,
        should_simplify: bool = True,
        should_optimize_constants: bool = True,
        child_refinement: Literal["none", "safe", "thorough"] = "safe",
        optimizer_algorithm: Literal["BFGS", "NelderMead", "LinearBFGS", "LeastSquaresBFGS", "FrontierLeastSquaresBFGS"] = "BFGS",
        optimizer_nrestarts: int = 2,
        optimizer_f_calls_limit: int | None = None,
        optimize_probability: float = 0.14,
        optimizer_iterations: int = 8,
        perturbation_factor: float = 0.129,
        probability_negate_constant: float = 0.00743,
        tournament_selection_n: int = 15,
        tournament_selection_p: float = 0.982,
        parent_selection: Literal[
            "tournament", "epsilon_lexicase"
        ] = "epsilon_lexicase",
        epsilon: float | None = None,
        epsilon_mode: Literal["mad", "mad_population", "absolute", "relative"] = "mad",
        survival_strategy: Literal[
            "regularized_evolution", "age_fitness_pareto"
        ] = "age_fitness_pareto",
        parallelism: (
            Literal["serial", "multithreading", "multiprocessing"] | None
        ) = None,
        procs: int | None = None,
        cluster_manager: (
            Literal["slurm", "pbs", "lsf", "sge", "qrsh", "scyld", "htc"] | None
        ) = None,
        heap_size_hint_in_bytes: int | None = None,
        worker_timeout: float | None = None,
        worker_imports: list[str] | None = None,
        batching: bool | Literal["auto"] = "auto",
        batch_size: int | None = None,
        fast_cycle: bool = False,
        turbo: bool = False,
        bumper: bool = False,
        precision: Literal[16, 32, 64] = 32,
        autodiff_backend: Literal["Zygote", "Mooncake", "Enzyme"] | None = None,
        random_state: int | np.random.RandomState | None = None,
        deterministic: bool = False,
        warm_start: bool = False,
        guesses: (
            list[str]
            | list[list[str]]
            | list[dict[str, str]]
            | list[list[dict[str, str]]]
            | list[AnyValue]
            | list[list[AnyValue]]
            | None
        ) = None,
        verbosity: int = 1,
        update_verbosity: int | None = None,
        print_precision: int = 5,
        progress: bool = True,
        return_statistics: bool = False,
        logger_spec: AbstractLoggerSpec | None = None,
        input_stream: str = "stdin",
        run_id: str | None = None,
        output_directory: str | None = None,
        temp_equation_file: bool = False,
        tempdir: str | None = None,
        delete_tempfiles: bool = True,
        update: bool = False,
        output_jax_format: bool = False,
        output_torch_format: bool = False,
        extra_sympy_mappings: dict[str, Callable] | None = None,
        extra_torch_mappings: dict[Callable, Callable] | None = None,
        extra_jax_mappings: dict[Callable, str] | None = None,
        select_k_features: int | None = None,
        feature_sampling: Literal["uniform", "relevance", "relevance_adaptive"] = "uniform",
        auto_feature_engineering: bool = False,
        feature_engineering_config: FeatureEngineeringConfig
        | dict[str, Any]
        | None = None,
        **kwargs,
    ):
        self._reject_removed_parameters(kwargs)
        validate_select_k_features(select_k_features)
        validate_feature_sampling(feature_sampling)
        self.feature_sampling = feature_sampling
        # Hyperparameters
        # - Model search parameters
        self.model_selection = model_selection
        validate_loss_tolerance(model_selection_loss_tolerance)
        self.model_selection_loss_tolerance = model_selection_loss_tolerance
        self.binary_operators = binary_operators
        self.unary_operators = unary_operators
        self.expression_spec = expression_spec
        self.niterations = niterations
        self.populations = populations
        profiles = normalize_profiles(population_profiles, populations)
        self.population_profiles = population_profiles
        validate_profile_features(profiles, afe_enabled=auto_feature_engineering)
        self.population_size = population_size
        self.ncycles_per_iteration = ncycles_per_iteration
        # - Equation Constraints
        self.maxsize = maxsize
        self.maxdepth = maxdepth
        self.exponent_mode = exponent_mode
        self.exponent_range = exponent_range
        self.exponent_max_denominator = exponent_max_denominator
        self.constraints = constraints
        self.nested_constraints = nested_constraints
        self.warmup_maxsize_by = warmup_maxsize_by
        self.should_simplify = should_simplify
        # - Early exit conditions:
        self.max_evals = max_evals
        self.timeout_in_seconds = timeout_in_seconds
        self.early_stop_condition = early_stop_condition
        # - Loss parameters
        self.loss_function = loss_function
        self.loss_scale = loss_scale
        self.loss_preset = loss_preset
        self.uncertainty_mode = uncertainty_mode
        self.robust_delta = robust_delta
        self.student_nu = student_nu
        self.complexity_of_operators = complexity_of_operators
        self.complexity_of_constants = complexity_of_constants
        self.complexity_mapping = complexity_mapping
        self.parsimony = parsimony
        if formula_type not in {
            "empirical",
            "semi_theoretical",
            "theoretical",
        }:
            raise ValueError(
                "formula_type must be 'empirical', 'semi_theoretical', or 'theoretical'"
            )
        self.formula_type = formula_type
        if mutation_affinity not in {"family", "none"}:
            raise ValueError("mutation_affinity must be 'family' or 'none'")
        if (
            not np.isfinite(mutation_affinity_strength)
            or mutation_affinity_strength <= 0
        ):
            raise ValueError("mutation_affinity_strength must be finite and positive")
        if not 0 <= mutation_affinity_exploration <= 1:
            raise ValueError("mutation_affinity_exploration must be in [0, 1]")
        self.mutation_affinity = mutation_affinity
        self.mutation_affinity_strength = mutation_affinity_strength
        self.mutation_affinity_exploration = mutation_affinity_exploration
        self.operator_affinity = operator_affinity
        normalize_generation_weights(operator_generation_weights)
        normalize_generation_exploration(operator_generation_exploration)
        self.operator_generation_weights = operator_generation_weights
        self.operator_generation_exploration = operator_generation_exploration
        self.search_surrogate_enabled = search_surrogate_enabled
        self.search_surrogate_model = search_surrogate_model
        self.search_surrogate_warmup_evals = search_surrogate_warmup_evals
        self.search_surrogate_true_eval_fraction = search_surrogate_true_eval_fraction
        self.search_surrogate_exploration_fraction = (
            search_surrogate_exploration_fraction
        )
        self.search_surrogate_uncertainty_scale = search_surrogate_uncertainty_scale
        self.search_surrogate_reject_margin = search_surrogate_reject_margin
        self.search_surrogate_probe_size = search_surrogate_probe_size
        self.search_surrogate_neighbors = search_surrogate_neighbors
        self.search_surrogate_max_samples = search_surrogate_max_samples
        self.search_surrogate_stages = search_surrogate_stages
        self.search_surrogate_parent_mode = search_surrogate_parent_mode
        self.search_surrogate_parent_max_samples = search_surrogate_parent_max_samples
        self.search_surrogate_parent_max_bytes = search_surrogate_parent_max_bytes
        self._validate_search_surrogate_parent_options()
        self.use_frequency = use_frequency
        self.use_frequency_in_tournament = use_frequency_in_tournament
        self.adaptive_parsimony_scaling = adaptive_parsimony_scaling
        self.alpha = alpha
        self.annealing = annealing
        # - Evolutionary search parameters
        # -- Mutation parameters
        self.weight_add_node = weight_add_node
        self.weight_insert_node = weight_insert_node
        self.weight_delete_node = weight_delete_node
        self.weight_do_nothing = weight_do_nothing
        self.weight_mutate_constant = weight_mutate_constant
        self.weight_mutate_operator = weight_mutate_operator
        self.weight_mutate_feature = weight_mutate_feature
        self.weight_swap_operands = weight_swap_operands
        self.weight_rotate_tree = weight_rotate_tree
        self.weight_randomize = weight_randomize
        self.weight_simplify = weight_simplify
        self.weight_optimize = weight_optimize
        self.weight_backsolve = weight_backsolve
        validate_semantic_options(
            semantic_backprop, weight_semantic_backprop, weight_semantic_crossover
        )
        self.semantic_backprop = semantic_backprop
        self.weight_semantic_backprop = weight_semantic_backprop
        self.weight_semantic_crossover = weight_semantic_crossover
        self.crossover_probability = crossover_probability
        self.skip_mutation_failures = skip_mutation_failures
        # -- Migration parameters
        self.migration = migration
        self.hof_migration = hof_migration
        if migration_policy not in {"best_only", "best_plus_novelty"}:
            raise ValueError(
                "migration_policy must be 'best_only' or 'best_plus_novelty'"
            )
        self.migration_policy = migration_policy
        validate_migration_weights(
            migration_intra_profile_weight, migration_inter_profile_weight
        )
        self.migration_intra_profile_weight = migration_intra_profile_weight
        self.migration_inter_profile_weight = migration_inter_profile_weight
        self.fraction_replaced = fraction_replaced
        self.fraction_replaced_hof = fraction_replaced_hof
        self.fraction_replaced_guesses = fraction_replaced_guesses
        self.rnn_gpsr_seed_strategy = rnn_gpsr_seed_strategy
        self.rnn_gpsr_diversity_fraction = rnn_gpsr_diversity_fraction
        self.rnn_gpsr_seeding = rnn_gpsr_seeding
        self.rnn_gpsr_seed_fraction = rnn_gpsr_seed_fraction
        self.rnn_gpsr_candidate_count = rnn_gpsr_candidate_count
        self.rnn_gpsr_proposal_count = rnn_gpsr_proposal_count
        self.rnn_gpsr_populations = rnn_gpsr_populations
        self.rnn_gpsr_population_size = rnn_gpsr_population_size
        self.rnn_gpsr_niterations = rnn_gpsr_niterations
        self.rnn_gpsr_ncycles_per_iteration = rnn_gpsr_ncycles_per_iteration
        # Preserve constructor inputs for sklearn; resolve the legacy alias and
        # default budget only when the effective search settings are needed.
        self.rnn_gpsr_cycles = rnn_gpsr_cycles
        self._effective_rnn_gpsr_ncycles_per_iteration()
        self.rnn_hidden_size = rnn_hidden_size
        self.rnn_cell = rnn_cell
        self.rnn_embedding_size = rnn_embedding_size
        self.rnn_num_layers = rnn_num_layers
        self.rnn_learning_rate = rnn_learning_rate
        self.rnn_weight_decay = rnn_weight_decay
        self.rnn_epochs = rnn_epochs
        self.rnn_patience = rnn_patience
        self.rnn_entropy_weight = rnn_entropy_weight
        self.rnn_validation_fraction = rnn_validation_fraction
        self.rnn_min_validation_spearman = rnn_min_validation_spearman
        self.rnn_top_fraction = rnn_top_fraction
        self.rnn_rank_loss_weight = rnn_rank_loss_weight
        self.rnn_elite_supervision_weight = rnn_elite_supervision_weight
        self.rnn_diversity_weight = rnn_diversity_weight
        self.rnn_length_penalty = rnn_length_penalty
        self.rnn_sampling_temperature = rnn_sampling_temperature
        self.rnn_sampling_top_k = rnn_sampling_top_k
        self.rnn_sampling_top_p = rnn_sampling_top_p
        self.rnn_replay_fraction = rnn_replay_fraction
        self.rnn_gpsr_rounds = rnn_gpsr_rounds
        self.rnn_gpsr_feedback_fraction = rnn_gpsr_feedback_fraction
        self.rnn_gpsr_quality_gate = rnn_gpsr_quality_gate
        self.rnn_gpsr_maxsize = rnn_gpsr_maxsize
        self.topn = topn
        # -- Constants parameters
        self.should_optimize_constants = should_optimize_constants
        self.child_refinement = child_refinement
        self.optimizer_algorithm = optimizer_algorithm
        self.optimizer_nrestarts = optimizer_nrestarts
        self.optimizer_f_calls_limit = optimizer_f_calls_limit
        self.optimize_probability = optimize_probability
        self.optimizer_iterations = optimizer_iterations
        self.perturbation_factor = perturbation_factor
        self.probability_negate_constant = probability_negate_constant
        # -- Selection parameters
        self.tournament_selection_n = tournament_selection_n
        self.tournament_selection_p = tournament_selection_p
        self.parent_selection = parent_selection
        self.epsilon = epsilon
        self.epsilon_mode = epsilon_mode
        self.survival_strategy = survival_strategy
        # -- Performance parameters
        self.parallelism = parallelism
        self.procs = procs
        self.cluster_manager = cluster_manager
        self.heap_size_hint_in_bytes = heap_size_hint_in_bytes
        self.worker_timeout = worker_timeout
        self.worker_imports = worker_imports
        self.batching = batching
        self.batch_size = batch_size
        self.fast_cycle = fast_cycle
        self.turbo = turbo
        self.bumper = bumper
        self.precision = precision
        self.autodiff_backend = autodiff_backend
        self.random_state = random_state
        self.deterministic = deterministic
        self.warm_start = warm_start
        self.guesses = guesses
        # Additional runtime parameters
        # - Runtime user interface
        self.verbosity = verbosity
        self.update_verbosity = update_verbosity
        self.print_precision = print_precision
        self.progress = progress
        if type(return_statistics) is not bool:
            raise TypeError("return_statistics must be a bool")
        self.return_statistics = return_statistics
        self._search_stats = None
        self._search_stats_status = "disabled"
        self.logger_spec = logger_spec
        self.input_stream = input_stream
        # - Project management
        self.run_id = run_id
        self.output_directory = output_directory
        self.temp_equation_file = temp_equation_file
        self.tempdir = tempdir
        self.delete_tempfiles = delete_tempfiles
        self.update = update
        self.output_jax_format = output_jax_format
        self.output_torch_format = output_torch_format
        self.extra_sympy_mappings = extra_sympy_mappings
        self.extra_jax_mappings = extra_jax_mappings
        self.extra_torch_mappings = extra_torch_mappings
        # Pre-modelling transformation
        self.select_k_features = select_k_features
        self.auto_feature_engineering = auto_feature_engineering
        self.feature_engineering_config = feature_engineering_config

        # Once all valid parameters have been assigned handle the
        # deprecated kwargs
        if len(kwargs) > 0:  # pragma: no cover
            for k, v in kwargs.items():
                # Handle renamed kwargs
                if k in DEPRECATED_KWARGS:
                    updated_kwarg_name = DEPRECATED_KWARGS[k]
                    setattr(self, updated_kwarg_name, v)
                    warnings.warn(
                        f"`{k}` has been renamed to `{updated_kwarg_name}` in MySRRegressor. "
                        "Please use that instead.",
                        FutureWarning,
                    )
                elif k == "multithreading":
                    # Specific advice given in `_map_parallelism_params`
                    self.multithreading: bool | None = v
                # Handle kwargs that have been moved to the fit method
                elif k in ["weights", "variable_names"]:
                    warnings.warn(
                        f"`{k}` is a data-dependent parameter and should be passed when fit is called. "
                        f"Ignoring parameter; please pass `{k}` during the call to fit instead.",
                        FutureWarning,
                    )
                elif k == "julia_project":
                    warnings.warn(
                        "The `julia_project` parameter has been deprecated. To use a custom "
                        "julia project, please see `https://ai.damtp.cam.ac.uk/pysr/backend`.",
                        FutureWarning,
                    )
                elif k == "julia_kwargs":
                    warnings.warn(
                        "The `julia_kwargs` parameter has been deprecated. To pass custom "
                        "keyword arguments to the julia backend, you should use environment variables. "
                        "See the Julia documentation for more information.",
                        FutureWarning,
                    )
                else:
                    suggested_keywords = _suggest_keywords(MySRRegressor, k)
                    err_msg = (
                        f"`{k}` is not a valid keyword argument for MySRRegressor."
                    )
                    if len(suggested_keywords) > 0:
                        err_msg += f" Did you mean {', '.join(f'`{s}`' for s in suggested_keywords)}?"
                    raise TypeError(err_msg)

    def _effective_rnn_gpsr_ncycles_per_iteration(self):
        current = self.rnn_gpsr_ncycles_per_iteration
        legacy = self.rnn_gpsr_cycles
        if current is not None and legacy is not None and current != legacy:
            raise ValueError(
                "`rnn_gpsr_cycles` and `rnn_gpsr_ncycles_per_iteration` "
                "must match when both are provided"
            )
        return current if current is not None else (4 if legacy is None else legacy)

    @property
    def search_stats_(self) -> dict[str, Any] | None:
        """Search diagnostics without marking an untrained estimator fitted."""
        return getattr(self, "_search_stats", None)

    @search_stats_.setter
    def search_stats_(self, value: dict[str, Any] | None) -> None:
        self._search_stats = value

    @property
    def search_stats_status_(self) -> str:
        """Explain whether statistics are available for the latest search."""
        return getattr(self, "_search_stats_status", "disabled")

    @search_stats_status_.setter
    def search_stats_status_(self, value: str) -> None:
        self._search_stats_status = value

    @property
    def feature_selection_report_(self) -> dict[str, Any] | None:
        """Selector diagnostics, without marking an untrained estimator fitted."""
        return getattr(self, "_feature_selection_report", None)

    @feature_selection_report_.setter
    def feature_selection_report_(self, value: dict[str, Any] | None) -> None:
        self._feature_selection_report = value

    def __sklearn_is_fitted__(self) -> bool:
        return getattr(self, "equations_", None) is not None

    @staticmethod
    def _reject_removed_parameters(parameters):
        removed = {
            *_REMOVED_DIMENSION_PARAMETERS,
            "operators",
            "type_spec",
            "population_profile_groups",
            "afe_profile",
            "elementwise_loss",
            "loss_function_expression",
            "loss",
            "full_objective",
            "default_mutations",
            "mutations",
            "default_plugins",
            "plugins",
            "denoise",
            "Xresampled",
        }
        supplied = removed.intersection(parameters)
        if supplied:
            if supplied.intersection({"denoise", "Xresampled"}):
                raise TypeError(
                    "Removed frontend parameter(s): "
                    + ", ".join(sorted(supplied))
                    + ". Preprocess your data before calling fit(X, y)."
                )
            if supplied.intersection(_REMOVED_DIMENSION_PARAMETERS):
                raise TypeError(
                    "Removed frontend parameter(s): "
                    + ", ".join(sorted(supplied))
                    + ". Set formula_type on MySRRegressor and pass "
                    "X_dimensions/y_dimensions to fit. Use dimension vectors or "
                    "mappings; unit strings and soft dimensional penalties are removed."
                )
            if supplied.intersection(
                {"default_mutations", "mutations", "default_plugins", "plugins"}
            ):
                raise TypeError(
                    "Removed frontend parameter(s): "
                    + ", ".join(sorted(supplied))
                    + ". Use weight_*, perturbation_factor, probability_negate_constant, "
                    "annealing/alpha and use_frequency/use_frequency_in_tournament."
                )
            raise TypeError(
                "Removed frontend parameter(s): "
                + ", ".join(sorted(supplied))
                + ". Use binary_operators/unary_operators and population_profiles "
                "with share and afe fields; use loss_function(expression, dataset, options) "
                "for custom losses. Custom value types are backend-only."
            )

    @classmethod
    def from_file(
        cls,
        equation_file: None = None,  # Deprecated
        *,
        run_directory: PathLike,
        binary_operators: list[str] | None = None,
        unary_operators: list[str] | None = None,
        n_features_in: int | None = None,
        feature_names_in: ArrayLike[str] | None = None,
        selection_mask: NDArray[np.bool_] | None = None,
        nout: int = 1,
        **mysr_kwargs,
    ) -> MySRRegressor:
        """
        Create a model from a saved model checkpoint or equation file.

        Parameters
        ----------
        run_directory : str
            The directory containing outputs from a previous run.
            This is of the form `[output_directory]/[run_id]`.
            Default is `None`.
        binary_operators : list[str]
            The same binary operators used when creating the model.
            Not needed if loading from a pickle file.
        unary_operators : list[str]
            The same unary operators used when creating the model.
            Not needed if loading from a pickle file.
        n_features_in : int
            Number of features passed to the model.
            Not needed if loading from a pickle file.
        feature_names_in : list[str]
            Names of the features passed to the model.
            Not needed if loading from a pickle file.
        selection_mask : NDArray[np.bool_]
            If using `select_k_features`, you must pass `model.selection_mask_` here.
            Not needed if loading from a pickle file.
        nout : int
            Number of outputs of the model.
            Not needed if loading from a pickle file.
            Default is `1`.
        **mysr_kwargs : dict
            Any other keyword arguments to initialize the MySRRegressor object.
            These will overwrite those stored in the pickle file.
            Not needed if loading from a pickle file.

        Returns
        -------
        model : MySRRegressor
            The model with fitted equations.
        """
        cls._reject_removed_parameters(mysr_kwargs)
        if equation_file is not None:
            raise ValueError(
                "Passing `equation_file` is deprecated and no longer compatible with "
                "the most recent versions of MySR's backend. Please pass `run_directory` "
                "instead, which contains all checkpoint files."
            )

        pkl_filename = Path(run_directory) / "checkpoint.pkl"
        if pkl_filename.exists():
            mysr_logger.info(f"Attempting to load model from {pkl_filename}...")
            assert binary_operators is None
            assert unary_operators is None
            assert n_features_in is None
            with open(pkl_filename, "rb") as f:
                model = cast("MySRRegressor", pkl.load(f))

            # Update any parameters if necessary, such as
            # extra_sympy_mappings:
            model.set_params(**mysr_kwargs)

            if "equations_" not in model.__dict__ or model.equations_ is None:
                model.refresh()
            else:
                model._restore_julia_backed_columns()

            if not isinstance(
                model.expression_spec_, (ExpressionSpec, TemplateExpressionSpec)
            ):
                warnings.warn(
                    "Loading a checkpoint with a custom expression spec is not fully "
                    "supported, as it relies on dynamic Julia objects. This may result "
                    "in unexpected behavior.",
                )

            return model
        else:
            mysr_logger.info(
                f"Checkpoint file {pkl_filename} does not exist. "
                "Attempting to recreate model from scratch..."
            )
            if (
                isinstance(nout, (bool, np.bool_))
                or not isinstance(nout, (int, np.integer))
                or nout < 1
            ):
                raise ValueError("`nout` must be a positive integer.")
            csv_filenames = (
                [
                    Path(run_directory) / f"hall_of_fame_output{i}.csv"
                    for i in range(1, nout + 1)
                ]
                if nout > 1
                else [Path(run_directory) / "hall_of_fame.csv"]
            )
            for csv_filename in csv_filenames:
                csv_filename_bak = csv_filename.with_suffix(".csv.bak")
                if not csv_filename.exists() and not csv_filename_bak.exists():
                    raise FileNotFoundError(
                        f"Hall of fame file `{csv_filename}` or `{csv_filename_bak}` does not exist. "
                        "Please pass a `run_directory` containing every output's frontier "
                        "or a valid checkpoint file."
                    )
            if binary_operators is None and unary_operators is None:
                raise ValueError(
                    "When recreating a model from CSV backups you must provide "
                    "`binary_operators` or `unary_operators`."
                )
            assert n_features_in is not None
            model = cls(
                binary_operators=binary_operators,
                unary_operators=unary_operators,
                **mysr_kwargs,
            )
            model.nout_ = nout
            model.n_features_in_ = n_features_in

            if feature_names_in is None:
                model.feature_names_in_ = np.array(
                    [f"x{i}" for i in range(n_features_in)]
                )
                model.display_feature_names_in_ = np.array(
                    [f"x{_subscriptify(i)}" for i in range(n_features_in)]
                )
            else:
                assert len(feature_names_in) == n_features_in
                model.feature_names_in_ = feature_names_in
                model.display_feature_names_in_ = feature_names_in

            if selection_mask is None:
                model.selection_mask_ = np.ones(n_features_in, dtype=np.bool_)
            else:
                model.selection_mask_ = selection_mask

            model.refresh(run_directory=run_directory)
            model.search_stats_ = None
            model.search_stats_status_ = "csv_recovery"

            return model

    def __repr__(self) -> str:
        """
        Print all current equations fitted by the model.

        The string `>>>>` denotes which equation is selected by the
        `model_selection`.
        """
        if not hasattr(self, "equations_") or self.equations_ is None:
            return "MySRRegressor.equations_ = None"

        output = "MySRRegressor.equations_ = [\n"

        equations = self.equations_
        if not isinstance(equations, list):
            all_equations = [equations]
        else:
            all_equations = equations

        for i, equations in enumerate(all_equations):
            selected = pd.Series([""] * len(equations), index=equations.index)
            chosen_row = idx_model_selection(
                equations,
                self.model_selection,
                loss_tolerance=getattr(self, "model_selection_loss_tolerance", 0.0),
            )
            selected[chosen_row] = ">>>>"
            repr_equations = pd.DataFrame(
                dict(
                    pick=selected,
                    **(
                        {"score": equations["score"]}
                        if "score" in equations.columns
                        else {}
                    ),
                    equation=equations["equation"],
                    loss=equations["loss"],
                    complexity=equations["complexity"],
                )
            )

            if len(all_equations) > 1:
                output += "[\n"

            for line in repr_equations.__repr__().split("\n"):
                output += "\t" + line + "\n"

            if len(all_equations) > 1:
                output += "]"

            if i < len(all_equations) - 1:
                output += ", "

        output += "]"
        return output

    def __getstate__(self) -> dict[str, Any]:
        """
        Handle pickle serialization for MySRRegressor.

        The Scikit-learn standard requires estimators to be serializable via
        `pickle.dumps()`. However, some attributes do not support pickling
        and need to be hidden, such as the JAX and Torch representations.
        """
        return _encode_checkpoint_state(self, logger=mysr_logger)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(_decode_checkpoint_state(state))

    def _checkpoint(self):
        """Save the model's current state to a checkpoint file.

        This should only be used internally by MySRRegressor.
        """
        checkpoint_path = self.get_pkl_filename()
        previous_show_pickle_warnings = getattr(self, "show_pickle_warnings_", True)
        # Same directory as the destination, so `os.replace` stays atomic and a
        # failed pickle cannot truncate an existing checkpoint:
        temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        self.show_pickle_warnings_ = False
        try:
            with open(temporary_path, "wb") as checkpoint_file:
                try:
                    pkl.dump(self, checkpoint_file)
                except Exception as e:  # noqa: BLE001 - checkpointing must not abort fit
                    mysr_logger.debug(f"Error checkpointing model: {e}")
                    return
            os.replace(temporary_path, checkpoint_path)
        finally:
            self.show_pickle_warnings_ = previous_show_pickle_warnings
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as e:
                mysr_logger.debug(f"Error cleaning up temporary checkpoint file: {e}")

    def get_pkl_filename(self) -> Path:
        path = Path(self.output_directory_) / self.run_id_ / "checkpoint.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def equations(self):  # pragma: no cover
        warnings.warn(
            "MySRRegressor.equations is now deprecated. "
            "Please use MySRRegressor.equations_ instead.",
            FutureWarning,
        )
        return self.equations_

    @property
    def julia_options_(self):
        """The deserialized julia options."""
        stream = getattr(self, "julia_options_stream_", None)
        if stream is None:
            return None
        self._define_julia_expression_types()
        return jl_deserialize(stream)

    @property
    def julia_state_(self):
        """The deserialized state."""
        stream = getattr(self, "julia_state_stream_", None)
        if stream is None:
            return None
        self._define_julia_expression_types()
        return cast(
            tuple[VectorValue, AnyValue] | None,
            jl_deserialize(stream),
        )

    @property
    def raw_julia_state_(self):
        warnings.warn(
            "MySRRegressor.raw_julia_state_ is now deprecated. "
            "Please use MySRRegressor.julia_state_ instead, or julia_state_stream_ "
            "for the raw stream of bytes.",
            FutureWarning,
        )
        return self.julia_state_

    @property
    def expression_spec_(self):
        return self.expression_spec or ExpressionSpec()

    def _supports_export(self, format: str) -> bool:
        return bool(getattr(self.expression_spec_, f"supports_{format}"))

    def _has_julia_backed_equations(self) -> bool:
        """Whether `equations_` holds live Julia objects that cannot be pickled."""
        return isinstance(self.expression_spec_, TemplateExpressionSpec)

    def _define_julia_expression_types(self) -> None:
        """Define the Julia types needed to deserialize `julia_state_stream_`."""
        if isinstance(self.expression_spec_, TemplateExpressionSpec):
            self.expression_spec_.julia_expression_spec()
        if self.loss_function is not None and not getattr(
            self, "_custom_loss_runtime_defined_", False
        ):
            jl.seval(self.loss_function)
            self._custom_loss_runtime_defined_ = True

    def _restore_julia_backed_columns(self) -> None:
        """Rebuild the Julia-backed equation columns dropped by pickling."""
        if not self._has_julia_backed_equations():
            return
        equations = getattr(self, "equations_", None)
        frames = equations if isinstance(equations, list) else [equations]
        if any(
            isinstance(frame, pd.DataFrame) and "lambda_format" not in frame.columns
            for frame in frames
        ):
            self.refresh()

    def get_best(
        self, index: int | list[int] | None = None
    ) -> pd.Series | list[pd.Series]:
        """
        Get best equation using `model_selection`.

        Parameters
        ----------
        index : int | list[int]
            If you wish to select a particular equation from `self.equations_`,
            give the row number here. This overrides the `model_selection`
            parameter. If there are multiple output features, then pass
            a list of indices with the order the same as the output feature.

        Returns
        -------
        best_equation : pandas.Series
            Dictionary representing the best expression found.

        Raises
        ------
        NotImplementedError
            Raised when an invalid model selection strategy is provided.
        """
        check_is_fitted(self, attributes=["equations_"])
        self._restore_julia_backed_columns()

        frames = (
            self.equations_ if isinstance(self.equations_, list) else [self.equations_]
        )
        for output, frame in enumerate(frames):
            if frame is None or frame.empty:
                output_name = f" for output {output}" if len(frames) > 1 else ""
                raise ValueError(
                    f"No equations are available{output_name}. The search may have "
                    "ended before finding a valid expression. Inspect the saved "
                    "frontier and search logs, then check the data, operators, "
                    "constraints and search budget."
                )

        if index is not None:
            if isinstance(self.equations_, list):
                if not isinstance(index, list):
                    raise TypeError(
                        "With multiple output features, index must be a list."
                    )
                if len(index) != len(self.equations_):
                    raise ValueError(
                        "With multiple output features, index must contain one row index per output."
                    )
                if any(
                    isinstance(i, (bool, np.bool_))
                    or not isinstance(i, (int, np.integer))
                    for i in index
                ):
                    raise TypeError("Every equation row index must be an integer.")
                return [eq.iloc[i] for eq, i in zip(self.equations_, index)]
            else:
                if isinstance(index, (bool, np.bool_)) or not isinstance(
                    index, (int, np.integer)
                ):
                    raise TypeError(
                        "With one output feature, index must be an integer."
                    )
                equations_ = cast(pd.DataFrame, self.equations_)
                return cast(pd.Series, equations_.iloc[index])

        if isinstance(self.equations_, list):
            return [
                cast(
                    pd.Series,
                    eq.loc[
                        idx_model_selection(
                            eq,
                            self.model_selection,
                            loss_tolerance=getattr(
                                self, "model_selection_loss_tolerance", 0.0
                            ),
                        )
                    ],
                )
                for eq in self.equations_
            ]
        else:
            equations_ = cast(pd.DataFrame, self.equations_)
            return cast(
                pd.Series,
                equations_.loc[
                    idx_model_selection(
                        equations_,
                        self.model_selection,
                        loss_tolerance=getattr(
                            self, "model_selection_loss_tolerance", 0.0
                        ),
                    )
                ],
            )

    @property
    def equation_file_(self):
        raise NotImplementedError(
            "MySRRegressor.equation_file_ is now deprecated. "
            "Please use MySRRegressor.output_directory_ and MySRRegressor.run_id_ "
            "instead. For loading, you should pass `run_directory`."
        )

    def _setup_equation_file(self):
        """Set the pathname of the output directory."""
        if self.warm_start and (
            hasattr(self, "run_id_") or hasattr(self, "output_directory_")
        ):
            assert hasattr(self, "output_directory_")
            assert hasattr(self, "run_id_")
            if self.run_id is not None:
                assert self.run_id_ == self.run_id
            if self.output_directory is not None:
                assert self.output_directory_ == self.output_directory
        else:
            if self.temp_equation_file:
                if self.tempdir is not None:
                    Path(self.tempdir).mkdir(parents=True, exist_ok=True)
                self.output_directory_ = tempfile.mkdtemp(dir=self.tempdir)
            else:
                self.output_directory_ = (
                    "outputs"
                    if self.output_directory is None
                    else self.output_directory
                )
            self.run_id_ = (
                cast(str, SymbolicRegression.SearchUtilsModule.generate_run_id())
                if self.run_id is None
                else self.run_id
            )
            if self.temp_equation_file:
                assert self.output_directory is None

    def _clear_equation_file_contents(self):
        self.equation_file_contents_ = None

    def _operators_from_params(self) -> dict[int, list[str]]:
        operators = {
            2: (
                self.binary_operators.copy()
                if self.binary_operators is not None
                else ["+", "-", "/", "*"]
            )
        }
        if self.unary_operators is not None:
            operators[1] = self.unary_operators.copy()
        return operators

    def _julia_expression_spec(self) -> AnyValue:
        return self.expression_spec_.julia_expression_spec()

    def _validate_exponent_policy(self):
        policy = build_exponent_policy(
            getattr(self, "exponent_mode", None),
            getattr(self, "exponent_range", None),
            getattr(self, "exponent_max_denominator", None),
            operators=self._operators_from_params(),
            precision=self.precision,
        )
        if (
            self.warm_start
            and getattr(self, "julia_state_stream_", None) is not None
            and policy != getattr(self, "_fitted_exponent_policy_", None)
        ):
            raise ValueError(
                "Cannot warm-start after changing the exponent policy. "
                "Start a new search with warm_start=False."
            )
        return policy

    def _validate_survival_strategy(self) -> None:
        supported = "'regularized_evolution' or 'age_fitness_pareto'"
        if self.survival_strategy == "competitive_age_fitness":
            raise ValueError(
                "`survival_strategy='competitive_age_fitness'` has been removed. "
                f"Choose {supported} and start a new search with `warm_start=False`."
            )
        if self.survival_strategy not in (
            "regularized_evolution",
            "age_fitness_pareto",
        ):
            raise ValueError(f"`survival_strategy` must be {supported}.")

    def _validate_and_modify_params(self) -> _DynamicallySetParams:
        """
        Ensure parameters passed at initialization are valid.

        Also returns a dictionary of parameters to update from their
        values given at initialization.

        Returns
        -------
        packed_modified_params : dict
            Dictionary of parameters to modify from their initialized
            values. For example, default parameters are set here
            when a parameter is left set to `None`.
        """
        self._validate_survival_strategy()
        operator_counts = {
            arity: len(ops) for arity, ops in self._operators_from_params().items()
        }
        normalize_generation_weights(self.operator_generation_weights, operator_counts)
        normalize_generation_exploration(self.operator_generation_exploration)
        for profile in normalize_profiles(self.population_profiles, self.populations) or []:
            normalize_generation_weights(
                profile.get("operator_generation_weights"), operator_counts
            )
        validate_loss_tolerance(
            getattr(self, "model_selection_loss_tolerance", 0.0)
        )
        self._validate_exponent_policy()

        if self.loss_preset not in _LOSS_PRESETS:
            raise ValueError(
                f"Unsupported loss_preset {self.loss_preset!r}; choose one of "
                f"{sorted(_LOSS_PRESETS)}"
            )
        if self.uncertainty_mode not in {"none", "symmetry", "asymmetry"}:
            raise ValueError(
                "uncertainty_mode must be 'none', 'symmetry', or 'asymmetry'"
            )
        if not np.isfinite(self.robust_delta) or self.robust_delta <= 0:
            raise ValueError("robust_delta must be finite and positive")
        if not np.isfinite(self.student_nu) or self.student_nu <= 0:
            raise ValueError("student_nu must be finite and positive")
        if self.loss_preset == "gaussian_nll" and self.uncertainty_mode != "symmetry":
            raise ValueError("gaussian_nll requires uncertainty_mode='symmetry'")
        if (
            self.loss_preset in _ASYMMETRIC_LOSS_PRESETS
            and self.uncertainty_mode != "asymmetry"
        ):
            raise ValueError(
                f"{self.loss_preset} requires uncertainty_mode='asymmetry'"
            )
        if self.uncertainty_mode == "asymmetry" and self.loss_preset not in (
            "default",
            *_ASYMMETRIC_LOSS_PRESETS,
        ):
            raise ValueError(
                "uncertainty_mode='asymmetry' requires an asymmetric loss preset "
                "or loss_preset='default'"
            )
        likelihood_preset = self.loss_preset in {
            "gaussian_nll",
            "asymmetric_gaussian_nll",
            "asymmetric_student_t_nll",
        } or (self.uncertainty_mode == "asymmetry" and self.loss_preset == "default")
        if likelihood_preset and self.loss_scale == "log":
            raise ValueError(
                "Likelihood loss presets can be negative; use loss_scale='linear'"
            )
        if self.loss_function is not None and not isinstance(self.loss_function, str):
            raise TypeError("loss_function must be Julia source as a string or None")
        if self.loss_preset != "default" and self.loss_function is not None:
            raise ValueError(
                "Built-in loss_preset cannot be combined with a custom loss function"
            )
        if self.uncertainty_mode != "none" and self.loss_function is not None:
            raise ValueError(
                "uncertainty-aware presets cannot be combined with a custom loss function"
            )
        if not isinstance(self.search_surrogate_enabled, bool):
            raise TypeError("search_surrogate_enabled must be a bool")
        self._validate_search_surrogate_parent_options()
        if self.search_surrogate_model != "knn":
            raise ValueError("search_surrogate_model must be 'knn'")
        for name in (
            "search_surrogate_warmup_evals",
            "search_surrogate_probe_size",
            "search_surrogate_neighbors",
            "search_surrogate_max_samples",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "search_surrogate_true_eval_fraction",
            "search_surrogate_exploration_fraction",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        for name in (
            "search_surrogate_uncertainty_scale",
            "search_surrogate_reject_margin",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.tournament_selection_n >= self.population_size:
            raise ValueError(
                "`tournament_selection_n` parameter must be smaller than `population_size`."
            )
        if self.child_refinement not in ("none", "safe", "thorough"):
            raise ValueError(
                "`child_refinement` must be 'none', 'safe', or 'thorough'."
            )
        if self.parent_selection not in ("tournament", "epsilon_lexicase"):
            raise ValueError(
                "`parent_selection` must be 'tournament' or 'epsilon_lexicase'."
            )
        if self.epsilon_mode not in ("mad", "mad_population", "absolute", "relative"):
            raise ValueError(
                "`epsilon_mode` must be 'mad', 'mad_population', 'absolute', or 'relative'."
            )
        if self.epsilon is None:
            if self.epsilon_mode not in ("mad", "mad_population"):
                raise ValueError(
                    "`epsilon` is required for 'absolute' and 'relative' modes."
                )
        else:
            try:
                epsilon = float(self.epsilon)
            except (TypeError, ValueError) as exc:
                raise ValueError("`epsilon` must be finite and non-negative.") from exc
            if not np.isfinite(epsilon) or epsilon < 0:
                raise ValueError("`epsilon` must be finite and non-negative.")
        if self.rnn_gpsr_seed_strategy not in {"legacy", "profile_diverse"}:
            raise ValueError(
                "`rnn_gpsr_seed_strategy` must be 'legacy' or 'profile_diverse'"
            )
        if isinstance(
            self.rnn_gpsr_diversity_fraction, (bool, np.bool_)
        ) or not isinstance(self.rnn_gpsr_diversity_fraction, Real):
            raise TypeError("`rnn_gpsr_diversity_fraction` must be a real number")
        if (
            not np.isfinite(self.rnn_gpsr_diversity_fraction)
            or not 0 <= self.rnn_gpsr_diversity_fraction <= 1
        ):
            raise ValueError("`rnn_gpsr_diversity_fraction` must be finite in [0, 1]")
        if (
            self.rnn_gpsr_seed_strategy == "legacy"
            and self.population_profiles is not None
            and any(
                any(
                    profile.get(key) is not None
                    for key in (
                        "rnn_gpsr_seeding",
                        "rnn_gpsr_seed_fraction",
                        "rnn_gpsr_diversity_fraction",
                    )
                )
                for profile in self.population_profiles
            )
        ):
            raise ValueError(
                "Legacy RNN strategy does not support profile RNN overrides"
            )
        if not isinstance(self.rnn_gpsr_seeding, bool):
            raise TypeError("`rnn_gpsr_seeding` must be a bool")
        if not 0.0 <= self.rnn_gpsr_seed_fraction <= 1.0:
            raise ValueError("`rnn_gpsr_seed_fraction` must be in [0, 1]")
        if self.rnn_gpsr_candidate_count < 8:
            raise ValueError("`rnn_gpsr_candidate_count` must be at least 8")
        if self.rnn_gpsr_proposal_count < 1:
            raise ValueError("`rnn_gpsr_proposal_count` must be positive")
        rnn_gpsr_ncycles = self._effective_rnn_gpsr_ncycles_per_iteration()
        for name in (
            "rnn_gpsr_populations",
            "rnn_gpsr_population_size",
            "rnn_gpsr_niterations",
            "rnn_gpsr_ncycles_per_iteration",
        ):
            value = (
                rnn_gpsr_ncycles
                if name == "rnn_gpsr_ncycles_per_iteration"
                else getattr(self, name)
            )
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"`{name}` must be an integer")
        if self.rnn_gpsr_populations < 1:
            raise ValueError("`rnn_gpsr_populations` must be positive")
        if self.rnn_gpsr_population_size < 1:
            raise ValueError("`rnn_gpsr_population_size` must be positive")
        if self.rnn_gpsr_niterations < 1:
            raise ValueError("`rnn_gpsr_niterations` must be positive")
        if rnn_gpsr_ncycles < 0:
            raise ValueError("`rnn_gpsr_ncycles_per_iteration` must be non-negative")
        if self.rnn_hidden_size < 1:
            raise ValueError("`rnn_hidden_size` must be positive")
        if self.rnn_cell not in ("lstm", "gru"):
            raise ValueError("`rnn_cell` must be either 'lstm' or 'gru'")
        if self.rnn_embedding_size < 1:
            raise ValueError("`rnn_embedding_size` must be positive")
        if self.rnn_num_layers < 1:
            raise ValueError("`rnn_num_layers` must be positive")
        if self.rnn_learning_rate <= 0.0:
            raise ValueError("`rnn_learning_rate` must be positive")
        if self.rnn_weight_decay < 0.0:
            raise ValueError("`rnn_weight_decay` must be non-negative")
        if self.rnn_epochs < 1:
            raise ValueError("`rnn_epochs` must be positive")
        if self.rnn_patience < 1:
            raise ValueError("`rnn_patience` must be positive")
        if self.rnn_entropy_weight < 0.0:
            raise ValueError("`rnn_entropy_weight` must be non-negative")
        if not 0.0 < self.rnn_validation_fraction < 0.5:
            raise ValueError("`rnn_validation_fraction` must be in (0, 0.5)")
        if not -1.0 <= self.rnn_min_validation_spearman <= 1.0:
            raise ValueError("`rnn_min_validation_spearman` must be in [-1, 1]")
        if not 0.0 < self.rnn_top_fraction <= 1.0:
            raise ValueError("`rnn_top_fraction` must be in (0, 1]")
        if self.rnn_rank_loss_weight < 0.0:
            raise ValueError("`rnn_rank_loss_weight` must be non-negative")
        if self.rnn_diversity_weight < 0.0:
            raise ValueError("`rnn_diversity_weight` must be non-negative")
        if self.rnn_length_penalty < 0.0:
            raise ValueError("`rnn_length_penalty` must be non-negative")
        if self.rnn_sampling_temperature <= 0.0:
            raise ValueError("`rnn_sampling_temperature` must be positive")
        if (
            not isinstance(self.rnn_sampling_top_k, int)
            or isinstance(self.rnn_sampling_top_k, bool)
            or self.rnn_sampling_top_k < 0
        ):
            raise ValueError("`rnn_sampling_top_k` must be a non-negative integer")
        if not 0.0 < self.rnn_sampling_top_p <= 1.0:
            raise ValueError("`rnn_sampling_top_p` must be in (0, 1]")
        if not 0.0 <= self.rnn_replay_fraction <= 1.0:
            raise ValueError("`rnn_replay_fraction` must be in [0, 1]")
        if self.rnn_elite_supervision_weight < 0:
            raise ValueError("`rnn_elite_supervision_weight` must be non-negative")
        if self.rnn_gpsr_rounds < 1:
            raise ValueError("`rnn_gpsr_rounds` must be positive")
        if not 0.0 <= self.rnn_gpsr_feedback_fraction <= 1.0:
            raise ValueError("`rnn_gpsr_feedback_fraction` must be in [0, 1]")
        if not isinstance(self.rnn_gpsr_quality_gate, bool):
            raise TypeError("`rnn_gpsr_quality_gate` must be a bool")
        if self.rnn_gpsr_maxsize is not None and not (
            1 <= self.rnn_gpsr_maxsize <= self.maxsize
        ):
            raise ValueError("`rnn_gpsr_maxsize` must be in [1, maxsize]")

        if self.maxsize > 40:
            warnings.warn(
                "Note: Using a large maxsize for the equation search will be "
                "exponentially slower and use significant memory."
            )
        elif self.maxsize < 7:
            raise ValueError("MySR requires a maxsize of at least 7")

        # NotImplementedError - Values that could be supported at a later time
        if self.optimizer_algorithm not in VALID_OPTIMIZER_ALGORITHMS:
            raise NotImplementedError(
                f"MySR currently only supports the following optimizer algorithms: {VALID_OPTIMIZER_ALGORITHMS}"
            )

        param_container = _DynamicallySetParams(
            operators={2: ["+", "-", "/", "*"]},
            maxdepth=self.maxsize,
            constraints={},
            batch_size=None,
            update_verbosity=int(self.verbosity),
            progress=self.progress,
            warmup_maxsize_by=0.0,
        )

        # Convert binary_operators/unary_operators to operators format if needed
        param_container.operators = self._operators_from_params()

        for param_name in (field.name for field in fields(_DynamicallySetParams)):
            if param_name == "operators":
                # This internal map is derived solely from the two public lists.
                continue
            user_param_value = getattr(self, param_name)
            if user_param_value is None and param_name != "batch_size":
                # Leave as the default in DynamicallySetParams
                # (except for batch_size, which we want to keep as None)
                ...
            else:
                # If user has specified it, we will override the default.
                # However, there are some special cases to mutate it:
                new_param_value = _mutate_parameter(param_name, user_param_value)
                setattr(param_container, param_name, new_param_value)
        # TODO: This should just be part of the __init__ of _DynamicallySetParams

        assert param_container.operators and any(
            len(ops) > 0 for ops in param_container.operators.values()
        ), "At least one operator must be provided."

        return param_container

    def _validate_and_set_fit_params(
        self,
        X,
        y,
        weights,
        sigma,
        sigma_minus,
        sigma_plus,
        variable_names,
        complexity_of_variables,
        X_dimensions,
        y_dimensions,
    ) -> tuple[
        ndarray,
        ndarray,
        ndarray | None,
        ndarray | None,
        ndarray | None,
        ndarray | None,
        ArrayLike[str],
        float | list[float] | None,
        ArrayLike[str] | None,
        str | ArrayLike[str] | None,
    ]:
        """
        Validate the parameters passed to the :term`fit` method.

        This method also sets the `nout_` attribute.

        Parameters
        ----------
        X : ndarray | pandas.DataFrame
            Training data of shape `(n_samples, n_features)`.
        y : ndarray | pandas.DataFrame}
            Target values of shape `(n_samples,)` or `(n_samples, n_targets)`.
            Will be cast to `X`'s dtype if necessary.
        weights : ndarray | pandas.DataFrame
            Weight array of the same shape as `y`.
            Each element is how to weight the mean-square-error loss
            for that particular element of y.
        variable_names : ndarray of length n_features
            Names of each feature in the training dataset, `X`.
        complexity_of_variables : int | float | list[int | float]
            Complexity of each feature in the training dataset, `X`.
        X_dimensions : list[dimension vectors] of length n_features
            Dimension vectors of each feature in the training dataset, `X`.
        y_dimensions : dimension vector | list[dimension vectors] of length n_out
            Dimension vector(s) of the target dataset, `y`.

        Returns
        -------
        X_validated : ndarray of shape (n_samples, n_features)
            Validated training data.
        y_validated : ndarray of shape (n_samples,) or (n_samples, n_targets)
            Validated target data.
        variable_names_validated : list[str] of length n_features
            Validated list of variable names for each feature in `X`.
        X_dimensions : list[dimension vectors] of length n_features
            Validated dimensions for `X`.
        y_dimensions : dimension vector | list[dimension vectors] of length n_out
            Validated dimensions for `y`.

        """
        if isinstance(X, pd.DataFrame):
            if variable_names is not None:
                variable_names = None
                warnings.warn(
                    "`variable_names` has been reset to `None` as `X` is a DataFrame. "
                    "Using DataFrame column names instead."
                )

            cols_str = X.columns.astype(str)
            _check_unique_feature_names(cols_str.str.replace(" ", "_", regex=False))
            if cols_str.str.contains(" ").any():
                X = X.copy(deep=False)
                X.columns = cols_str.str.replace(" ", "_")
                warnings.warn(
                    "Spaces in DataFrame column names are not supported. "
                    "Spaces have been replaced with underscores. \n"
                    "Please rename the columns to valid names."
                )
        elif variable_names is not None and any(" " in name for name in variable_names):
            variable_names = [name.replace(" ", "_") for name in variable_names]
            warnings.warn(
                "Spaces in `variable_names` are not supported. "
                "Spaces have been replaced with underscores. \n"
                "Please use valid names instead."
            )
        if variable_names is not None:
            _check_unique_feature_names(variable_names)

        # Data validation and feature name fetching via sklearn
        # This method sets the n_features_in_ attribute
        if weights is not None:
            weights = check_array(weights, ensure_2d=False)
            check_consistent_length(weights, y)
            y_shape = np.shape(y)
            single_output = len(y_shape) == 1 or (len(y_shape) == 2 and y_shape[1] == 1)
            if weights.shape != y_shape and not (
                single_output and weights.shape in {(len(y), 1), (len(y),)}
            ):
                raise ValueError(
                    f"`weights` must have the same shape as y; got "
                    f"{weights.shape} and {y_shape}."
                )
            if np.any(weights < 0) or not np.all(np.isfinite(weights)):
                raise ValueError("`weights` must contain finite, non-negative values.")
            if np.any(~np.any(weights > 0, axis=0)):
                raise ValueError("`weights` must have a positive sum for every output.")
        uncertainty_values = {
            "sigma": sigma,
            "sigma_minus": sigma_minus,
            "sigma_plus": sigma_plus,
        }
        for name, values in uncertainty_values.items():
            if values is None:
                continue
            values_array = check_array(values, ensure_2d=False, dtype="numeric")
            check_consistent_length(values_array, y)
            y_array = np.asarray(y)
            y_shape = y_array.shape
            single_output = y_array.ndim == 1 or (
                y_array.ndim == 2 and y_array.shape[1] == 1
            )
            # A single-output column is commonly provided as (n, 1).
            if values_array.shape != y_shape and not (
                single_output and values_array.shape in {(len(y), 1), (len(y),)}
            ):
                raise ValueError(
                    f"`{name}` must have the same shape as y; got "
                    f"{values_array.shape} and {y_shape}."
                )
            if not np.all(np.isfinite(values_array)) or np.any(values_array <= 0):
                raise ValueError(
                    f"`{name}` must contain finite, strictly positive values."
                )
            uncertainty_values[name] = values_array
        sigma = uncertainty_values["sigma"]
        sigma_minus = uncertainty_values["sigma_minus"]
        sigma_plus = uncertainty_values["sigma_plus"]
        provided_uncertainty = [
            value is not None for value in (sigma, sigma_minus, sigma_plus)
        ]
        if self.uncertainty_mode == "none" and any(provided_uncertainty):
            raise ValueError(
                "Provide uncertainty_mode='symmetry' or 'asymmetry' when using uncertainty arrays."
            )
        if self.uncertainty_mode == "symmetry" and (
            sigma_minus is not None or sigma_plus is not None
        ):
            raise ValueError("uncertainty_mode='symmetry' accepts sigma only.")
        if self.uncertainty_mode == "symmetry" and sigma is None:
            raise ValueError("uncertainty_mode='symmetry' requires a sigma array.")
        if self.uncertainty_mode == "asymmetry" and (
            sigma_minus is None or sigma_plus is None
        ):
            raise ValueError(
                "uncertainty_mode='asymmetry' requires sigma_minus and sigma_plus."
            )
        if any(provided_uncertainty) and weights is not None:
            raise ValueError("weights cannot be combined with uncertainty arrays.")
        X, y = self._validate_data_X_y(X, y)
        self.feature_names_in_ = _safe_check_feature_names_in(
            self, variable_names, generate_names=False
        )

        if self.feature_names_in_ is None:
            self.feature_names_in_ = np.array([f"x{i}" for i in range(X.shape[1])])
            self.display_feature_names_in_ = np.array(
                [f"x{_subscriptify(i)}" for i in range(X.shape[1])]
            )
            variable_names = self.feature_names_in_
        else:
            self.display_feature_names_in_ = self.feature_names_in_
            variable_names = self.feature_names_in_

        # Handle multioutput data
        if len(y.shape) == 1 or (len(y.shape) == 2 and y.shape[1] == 1):
            y = y.reshape(-1)
            if weights is not None:
                weights = weights.reshape(-1)
            if sigma is not None:
                sigma = np.asarray(sigma).reshape(-1)
            if sigma_minus is not None:
                sigma_minus = np.asarray(sigma_minus).reshape(-1)
            if sigma_plus is not None:
                sigma_plus = np.asarray(sigma_plus).reshape(-1)
        elif len(y.shape) == 2:
            self.nout_ = y.shape[1]
        else:
            raise NotImplementedError("y shape not supported!")

        # Normalize user-provided dimension metadata once, at the frontend
        # boundary.  From this point onward MySR and MySRCore exchange only
        # seven-component exponent vectors, never unit strings or scaled
        # quantities.
        X_dimensions = normalize_input_dimensions(
            X_dimensions, X.shape[1], name="X_dimensions"
        )
        n_outputs = self.nout_
        y_dimensions = normalize_output_dimensions(
            y_dimensions, n_outputs, name="y_dimensions"
        )

        if self.formula_type != "empirical":
            missing = []
            if X_dimensions is None:
                missing.append("X_dimensions")
            if y_dimensions is None:
                missing.append("y_dimensions")
            if missing:
                raise ValueError(
                    f"formula_type='{self.formula_type}' requires "
                    + " and ".join(missing)
                    + " at fit time"
                )

        self.complexity_of_variables_ = copy.deepcopy(complexity_of_variables)
        self.X_dimensions_ = copy.deepcopy(X_dimensions)
        self.y_dimensions_ = copy.deepcopy(y_dimensions)

        return (
            X,
            y,
            weights,
            sigma,
            sigma_minus,
            sigma_plus,
            variable_names,
            complexity_of_variables,
            X_dimensions,
            y_dimensions,
        )

    def _validate_data_X_y(self, X: Any, y: Any) -> tuple[ndarray, ndarray]:
        if OLD_SKLEARN:
            raw_out = self._validate_data(X=X, y=y, reset=True, multi_output=True)  # type: ignore
        else:
            raw_out = validate_data(self, X=X, y=y, reset=True, multi_output=True)  # type: ignore
        return cast(tuple[ndarray, ndarray], raw_out)

    def _validate_data_X(self, X: Any) -> ndarray:
        if OLD_SKLEARN:
            raw_out = self._validate_data(X=X, reset=False)  # type: ignore
        else:
            raw_out = validate_data(self, X=X, reset=False)  # type: ignore
        return cast(ndarray, raw_out)

    def _get_precision_mapped_dtype(self, X: np.ndarray) -> type:
        is_complex = np.issubdtype(X.dtype, np.complexfloating)
        is_real = not is_complex
        if is_real:
            return {16: np.float16, 32: np.float32, 64: np.float64}[self.precision]
        else:
            return {32: np.complex64, 64: np.complex128}[self.precision]

    @staticmethod
    def _make_feature_dimension_spec(
        formula_type: Literal["empirical", "semi_theoretical", "theoretical"],
        X_dimensions: ArrayLike[DimensionVector] | None,
        y_dimensions: ArrayLike[DimensionVector] | DimensionVector | None,
    ) -> FeatureDimensionSpec | None:
        """Build the dimension context for feature engineering.

        Dimension metadata is normalized at the public ``fit`` boundary. This
        helper performs only pure exponent-vector propagation, and the same
        vectors are passed to MySRCore's ``equation_search`` call.
        """

        if X_dimensions is None:
            if formula_type == "empirical":
                return None
            raise ValueError(
                f"formula_type='{formula_type}' automatic feature engineering requires X_dimensions"
            )
        if y_dimensions is None and formula_type != "empirical":
            raise ValueError(
                f"formula_type='{formula_type}' automatic feature engineering requires y_dimensions"
            )

        x_dimension_count = (
            1
            if isinstance(X_dimensions, Mapping) or _looks_like_vector(X_dimensions)
            else len(X_dimensions)
        )
        input_dimensions = normalize_input_dimensions(
            X_dimensions, x_dimension_count, name="X_dimensions"
        )
        assert input_dimensions is not None
        target_dimension = None
        if y_dimensions is not None:
            normalized_targets = normalize_output_dimensions(
                y_dimensions,
                1,
                name="y_dimensions",
            )
            if isinstance(normalized_targets, list):
                if len(normalized_targets) != 1:
                    raise NotImplementedError(
                        "Automatic feature engineering currently supports one output dimension"
                    )
                target_dimension = normalized_targets[0]
            else:
                target_dimension = normalized_targets

        return FeatureDimensionSpec(
            input_dimensions=tuple(input_dimensions),
            target_dimension=target_dimension,
            policy="ignore" if formula_type == "empirical" else "compatible",
        )

    def _fit_auto_feature_engineering(
        self,
        X: ndarray,
        y: ndarray,
        variable_names: ArrayLike[str],
        complexity_of_variables: float | list[float] | None,
        X_dimensions: ArrayLike[DimensionVector] | None,
        y_dimensions: ArrayLike[DimensionVector] | DimensionVector | None,
        random_state: np.random.RandomState,
    ) -> tuple[
        ndarray,
        ArrayLike[str],
        int | float | list[int | float] | None,
        ArrayLike[str] | None,
    ]:
        """Discover and append selected replayable engineered input features."""

        if self.feature_engineering_config is None:
            raise ValueError(
                "feature_engineering_config is required when "
                "auto_feature_engineering=True"
            )
        config = coerce_feature_engineering_config(self.feature_engineering_config)
        self.feature_engineering_config_ = config
        if self.complexity_mapping is not None:
            raise ValueError(
                "Automatic feature engineering cannot reproduce an arbitrary Julia "
                "`complexity_mapping`; remove it or provide the public variable, "
                "constant, and operator complexity settings."
            )
        if not config.surrogate_engine.enabled and not config.feat_engine.enabled:
            raise ValueError("At least one feature-engineering engine must be enabled")
        if y.ndim != 1:
            raise NotImplementedError(
                "Automatic feature engineering currently supports single-output "
                "regression only"
            )

        names = [str(name) for name in variable_names]
        self.raw_feature_names_in_ = np.asarray(names, dtype=str)
        self.raw_n_features_in_ = X.shape[1]
        complexity_spec = FeatureComplexitySpec.from_user(
            self.raw_n_features_in_,
            complexity_of_variables=complexity_of_variables,
            complexity_of_constants=self.complexity_of_constants,
            complexity_of_operators=self.complexity_of_operators,
        )
        dimension_spec = self._make_feature_dimension_spec(
            self.formula_type,
            X_dimensions,
            y_dimensions,
        )
        if dimension_spec is not None:
            # Keep the transformed metadata in the same canonical tuple form
            # even when this internal helper is called directly in tests or by
            # downstream integrations rather than through ``fit``.
            X_dimensions = list(dimension_spec.input_dimensions)
        if (
            dimension_spec is not None
            and len(dimension_spec.input_dimensions) != self.raw_n_features_in_
        ):
            raise ValueError(
                "The number of dimensions in `X_dimensions` must equal the number of raw input features"
            )
        seed = int(random_state.randint(0, 2**31 - 1))
        engineer = _fit_feature_engines(
            X, y, names, config, seed=seed, complexity_spec=complexity_spec,
            kernel_seed=int(self.random_state) if isinstance(self.random_state, (int, np.integer)) else seed,
            dimension_spec=dimension_spec, exponent_policy=self._validate_exponent_policy(),
        )
        augmented_names = engineer.get_feature_names_out()
        generated_names = [p.name for p in engineer.accepted_proposals_]
        collisions = set(names).intersection(generated_names)
        if collisions:
            raise ValueError(
                "Generated feature names collide with input variable names: "
                + ", ".join(sorted(collisions))
            )
        complexity_of_variables = list(complexity_spec.variable_complexities) + [
            p.complexity for p in engineer.accepted_proposals_
        ]
        initialization = None
        if getattr(config.feat_engine, "seed_search", False):
            reason = None
            if self.guesses is not None:
                reason = "explicit_user_guesses"
            elif self.rnn_gpsr_seeding:
                reason = "rnn_seeding_enabled"
            elif self.population_profiles is not None:
                reason = "population_profiles_enabled"
            elif self.formula_type != "empirical" or type(self.expression_spec_) is not ExpressionSpec:
                reason = "requires_ordinary_empirical_expression"
            elif np.iscomplexobj(X) or np.iscomplexobj(y):
                reason = "requires_real_data"
            feat = next((value for name, value in engineer.engines_ if name == "feat"), None)
            raw_sparse_seed = (
                feat is not None
                and getattr(config.feat_engine, "proxy_model", "ridge") == "sparse_affine"
                and not engineer.accepted_proposals_
            )
            if feat is None or (
                (not feat.accepted_proposals_ or not engineer.accepted_proposals_)
                and not raw_sparse_seed
            ):
                reason = reason or "no_accepted_feat_features"
            if reason is not None:
                initialization = dict(requested=True, status="skipped", reason=reason,
                                      formulas=[], linear_solve_calls=0, native_preview_evaluations=0)
            else:
                if raw_sparse_seed:
                    from ._feature_initialization import build_raw_seed

                    initialization = build_raw_seed(
                        feat, X[:, :self.raw_n_features_in_], y, augmented_names,
                        complexity_of_variables,
                        max_terms=getattr(config.feat_engine, "seed_max_terms", 3),
                        maxsize=self.maxsize, constant_cost=complexity_spec.constant_complexity,
                        mul_cost=complexity_spec.operator_cost("mul"),
                        add_cost=complexity_spec.operator_cost("add"),
                    )
                else:
                    from ._feature_initialization import build_seed

                    initialization = build_seed(
                        engineer, feat, X[:, :self.raw_n_features_in_], y, augmented_names,
                        complexity_of_variables,
                        max_terms=getattr(config.feat_engine, "seed_max_terms", 3),
                        maxsize=self.maxsize, constant_cost=complexity_spec.constant_complexity,
                        mul_cost=complexity_spec.operator_cost("mul"),
                        add_cost=complexity_spec.operator_cost("add"),
                    )
            if (
                initialization.get("status") == "proposed"
                and "log_abs" in (getattr(config.feat_engine, "parameterized_curve_families", None) or ())
                and feat is not None
            ):
                from ._feat_log_refit import refit_log_initialization

                engineer, initialization = refit_log_initialization(
                    engineer, feat, X[:, :self.raw_n_features_in_], y,
                    augmented_names, initialization, complexity_spec,
                )
                from ._feat_log_pole import refit_log_pole_initialization

                engineer, initialization = refit_log_pole_initialization(
                    engineer, feat, X[:, :self.raw_n_features_in_], y,
                    augmented_names, initialization, complexity_spec,
                )

            if (
                initialization.get("status") == "proposed"
                and feat is not None
                and (feat.report_.get("curve_parameter_search", {}).get("selected_shape") or {}).get("family") == "reciprocal"
            ):
                from ._feat_reciprocal_pole import refit_reciprocal_pole_initialization

                engineer, initialization = refit_reciprocal_pole_initialization(
                    engineer, feat, X[:, :self.raw_n_features_in_], y,
                    augmented_names, initialization, complexity_spec,
                )

        self.feature_engineer_ = engineer
        self.feature_engineering_report_ = copy.deepcopy(engineer.report_)
        self.feature_engineering_engine_reports_ = copy.deepcopy(
            engineer.report_["engine_reports"]
        )
        self.engineered_feature_bundles_ = copy.deepcopy(
            engineer.report_["accepted_bundles"]
        )
        self.engineered_feature_names_ = [
            proposal.name for proposal in engineer.accepted_proposals_
        ]
        self.engineered_feature_expressions_ = {
            proposal.name: proposal.expression
            for proposal in engineer.accepted_proposals_
        }
        engineered_dimensions: list[str | None] = []
        for proposal in engineer.accepted_proposals_:
            if dimension_spec is None or proposal.node is None:
                engineered_dimensions.append(None)
                continue
            if dimension_spec is not None and proposal.node is not None:
                valid, dimension_expression, reason = dimension_spec.validate(
                    proposal.node
                )
                if not valid:
                    raise RuntimeError(
                        f"Accepted engineered feature {proposal.name} failed dimensional replay: {reason}"
                    )
                engineered_dimensions.append(dimension_expression)
            else:
                engineered_dimensions.append(None)
        self.engineered_feature_complexities_ = [
            float(proposal.complexity) for proposal in engineer.accepted_proposals_
        ]
        self.engineered_feature_dimensions_ = engineered_dimensions
        self.engineered_feature_metadata_ = [
            {
                "name": proposal.name,
                "expression": proposal.expression,
                "complexity": float(proposal.complexity),
                "dimension": dimension,
                "feature_kind": proposal.feature_kind,
                "structural_gate": bool(proposal.structural_gate),
                "utility_gate": bool(proposal.utility_gate),
            }
            for proposal, dimension in zip(
                engineer.accepted_proposals_, engineered_dimensions, strict=True
            )
        ]
        self.feature_engineering_report_["engineered_feature_metadata"] = copy.deepcopy(
            self.engineered_feature_metadata_
        )

        augmented_names = engineer.get_feature_names_out()
        collisions = set(names).intersection(self.engineered_feature_names_)
        if collisions:
            raise ValueError(
                "Generated feature names collide with input variable names: "
                + ", ".join(sorted(collisions))
            )
        X = engineer.transform(X)
        variable_names = cast(ArrayLike[str], augmented_names)
        self.augmented_feature_names_ = np.asarray(augmented_names, dtype=str)
        self.feature_names_in_ = self.augmented_feature_names_
        self.display_feature_names_in_ = self.feature_names_in_

        raw_complexities = list(complexity_spec.variable_complexities)
        complexity_of_variables = raw_complexities + [
            proposal.complexity for proposal in engineer.accepted_proposals_
        ]
        self.complexity_of_variables_ = copy.deepcopy(complexity_of_variables)

        if initialization is not None:
            self.feature_engineering_report_["search_initialization"] = initialization

        if X_dimensions is not None:
            dimensions = list(X_dimensions)
            for proposal in engineer.accepted_proposals_:
                inferred = (
                    dimension_spec._infer(proposal.node)[0]
                    if dimension_spec is not None and proposal.node is not None
                    else None
                )
                # Empirical search permits dimensionally incompatible feature
                # expressions.  Keep the public vector contract by recording an
                # explicit dimensionless placeholder while the report retains
                # ``unknown`` as the human-facing metadata label.
                dimensions.append(inferred or (0.0,) * len(DIMENSION_BASIS))
            X_dimensions = cast(ArrayLike[DimensionVector], dimensions)
            self.X_dimensions_ = copy.deepcopy(X_dimensions)

        return X, variable_names, complexity_of_variables, X_dimensions

    def _record_feature_engineering_usage(self) -> None:
        """Attach post-search feature lineage to the AFE report.

        AFE runs before Julia search, so candidate generation and acceptance
        are known during preprocessing while actual HOF usage is only known
        after ``equation_search`` returns.  Keeping this small reconciliation
        step in the frontend makes the distinction explicit without changing
        the Julia wire contract.
        """

        report = getattr(self, "feature_engineering_report_", None)
        if not report:
            return
        equations = getattr(self, "equations_", None)
        frames = equations if isinstance(equations, list) else [equations]
        rendered: list[str] = []
        for frame in frames:
            if not isinstance(frame, pd.DataFrame):
                continue
            columns = [
                column for column in ("equation", "sympy_format") if column in frame
            ]
            if not columns:
                continue
            # Each row is one HOF member, even when several renderings are
            # available. Joining them preserves names simplified out of one
            # representation without double-counting the equation.
            rendered.extend(
                " ".join(str(value) for value in row)
                for row in frame[columns].itertuples(index=False, name=None)
            )
        usage: dict[str, int] = {}
        for name in getattr(self, "engineered_feature_names_", []):
            usage[str(name)] = sum(
                1
                for expression in rendered
                if re.search(rf"\b{re.escape(str(name))}\b", expression)
            )
        report["feature_usage"] = {
            "hof_equation_count": len(rendered),
            "referenced_features": usage,
            "referenced_count": sum(value > 0 for value in usage.values()),
        }
        for metadata in getattr(self, "engineered_feature_metadata_", []):
            name = str(metadata.get("name", ""))
            metadata["selected_in_hof"] = usage.get(name, 0) > 0
        report["engineered_feature_metadata"] = copy.deepcopy(
            getattr(self, "engineered_feature_metadata_", [])
        )
        for feature in report.get("accepted_features", []):
            feature["selected_in_hof"] = usage.get(str(feature["name"]), 0) > 0

    def _pre_transform_training_data(
        self,
        X: ndarray,
        y: ndarray,
        variable_names: ArrayLike[str],
        complexity_of_variables: float | list[float] | None,
        X_dimensions: ArrayLike[DimensionVector] | None,
        y_dimensions: ArrayLike[DimensionVector] | DimensionVector | None,
        random_state: np.random.RandomState,
        *,
        sample_weight: ndarray | None = None,
    ):
        """
        Transform the training data before fitting the symbolic regressor.

        This method also updates/sets the `selection_mask_` attribute.

        Parameters
        ----------
        X : ndarray
            Training data of shape (n_samples, n_features).
        y : ndarray
            Target values of shape (n_samples,) or (n_samples, n_targets).
            Will be cast to X's dtype if necessary.
        variable_names : list[str]
            Names of each variable in the training dataset, `X`.
            Of length `n_features`.
        complexity_of_variables : int | float | list[int | float] | None
            Complexity of each variable in the training dataset, `X`.
        X_dimensions : list[dimension vectors]
            Dimension vectors of each variable in the training dataset, `X`.
        y_dimensions : dimension vector | list[dimension vectors]
            Dimension vector(s) of the target dataset, `y`.
        random_state : int | np.RandomState
            Pass an int for reproducible results across multiple function calls.
            See :term:`Glossary <random_state>`. Default is `None`.
        sample_weight : ndarray | None
            Private ranking-proxy weights. All original observation metadata is
            passed separately to the actual search without row selection.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
            Transformed training data with the same number of samples as `X`.
            n_features will be equal to
            `self.select_k_features` if `self.select_k_features is not None`,
            otherwise it will be equal to `X.shape[1]`
        y_transformed : ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Target values supplied by the caller, with the same sample count.
        variable_names_transformed : list[str] of length n_features
            Names of each variable in the transformed dataset,
            `X_transformed`.
        X_dimensions_transformed : list[dimension vectors] of length n_features
            Dimensions of each variable in the transformed dataset.
        y_dimensions_transformed : dimension vector | list[dimension vectors]
            Dimensions of the target variable(s) in the transformed dataset.
        """
        # Automatic feature engineering precedes feature selection.
        raw_names = [str(name) for name in variable_names]
        reuse_selection = (
            self.warm_start
            and getattr(self, "julia_state_stream_", None) is not None
            and getattr(self, "selection_mask_", None) is not None
        )
        if reuse_selection:
            old_names = getattr(self, "_profile_raw_feature_names_", None)
            if old_names is not None and list(old_names) != raw_names:
                raise ValueError(
                    "Feature selection input names/order changed during warm_start"
                )
        self._profile_raw_feature_names_ = raw_names
        if self.auto_feature_engineering:
            X, variable_names, complexity_of_variables, X_dimensions = (
                self._fit_auto_feature_engineering(
                    X,
                    y,
                    variable_names,
                    complexity_of_variables,
                    X_dimensions,
                    y_dimensions,
                    random_state,
                )
            )

        # Feature selection transformation
        if self.select_k_features is not None:
            if reuse_selection:
                selection_mask = np.asarray(self.selection_mask_, dtype=bool).copy()
                if selection_mask.shape != (X.shape[1],):
                    raise ValueError(
                        "Feature selection input width changed during warm_start"
                    )
                report = copy.deepcopy(self.feature_selection_report_) or {
                    "method": "legacy_saved_mask",
                    "requested_k": int(selection_mask.sum()),
                    "input_features": X.shape[1],
                    "selected_features": int(selection_mask.sum()),
                    "selected_indices": np.flatnonzero(selection_mask).tolist(),
                }
                report.update(status="reused", reused=True)
            else:
                selection_mask, report = _fit_feature_selection(
                    X,
                    y,
                    self.select_k_features,
                    random_state=random_state,
                    sample_weight=sample_weight,
                )
            X = X[:, selection_mask]

            # Reduce variable_names to selection
            variable_names = cast(
                ArrayLike[str],
                [
                    variable_names[i]
                    for i in range(len(variable_names))
                    if selection_mask[i]
                ],
            )

            if isinstance(complexity_of_variables, list):
                complexity_of_variables = [
                    complexity_of_variables[i]
                    for i in range(len(complexity_of_variables))
                    if selection_mask[i]
                ]
                self.complexity_of_variables_ = copy.deepcopy(complexity_of_variables)

            if X_dimensions is not None:
                X_dimensions = cast(
                    ArrayLike[str],
                    [
                        X_dimensions[i]
                        for i in range(len(X_dimensions))
                        if selection_mask[i]
                    ],
                )
                self.X_dimensions_ = copy.deepcopy(X_dimensions)

            # Re-perform data validation and feature name updating
            X, y = self._validate_data_X_y(X, y)
            # Update feature names with selected variable names
            self.selection_mask_ = selection_mask
            self.feature_names_in_ = _check_feature_names_in(self, variable_names)
            self.display_feature_names_in_ = self.feature_names_in_
            report["selected_feature_names"] = [str(name) for name in variable_names]
            self.feature_selection_report_ = report
            mysr_logger.info(f"Using features {self.feature_names_in_}")
        else:
            self.feature_selection_report_ = {
                "status": "disabled",
                "requested_k": None,
                "input_features": X.shape[1],
                "selected_features": X.shape[1],
                "input_rows": len(X),
                "reused": False,
                "sampled_rows": 0,
                "training_rows": 0,
                "validation_rows": 0,
            }

        self.search_feature_names_ = np.asarray(variable_names, dtype=str)
        profiles = normalize_profiles(self.population_profiles, self.populations)
        proposals = (
            self.feature_engineer_.accepted_proposals_
            if self.auto_feature_engineering
            else []
        )
        self._profile_feature_affinities_ = resolve_profile_feature_affinities(
            profiles,
            self._profile_raw_feature_names_,
            self.search_feature_names_,
            afe_enabled=self.auto_feature_engineering,
        )
        self._profile_feature_scope_ = build_feature_scope(
            profiles,
            self._profile_raw_feature_names_,
            self.search_feature_names_,
            proposals,
            afe_enabled=self.auto_feature_engineering,
            affinity=getattr(self, "feature_affinity_", None),
            local_affinities=self._profile_feature_affinities_,
            mutation_affinity=self.mutation_affinity,
        )
        if self.auto_feature_engineering and self._profile_feature_scope_ is not None:
            self.feature_engineering_report_["profile_feature_scope"] = copy.deepcopy(
                self._profile_feature_scope_[2]
            )

        # Keep the public capability metadata total even when automatic feature
        # engineering is disabled.  The disabled path has no generated columns,
        # so its augmented feature set is exactly the post-selection raw names;
        # leaving this attribute as ``None`` forces downstream benchmark/reporting
        # code to special-case a successful search.
        if not self.auto_feature_engineering:
            self.augmented_feature_names_ = np.asarray(variable_names, dtype=str)

        return X, y, variable_names, complexity_of_variables, X_dimensions, y_dimensions

    def _validate_search_surrogate_parent_options(self) -> None:
        stages = self.search_surrogate_stages
        if isinstance(stages, (str, bytes)) or not isinstance(stages, Sequence):
            raise TypeError("search_surrogate_stages must be a sequence of stage names")
        if not stages or any(
            not isinstance(stage, str) or stage not in ("offspring", "parent", "refinement")
            for stage in stages
        ):
            raise ValueError(
                "search_surrogate_stages allows 'offspring', 'parent', or standalone 'refinement'"
            )
        if "refinement" in stages and len(stages) != 1:
            raise ValueError("search_surrogate_stages requires 'refinement' to be used alone")
        if len(set(stages)) != len(stages):
            raise ValueError("search_surrogate_stages must not contain duplicates")
        if self.search_surrogate_parent_mode not in (
            "current_surrogate",
            "current_exact",
        ):
            raise ValueError(
                "search_surrogate_parent_mode must be 'current_surrogate' or 'current_exact'"
            )
        for name in (
            "search_surrogate_parent_max_samples",
            "search_surrogate_parent_max_bytes",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or not 1 <= value <= np.iinfo(np.int64).max
            ):
                raise ValueError(f"{name} must be a positive integer fitting Int64")

    def _search_surrogate_backend_options(self) -> dict[str, Any]:
        """Translate the Python search-surrogate namespace to MySRCore names."""

        options = {
            "surrogate_enabled": self.search_surrogate_enabled,
            "surrogate_model": jl.Symbol(self.search_surrogate_model),
            "surrogate_warmup_evals": int(self.search_surrogate_warmup_evals),
            "surrogate_true_eval_fraction": float(
                self.search_surrogate_true_eval_fraction
            ),
            "surrogate_exploration_fraction": float(
                self.search_surrogate_exploration_fraction
            ),
            "surrogate_uncertainty_scale": float(
                self.search_surrogate_uncertainty_scale
            ),
            "surrogate_reject_margin": float(self.search_surrogate_reject_margin),
            "surrogate_probe_size": int(self.search_surrogate_probe_size),
            "surrogate_neighbors": int(self.search_surrogate_neighbors),
            "surrogate_max_samples": int(self.search_surrogate_max_samples),
        }
        # Keep the original ten-keyword bridge for the original enabled gate,
        # including callers loading an older backend. Inactive parent settings
        # remain sklearn parameters without changing the effective Julia policy.
        if "refinement" in self.search_surrogate_stages:
            options["surrogate_stages"] = jl.seval("(:refinement,)")
        elif "parent" in self.search_surrogate_stages:
            options.update(
                surrogate_stages=jl.seval("stages -> Tuple(Symbol.(stages))")(
                    [
                        stage
                        for stage in ("offspring", "parent")
                        if stage in self.search_surrogate_stages
                    ]
                ),
                surrogate_parent_mode=jl.Symbol(self.search_surrogate_parent_mode),
                surrogate_parent_max_samples=int(
                    self.search_surrogate_parent_max_samples
                ),
                surrogate_parent_max_bytes=int(self.search_surrogate_parent_max_bytes),
            )
        return options

    def _search_statistics_options(self) -> tuple[dict[str, bool], str]:
        if type(self.return_statistics) is not bool:
            raise TypeError("return_statistics must be a bool")
        if not self.return_statistics:
            return {}, "disabled"
        capability = getattr(
            SymbolicRegression, "search_statistics_schema_version", None
        )
        if capability is None:
            warnings.warn(
                "This MySRCore version cannot return search statistics; the search "
                "will run normally with search_stats_status_='backend_unavailable'.",
                UserWarning,
                stacklevel=2,
            )
            return {}, "backend_unavailable"
        version = capability()
        if type(version) is not int or version != 1:
            raise ValueError("Unsupported MySRCore search statistics schema version")
        return {"return_statistics": True}, "available"

    def _run(
        self,
        X: ndarray,
        y: ndarray,
        runtime_params: _DynamicallySetParams,
        weights: ndarray | None,
        sigma: ndarray | None,
        sigma_minus: ndarray | None,
        sigma_plus: ndarray | None,
        seed: int,
        parallelism: Literal["serial", "multithreading", "multiprocessing"],
        numprocs: int | None,
    ):
        """
        Run the symbolic regression fitting process on the julia backend.

        Parameters
        ----------
        X : ndarray
            Training data of shape `(n_samples, n_features)`.
        y : ndarray
            Target values of shape `(n_samples,)` or `(n_samples, n_targets)`.
            Will be cast to `X`'s dtype if necessary.
        runtime_params : DynamicallySetParams
            Dynamically set versions of some parameters passed in __init__.
        weights : ndarray | None
            Weight array of the same shape as `y`.
            Each element is how to weight the mean-square-error loss
            for that particular element of y.
        sigma, sigma_minus, sigma_plus : ndarray | None
            Positive measurement uncertainty arrays. Symmetric mode uses
            ``sigma``; asymmetric mode uses the lower and upper arrays.
        seed : int
            Random seed for julia backend process.
        parallelism : {"serial", "multithreading", "multiprocessing"}
            Effective Julia backend execution mode.
        numprocs : int | None
            Effective number of Julia worker processes.

        Returns
        -------
        self : object
            Reference to `self` with fitted attributes.

        Raises
        ------
        ImportError
            Raised when the julia backend fails to import a package.
        """
        # Need to be global as we don't want to recreate/reinstate julia for
        # every new instance of MySRRegressor
        global ALREADY_RAN

        definition_module = jl.Main
        supports_sympy = self.expression_spec_.supports_sympy
        operators, custom_objective = _create_julia_operators_and_loss_functions(
            operators=runtime_params.operators,
            extra_sympy_mappings=self.extra_sympy_mappings,
            supports_sympy=supports_sympy,
            loss_function=self.loss_function,
        )
        self._custom_loss_runtime_defined_ = custom_objective is not None
        constraints = runtime_params.constraints

        nested_constraints = self.nested_constraints
        complexity_of_operators = self.complexity_of_operators
        complexity_of_variables = self.complexity_of_variables_
        cluster_manager = self.cluster_manager

        # Start julia backend processes
        if not ALREADY_RAN and runtime_params.update_verbosity != 0:
            mysr_logger.info("Compiling Julia backend...")

        if self.deterministic and parallelism != "serial":
            raise ValueError(
                "To ensure deterministic searches, you must set `parallelism='serial'`. "
                "Additionally, make sure to set `random_state` to a seed."
            )
        if self.random_state is not None and (
            parallelism != "serial" or not self.deterministic
        ):
            warnings.warn(
                "Note: Setting `random_state` without also setting `deterministic=True` "
                "and `parallelism='serial'` will result in non-deterministic searches."
            )

        if cluster_manager is not None and parallelism != "multiprocessing":
            raise ValueError(
                "To use cluster managers, you must set `parallelism='multiprocessing'`."
            )

        if constraints is not None:
            _constraints = _process_constraints(
                operators=operators,
                constraints=constraints,
                constant_exponents=getattr(self, "exponent_mode", None) is not None,
            )
            # Build constraints for each arity (including empty arities)
            max_arity = max(operators.keys()) if operators else 2
            constraints_by_arity = {}
            for arity in range(1, max_arity + 1):
                if operators.get(arity):
                    constraints_by_arity[arity] = [
                        _constraints[op] for op in operators[arity]
                    ]
                else:
                    constraints_by_arity[arity] = []
        else:
            max_arity = max(operators.keys()) if operators else 2
            constraints_by_arity = {arity: None for arity in range(1, max_arity + 1)}

        # Parse dict into Julia Dict for nested constraints:
        if nested_constraints is not None:
            nested_constraints_str = "Dict("
            for outer_k, outer_v in nested_constraints.items():
                nested_constraints_str += f"({outer_k}) => Dict("
                for inner_k, inner_v in outer_v.items():
                    nested_constraints_str += f"({inner_k}) => {inner_v}, "
                nested_constraints_str += "), "
            nested_constraints_str += ")"
            nested_constraints = jl.Base.include_string(
                definition_module, nested_constraints_str, "MySR nested_constraints"
            )

        # Parse dict into Julia Dict for complexities:
        if complexity_of_operators is not None:
            complexity_of_operators_str = "Dict("
            for k, v in complexity_of_operators.items():
                complexity_of_operators_str += f"({k}) => {v}, "
            complexity_of_operators_str += ")"
            complexity_of_operators = jl.Base.include_string(
                definition_module,
                complexity_of_operators_str,
                "MySR complexity_of_operators",
            )
        # TODO: Refactor this into helper function

        if isinstance(complexity_of_variables, list):
            complexity_of_variables = jl_array(complexity_of_variables)

        np_dtype = self._get_precision_mapped_dtype(np.array(X))

        early_stop_condition = jl.seval(
            str(self.early_stop_condition)
            if self.early_stop_condition is not None
            else "nothing"
        )

        input_stream = jl.seval(self.input_stream)

        load_required_packages(
            turbo=self.turbo,
            bumper=self.bumper,
            autodiff_backend=self.autodiff_backend,
            cluster_manager=cluster_manager,
            logger_spec=self.logger_spec,
        )

        if cluster_manager is not None:
            active_project = jl.seval("Base.active_project()")
            if isinstance(active_project, str) and len(active_project) > 0:
                # Some distributed worker launchers propagate the project (environment)
                # via `JULIA_PROJECT` rather than a `--project=...` flag.
                os.environ.setdefault(
                    "JULIA_PROJECT", str(Path(active_project).resolve().parent)
                )
            cluster_manager = _load_cluster_manager(cluster_manager)

        if self.autodiff_backend is not None:
            autodiff_backend = jl.Symbol(self.autodiff_backend)
        else:
            autodiff_backend = None

        legacy_mutation_weights = {
            parameter.removeprefix("weight_"): getattr(self, parameter)
            for parameter in _LEGACY_MUTATION_PARAMETERS
            if getattr(self, parameter) is not None
        }
        mutation_weights = (
            jl_named_tuple(legacy_mutation_weights) if legacy_mutation_weights else None
        )
        operator_affinity = None
        if self.operator_affinity is not None:
            operator_affinity = jl.Dict(
                [
                    jl.Pair(int(arity), jl_array(np.asarray(matrix, dtype=float)))
                    for arity, matrix in self.operator_affinity.items()
                ]
            )
        feature_affinity = jl_array(self.feature_affinity_)
        # Convert operators dict to Julia format and create OperatorEnum
        # Fill in empty tuples for missing arities up to max arity
        max_arity = max(operators.keys()) if operators else 2
        jl_operators_dict = {}

        for arity in range(1, max_arity + 1):
            if arity in operators:
                jl_op_list = []
                for op in operators[arity]:
                    jl_op = jl.seval(op)
                    if not jl_is_function(jl_op):
                        raise ValueError(
                            f"When building operators for arity {arity}, `'{op}'` did not return a Julia function"
                        )
                    jl_op_list.append(jl_op)
                jl_operators_dict[arity] = tuple(jl_op_list)
            else:
                # Empty tuple for missing arities
                jl_operators_dict[arity] = ()

        complexity_mapping = (
            jl.seval(self.complexity_mapping) if self.complexity_mapping else None
        )

        if hasattr(self, "logger_") and self.logger_ is not None and self.warm_start:
            logger = self.logger_
        else:
            logger = self.logger_spec.create_logger() if self.logger_spec else None

        self.logger_ = logger

        create_operator_enum = jl.seval(
            "ops_dict -> OperatorEnum([k => v for (k, v) in ops_dict]...)"
        )
        jl_operator_enum = create_operator_enum(jl_operators_dict)

        # Build constraints dict with same structure
        jl_constraints_dict = None
        if any(c for c in constraints_by_arity.values() if c is not None):
            constraints_pairs = []
            for arity in range(1, max_arity + 1):
                if constraints_by_arity[arity] is not None:
                    constraints_pairs.append(
                        jl.Pair(arity, jl_array(constraints_by_arity[arity]))
                    )
            if constraints_pairs:
                jl_constraints_dict = jl.Dict(constraints_pairs)

        expression_spec = self._julia_expression_spec()

        # The callback is created below, after the Julia options are assembled.
        # Initialize the handles now; the populated callback is attached to the
        # ``equation_search`` call only after PyTorch construction succeeds.
        python_rnn_generator = None
        julia_rnn_generator = None

        # MySRRegressor.formula_type is the single source of truth for both the
        # frontend feature-engineering gate and the MySRCore search policy.
        backend_formula_type = self.formula_type

        profile_entries = (
            normalize_profiles(self.population_profiles, self.populations)
            if self.population_profiles is not None else None
        )

        # Keep ordinary fits compatible with older MySRCore backends by sending
        # the optional RNN-GPSR keyword group only when the feature is enabled.
        # An enabled RNN-GPSR run requires a backend that implements the matching
        # options.
        rnn_gpsr_options = (
            {
                "rnn_gpsr_seeding": self.rnn_gpsr_seeding,
                **(
                    {
                        "rnn_gpsr_seed_strategy": jl.Symbol(
                            self.rnn_gpsr_seed_strategy
                        ),
                        "rnn_gpsr_diversity_fraction": self.rnn_gpsr_diversity_fraction,
                        "rnn_profile_controls": jl.Dict(
                            [
                                jl.Pair(
                                    jl.Symbol(profile["name"]),
                                    jl.Dict(
                                        [
                                            jl.Pair(jl.Symbol(key), value)
                                            for key, value in profile.items()
                                            if key
                                            in {
                                                "rnn_gpsr_seeding",
                                                "rnn_gpsr_seed_fraction",
                                                "rnn_gpsr_diversity_fraction",
                                            }
                                            and value is not None
                                        ]
                                    ),
                                )
                                for profile in (profile_entries or [])
                            ]
                        ),
                    }
                    if self.rnn_gpsr_seed_strategy == "profile_diverse"
                    else {}
                ),
                "rnn_gpsr_seed_fraction": self.rnn_gpsr_seed_fraction,
                "rnn_gpsr_candidate_count": self.rnn_gpsr_candidate_count,
                "rnn_gpsr_proposal_count": self.rnn_gpsr_proposal_count,
                "rnn_gpsr_populations": self.rnn_gpsr_populations,
                "rnn_gpsr_population_size": self.rnn_gpsr_population_size,
                "rnn_gpsr_niterations": self.rnn_gpsr_niterations,
                "rnn_gpsr_ncycles_per_iteration": self._effective_rnn_gpsr_ncycles_per_iteration(),
                "rnn_gpsr_rounds": self.rnn_gpsr_rounds,
                "rnn_gpsr_feedback_fraction": self.rnn_gpsr_feedback_fraction,
                "rnn_gpsr_quality_gate": self.rnn_gpsr_quality_gate,
                "rnn_gpsr_maxsize": self.rnn_gpsr_maxsize,
            }
            if self.rnn_gpsr_seeding
            else {}
        )
        backend_formula_options = (
            {"formula_type": jl.Symbol(backend_formula_type)}
            if self.rnn_gpsr_seeding or self.formula_type != "empirical"
            else {}
        )
        backend_dimension_options = (
            {
                "X_dimensions": jl_array(self.X_dimensions_),
                "y_dimensions": (
                    jl_array(self.y_dimensions_)
                    if isinstance(self.y_dimensions_, list)
                    else self.y_dimensions_
                ),
            }
            if self.formula_type != "empirical"
            or self.X_dimensions_ is not None
            or self.y_dimensions_ is not None
            else {}
        )
        mutation_affinity_options = (
            {
                "mutation_affinity": jl.Symbol(self.mutation_affinity),
                "mutation_affinity_strength": self.mutation_affinity_strength,
                "mutation_affinity_exploration": self.mutation_affinity_exploration,
                "operator_affinity": operator_affinity,
                "feature_affinity": feature_affinity,
            }
            if (
                self.mutation_affinity != "family"
                or self.mutation_affinity_strength != 4.0
                or self.mutation_affinity_exploration != 0.2
                or operator_affinity is not None
                or feature_affinity is not None
            )
            else {}
        )
        # Do not send newly introduced keywords when the feature is disabled;
        # this keeps the default path compatible with older MySRCore releases.
        search_surrogate_options = (
            self._search_surrogate_backend_options()
            if self.search_surrogate_enabled
            else {}
        )
        selection_options: dict[str, Any] = {}
        if self.epsilon is not None:
            selection_options["epsilon"] = float(self.epsilon)
        if self.epsilon_mode != "mad":
            selection_options["epsilon_mode"] = jl.Symbol(self.epsilon_mode)
        child_refinement_options = (
            {"child_refinement": jl.Symbol(self.child_refinement)}
            if self.child_refinement != "safe"
            else {}
        )
        population_migration_options: dict[str, Any] = {}
        if self.population_profiles is not None:
            population_migration_options["population_profile_groups"] = compile_profile_groups(
                SymbolicRegression, jl, jl_array, profile_entries,
                self._profile_feature_affinities_, operators,
            )
        if self.migration_policy != "best_only":
            population_migration_options["migration_policy"] = jl.Symbol(
                self.migration_policy
            )
        # ``rnn_generator`` is created after the options object below because it
        # owns the Python-side PyTorch policy.  Keep this group empty until that
        # callback has been constructed, then populate it immediately before
        # calling ``equation_search``.
        rnn_search_options = {}

        # Call to Julia backend.
        # See https://github.com/astroautomata/SymbolicRegression.jl/blob/master/src/OptionsStruct.jl
        options = SymbolicRegression.Options(
            operators=jl_operator_enum,
            constraints=jl_constraints_dict,
            complexity_of_operators=complexity_of_operators,
            complexity_of_constants=self.complexity_of_constants,
            complexity_of_variables=complexity_of_variables,
            complexity_mapping=complexity_mapping,
            expression_spec=expression_spec,
            nested_constraints=nested_constraints,
            exponent_mode=(
                jl.Symbol(self.exponent_mode)
                if getattr(self, "exponent_mode", None) is not None
                else None
            ),
            exponent_range=(
                tuple(map(float, self.exponent_range))
                if getattr(self, "exponent_range", None) is not None
                else None
            ),
            exponent_max_denominator=getattr(self, "exponent_max_denominator", None),
            # Keep the full ordinary/template expression at the user boundary.
            loss_function_expression=custom_objective,
            loss_scale=jl.Symbol(self.loss_scale),
            loss_preset=jl.Symbol(self.loss_preset),
            uncertainty_mode=jl.Symbol(self.uncertainty_mode),
            robust_delta=float(self.robust_delta),
            student_nu=float(self.student_nu),
            maxsize=int(self.maxsize),
            output_directory=_escape_filename(self.output_directory_),
            populations=int(self.populations),
            population_size=int(self.population_size),
            batching=(
                jl.Symbol(self.batching)
                if isinstance(self.batching, str)
                else self.batching
            ),
            batch_size=runtime_params.batch_size,
            mutation_weights=mutation_weights,
            tournament_selection_p=self.tournament_selection_p,
            tournament_selection_n=self.tournament_selection_n,
            parent_selection=jl.Symbol(self.parent_selection),
            survival_strategy=jl.Symbol(self.survival_strategy),
            # These have the same name:
            parsimony=self.parsimony,
            alpha=self.alpha,
            maxdepth=runtime_params.maxdepth,
            fast_cycle=self.fast_cycle,
            turbo=self.turbo,
            bumper=self.bumper,
            autodiff_backend=autodiff_backend,
            migration=self.migration,
            hof_migration=self.hof_migration,
            fraction_replaced_hof=self.fraction_replaced_hof,
            should_simplify=self.should_simplify,
            should_optimize_constants=self.should_optimize_constants,
            warmup_maxsize_by=runtime_params.warmup_maxsize_by,
            use_frequency=self.use_frequency,
            use_frequency_in_tournament=self.use_frequency_in_tournament,
            adaptive_parsimony_scaling=self.adaptive_parsimony_scaling,
            ncycles_per_iteration=self.ncycles_per_iteration,
            fraction_replaced=self.fraction_replaced,
            fraction_replaced_guesses=self.fraction_replaced_guesses,
            topn=self.topn,
            print_precision=self.print_precision,
            optimizer_algorithm=self.optimizer_algorithm,
            optimizer_nrestarts=self.optimizer_nrestarts,
            optimizer_f_calls_limit=self.optimizer_f_calls_limit,
            optimizer_probability=self.optimize_probability,
            optimizer_iterations=self.optimizer_iterations,
            perturbation_factor=self.perturbation_factor,
            probability_negate_constant=self.probability_negate_constant,
            annealing=self.annealing,
            timeout_in_seconds=self.timeout_in_seconds,
            crossover_probability=self.crossover_probability,
            skip_mutation_failures=self.skip_mutation_failures,
            max_evals=self.max_evals,
            input_stream=input_stream,
            early_stop_condition=early_stop_condition,
            seed=seed,
            deterministic=self.deterministic,
            define_helper_functions=False,
            **backend_formula_options,
            **mutation_affinity_options,
            **selection_options,
            **child_refinement_options,
            **search_surrogate_options,
            **population_migration_options,
            **rnn_gpsr_options,
        )

        feature_scope = getattr(self, "_profile_feature_scope_", None)
        if feature_scope is not None:
            raw_indices, masks, _ = feature_scope
            jl_masks = jl.Dict(
                [
                    jl.Pair(jl.Symbol(key), jl_array(np.asarray(mask, dtype=bool)))
                    for key, mask in masks.items()
                ]
            )
            options = SymbolicRegression.with_feature_scope(
                options,
                jl_array(np.asarray(raw_indices, dtype=np.int64)),
                jl_masks,
                afe_profile=jl.Symbol(generated_feature_profile(profile_entries))
                if self.auto_feature_engineering
                and self.population_profiles is not None
                else None,
            )
        options = attach_semantic_options(
            SymbolicRegression,
            jl,
            options,
            self.semantic_backprop,
            self.weight_semantic_backprop,
            self.weight_semantic_crossover,
            profile_entries,
            self.feature_names_in_,
        )
        options = attach_profile_search_controls(
            SymbolicRegression,
            jl,
            options,
            profile_entries,
            annealing=self.annealing,
            alpha=self.alpha,
            operator_affinity_overrides=mutation_affinity_options.get("operator_affinity"),
        )
        options = attach_migration_options(
            SymbolicRegression,
            jl,
            options,
            self.migration_intra_profile_weight,
            self.migration_inter_profile_weight,
            profile_entries,
        )
        options = attach_operator_generation(
            SymbolicRegression,
            jl,
            options,
            self.operator_generation_weights,
            self.operator_generation_exploration,
            profile_entries,
            operators,
        )
        sampling_weights, self.feature_sampling_report_ = fit_feature_sampling(
            X,
            y,
            getattr(self, "feature_sampling", "uniform"),
            sample_weight=_feature_selection_weights(
                weights, sigma, sigma_minus, sigma_plus
            ) if getattr(self, "feature_sampling", "uniform") != "uniform" else None,
            supported=(type(self.expression_spec_) is ExpressionSpec),
        )
        if sampling_weights is not None:
            options = SymbolicRegression.with_feature_sampling(
                options, jl_array(sampling_weights)
            )
        elif getattr(self, "feature_sampling", "uniform") in (
            "relevance",
            "relevance_adaptive",
        ):
            options = SymbolicRegression.CoreModule.OptionsStructModule._with_uniform_feature_sampling_view(
                options
            )
        serialized_options = jl_serialize(options)
        saved_state = (
            jl_deserialize(self.julia_state_stream_)
            if self.warm_start and self.julia_state_stream_ is not None
            else None
        )
        if self.warm_start and self.julia_options_stream_ is not None:
            old_options = jl_deserialize(self.julia_options_stream_)
            if (
                getattr(self, "_legacy_loss_migration_source_", None) is not None
                and self.loss_function == self._legacy_loss_migration_source_
            ):
                old_options = _align_legacy_loss_options(old_options, options)
            compatibility_view = (
                SymbolicRegression.CoreModule.OptionsStructModule._feature_sampling_compatibility_view
            )
            SymbolicRegression.CoreModule.check_warm_start_compatibility(
                compatibility_view(old_options), compatibility_view(options)
            )

        if self.rnn_gpsr_seeding and saved_state is None:
            from .rnn_gpsr import (
                TorchRNNConfig,
                TorchRNNGenerator,
                ensure_torch_available,
                _accepted_subtree_keys,
                make_julia_rnn_generator,
            )

            # Fail before entering the Julia search loop so the optional
            # dependency error remains clear and actionable to Python users.
            if self.rnn_gpsr_seed_strategy == "legacy":
                ensure_torch_available()
            python_rnn_generator = TorchRNNGenerator(
                TorchRNNConfig(
                    cell=self.rnn_cell,
                    hidden_size=self.rnn_hidden_size,
                    embedding_size=self.rnn_embedding_size,
                    num_layers=self.rnn_num_layers,
                    learning_rate=self.rnn_learning_rate,
                    weight_decay=self.rnn_weight_decay,
                    epochs=self.rnn_epochs,
                    patience=self.rnn_patience,
                    entropy_weight=self.rnn_entropy_weight,
                    validation_fraction=self.rnn_validation_fraction,
                    min_validation_spearman=self.rnn_min_validation_spearman,
                    top_fraction=self.rnn_top_fraction,
                    rank_loss_weight=self.rnn_rank_loss_weight,
                    elite_supervision_weight=self.rnn_elite_supervision_weight,
                    diversity_weight=self.rnn_diversity_weight,
                    length_penalty=self.rnn_length_penalty,
                    sampling_temperature=self.rnn_sampling_temperature,
                    sampling_top_k=self.rnn_sampling_top_k,
                    sampling_top_p=self.rnn_sampling_top_p,
                    replay_fraction=self.rnn_replay_fraction,
                )
            )
            raw_columns = None
            if self.auto_feature_engineering and feature_scope is None:
                raw_names = set(self._profile_raw_feature_names_)
                raw_columns = jl_array(np.asarray(
                    [name in raw_names for name in self.search_feature_names_], dtype=bool
                ))
            if self.auto_feature_engineering and self.rnn_gpsr_seed_strategy == "profile_diverse":
                keys = _accepted_subtree_keys(
                    self.feature_engineer_.accepted_proposals_, self._profile_raw_feature_names_,
                    self.search_feature_names_,
                )
                if keys:
                    python_rnn_generator._afe_subtrees = jl.Dict([jl.Pair(i, key) for i, key in keys.items()])
            julia_rnn_generator = make_julia_rnn_generator(
                jl, python_rnn_generator, afe_enabled=self.auto_feature_engineering, raw_columns=raw_columns
            )

        rnn_search_options = (
            {"rnn_generator": julia_rnn_generator} if self.rnn_gpsr_seeding else {}
        )

        # Convert data to desired precision

        # This converts the data into a Julia array:
        jl_X = jl_array(np.array(X, dtype=np_dtype).T)
        numeric_y = np.array(y, dtype=np_dtype)
        jl_y = jl_array(numeric_y.T if numeric_y.ndim > 1 else numeric_y)
        if weights is not None:
            if len(weights.shape) == 1:
                jl_weights = jl_array(np.array(weights, dtype=np_dtype))
            else:
                jl_weights = jl_array(np.array(weights, dtype=np_dtype).T)
        else:
            jl_weights = None

        def uncertainty_to_julia(values):
            if values is None:
                return None
            values_array = np.asarray(values, dtype=np_dtype)
            if values_array.ndim == 1:
                return jl_array(values_array)
            return jl_array(values_array.T)

        jl_sigma = uncertainty_to_julia(sigma)
        jl_sigma_minus = uncertainty_to_julia(sigma_minus)
        jl_sigma_plus = uncertainty_to_julia(sigma_plus)

        if len(y.shape) > 1:
            # We set these manually so that they respect Python's 0 indexing
            # (by default Julia will use y1, y2...)
            jl_y_variable_names = jl_array(
                [f"y{_subscriptify(i)}" for i in range(y.shape[1])]
            )
        else:
            jl_y_variable_names = None

        guesses = self.guesses
        afe_report = getattr(self, "feature_engineering_report_", None) or {}
        initialization = afe_report.get("search_initialization")
        if initialization is not None:
            from ._feature_initialization import native_seed_guesses

            generated = native_seed_guesses(
                jl, jl_array, jl_X, self.feature_names_in_, options, operators, initialization
            )
            if generated is not None:
                guesses = generated
        jl_guesses = _prepare_guesses_for_julia(guesses, self.nout_)

        # Convert worker_imports to Julia symbols
        jl_worker_imports = (
            jl_array([jl.Symbol(s) for s in self.worker_imports])
            if self.worker_imports is not None
            else None
        )
        addprocs_function = cluster_manager
        statistics_options, statistics_status = self._search_statistics_options()
        out = SymbolicRegression.equation_search(
            jl_X,
            jl_y,
            weights=jl_weights,
            sigma=jl_sigma,
            sigma_minus=jl_sigma_minus,
            sigma_plus=jl_sigma_plus,
            niterations=int(self.niterations),
            variable_names=jl_array([str(v) for v in self.feature_names_in_]),
            display_variable_names=jl_array(
                [str(v) for v in self.display_feature_names_in_]
            ),
            y_variable_names=jl_y_variable_names,
            options=options,
            guesses=jl_guesses,
            numprocs=numprocs,
            parallelism=parallelism,
            saved_state=saved_state,
            return_state=True,
            run_id=self.run_id_,
            addprocs_function=addprocs_function,
            heap_size_hint_in_bytes=self.heap_size_hint_in_bytes,
            worker_timeout=self.worker_timeout,
            worker_imports=jl_worker_imports,
            progress=runtime_params.progress
            and self.verbosity > 0
            and len(y.shape) == 1,
            verbosity=int(self.verbosity),
            logger=logger,
            **statistics_options,
            **backend_dimension_options,
            **rnn_search_options,
        )
        statistics = None
        if statistics_options:
            statistics = _validate_search_statistics(out.statistics)
            out = out.result
        if self.logger_spec is not None:
            self.logger_spec.write_hparams(logger, self.get_params())
            if not self.warm_start:
                self.logger_spec.close(logger)

        serialized_state = jl_serialize(out)
        self._fitted_exponent_policy_ = self._validate_exponent_policy()
        equations = self.get_hof(out)
        self.julia_options_stream_ = serialized_options
        self.julia_state_stream_ = serialized_state
        self.__dict__.pop("_legacy_loss_migration_source_", None)

        # Set attributes
        self.equations_ = equations
        selection_diagnostic = SymbolicRegression.parent_selection_diagnostic(
            options, X.shape[0], weighted=weights is not None
        )
        self.parent_selection_diagnostic_ = {
            key: str(getattr(selection_diagnostic, key))
            for key in ("requested", "effective", "reason", "epsilon_mode")
        }
        self.parent_selection_diagnostic_.update(
            {
                "case_count": int(selection_diagnostic.case_count),
                "full_case_count": int(selection_diagnostic.full_case_count),
                "subset": bool(selection_diagnostic.subset),
                "weighted": bool(selection_diagnostic.weighted),
            }
        )
        if self.search_surrogate_enabled and "parent" in self.search_surrogate_stages:
            reason = selection_diagnostic.surrogate_parent_fallback_reason
            self.parent_selection_diagnostic_.update(
                surrogate_parent_enabled=True,
                surrogate_stages=tuple(map(str, selection_diagnostic.surrogate_stages)),
                surrogate_parent_mode=str(selection_diagnostic.surrogate_parent_mode),
                surrogate_parent_supported=bool(
                    selection_diagnostic.surrogate_parent_supported
                ),
                surrogate_parent_fallback_reason=None
                if reason is None
                else str(reason),
            )
        self._record_feature_engineering_usage()
        self.rnn_gpsr_initialization_report_ = (
            list(getattr(python_rnn_generator, "initialization_report_", []))
            if python_rnn_generator is not None
            else (
                getattr(self, "rnn_gpsr_initialization_report_", [])
                if saved_state is not None
                else []
            )
        )
        self.rnn_gpsr_diagnostics_ = (
            list(python_rnn_generator.diagnostics_)
            if python_rnn_generator is not None
            else []
        )
        for diagnostic in self.rnn_gpsr_diagnostics_:
            diagnostic.setdefault("lightweight_populations", self.rnn_gpsr_populations)
            diagnostic.setdefault(
                "lightweight_population_size", self.rnn_gpsr_population_size
            )
            diagnostic.setdefault("lightweight_niterations", self.rnn_gpsr_niterations)
            diagnostic.setdefault(
                "lightweight_ncycles_per_iteration",
                self._effective_rnn_gpsr_ncycles_per_iteration(),
            )

        self.search_stats_ = statistics
        self.search_stats_status_ = statistics_status
        ALREADY_RAN = True

        return self

    @_rollback_failed_warm_start
    def fit(
        self,
        X,
        y,
        *,
        weights=None,
        sigma=None,
        sigma_minus=None,
        sigma_plus=None,
        variable_names: ArrayLike[str] | None = None,
        complexity_of_variables: float | list[float] | None = None,
        feature_affinity: ArrayLike | None = None,
        X_dimensions: ArrayLike[DimensionVector] | None = None,
        y_dimensions: DimensionVector | ArrayLike[DimensionVector] | None = None,
    ) -> MySRRegressor:
        """
        Search for equations to fit the dataset and store them in `self.equations_`.

        Parameters
        ----------
        X : ndarray | pandas.DataFrame
            Training data of shape (n_samples, n_features).
        y : ndarray | pandas.DataFrame
            Target values of shape (n_samples,) or (n_samples, n_targets).
            Will be cast to X's dtype if necessary.
        weights : ndarray | pandas.DataFrame
            Weight array of the same shape as `y`.
            Each element is how to weight the mean-square-error loss
            for that particular element of `y`. Alternatively,
            if a custom `loss` was set, it will can be used
            in arbitrary ways.
        sigma : ndarray | pandas.DataFrame
            Positive symmetric measurement uncertainty with the same shape as
            `y`; used when `uncertainty_mode="symmetry"`.
        sigma_minus, sigma_plus : ndarray | pandas.DataFrame
            Positive lower and upper uncertainty widths; both are required
            when `uncertainty_mode="asymmetry"`.
        variable_names : list[str]
            A list of names for the variables, rather than "x0", "x1", etc.
            If `X` is a pandas dataframe, the column names will be used
            instead of `variable_names`. Cannot contain spaces or special
            characters. Avoid variable names which are also
            function names in `sympy`, such as "N".
        complexity_of_variables : int | float | list[int | float] | None
            Complexity per occurrence of a variable. A scalar applies to all
            input columns. A list follows the original column order in `X`.
            The default complexity is 1.
        feature_affinity : array-like | None
            Square variable replacement weights, with source variables on rows
            and candidate replacements on columns. The matrix follows the
            final search columns. With AFE and population profiles, the global
            matrix follows the original columns in `X`. A warm continuation
            reuses its previous matrix when no new matrix is supplied.
        X_dimensions : list[dimension vectors]
            Dimension metadata for `formula_type`, with one specification per
            original input column in `X`. Accepts seven-component exponent
            vectors (length, mass, time, current, temperature, luminosity,
            amount) or mappings such as {"length": 1, "time": -1}.
            Required for `semi_theoretical` and `theoretical`; optional in
            `empirical`, which does not enforce dimensional legality. AFE and
            feature selection propagate the corresponding dimensions.
            Unit strings and physical unit conversion are not supported.
        y_dimensions : dimension vector | list[dimension vectors]
            Target dimension metadata for `formula_type`, using the same format
            as `X_dimensions`. Required for `semi_theoretical` and `theoretical`.
            Pass one specification per output for multioutput `y`. Theoretical
            expressions must match this dimension; semi-theoretical expressions
            use the outer fitted `C_dim` to supply the remaining dimension.
        Returns
        -------
        self : object
            Fitted estimator.
        """
        # Check before resetting fitted state or creating output directories.
        # Old checkpoints remain usable for prediction/export, but cannot
        # resume a removed survival strategy.
        if type(self.return_statistics) is not bool:
            raise TypeError("return_statistics must be a bool")
        if self.warm_start and getattr(self, "_legacy_search_extensions_", False):
            raise ValueError(
                "Legacy mutation/plugin object configuration cannot resume search. "
                "Predictions and exports remain available. Configure the retained "
                "individual parameters and use warm_start=False for a new search."
            )
        if self.warm_start and getattr(self, "_legacy_profile_configuration_", False):
            raise ValueError(
                "Legacy per-population profiles cannot resume search. Configure share-based population_profiles and use warm_start=False."
            )
        if self.warm_start and getattr(self, "_legacy_dimension_configuration_", False):
            raise ValueError(
                "Legacy unit/soft dimensional configuration cannot resume search. "
                "Predictions and exports remain available. Set formula_type and "
                "pass X_dimensions/y_dimensions with warm_start=False for a new search."
            )
        validate_select_k_features(self.select_k_features)
        if self.select_k_features is not None and not self.auto_feature_engineering:
            shape = getattr(X, "shape", None)
            if shape is None:
                try:
                    shape = np.shape(X)
                except ValueError:
                    shape = ()
            if len(shape) == 2:
                validate_select_k_features(self.select_k_features, shape[1])
        if self.warm_start and getattr(self, "julia_state_stream_", None) is not None:
            previous_mask = getattr(self, "selection_mask_", None)
            fitted_k = None if previous_mask is None else int(previous_mask.sum())
            if self.select_k_features != fitted_k:
                raise ValueError(
                    "Cannot change select_k_features during warm_start; use a fresh fit"
                )
            if feature_affinity is None:
                feature_affinity = getattr(
                    self, "feature_affinity_", getattr(self, "feature_affinity", None)
                )
            if complexity_of_variables is None:
                complexity_of_variables = getattr(self, "complexity_of_variables", None)
        self._validate_survival_strategy()
        self._validate_exponent_policy()
        validate_semantic_options(
            self.semantic_backprop,
            self.weight_semantic_backprop,
            self.weight_semantic_crossover,
        )
        validate_migration_weights(
            self.migration_intra_profile_weight, self.migration_inter_profile_weight
        )
        validate_profile_features(
            normalize_profiles(
                self.population_profiles,
                self.populations,
            ),
            afe_enabled=self.auto_feature_engineering,
        )
        if not isinstance(self.auto_feature_engineering, bool):
            raise TypeError("auto_feature_engineering must be a bool")
        if self.auto_feature_engineering:
            if weights is not None or any(
                value is not None for value in (sigma, sigma_minus, sigma_plus)
            ):
                raise NotImplementedError(
                    "Automatic feature engineering does not yet support weighted or "
                    "uncertainty-aware fitting"
                )
            if self.warm_start:
                raise NotImplementedError(
                    "Automatic feature engineering does not yet support warm_start"
                )

        # Init attributes that are not specified in BaseEstimator
        if self.warm_start and hasattr(self, "julia_state_stream_"):
            pass
        else:
            if hasattr(self, "julia_state_stream_"):
                warnings.warn(
                    "The discovered expressions are being reset. "
                    "Please set `warm_start=True` if you wish to continue "
                    "to start a search where you left off.",
                )

            self.equations_ = None
            self.parent_selection_diagnostic_ = None
            self.nout_ = 1
            self.selection_mask_ = None
            self.feature_selection_report_ = None
            self.julia_state_stream_ = None
            self.julia_options_stream_ = None
            self.complexity_of_variables_ = None
            self.X_dimensions_ = None
            self.y_dimensions_ = None
            self.feature_engineer_ = None
            self.feature_engineering_report_ = None
            self.feature_engineering_engine_reports_ = {}
            self.engineered_feature_names_ = []
            self.engineered_feature_expressions_ = {}
            self.engineered_feature_complexities_ = []
            self.engineered_feature_dimensions_ = []
            self.engineered_feature_metadata_ = []
            self.engineered_feature_bundles_ = []
            self.augmented_feature_names_ = None
            self.search_feature_names_ = None

        self.feature_affinity_ = (
            None
            if feature_affinity is None
            else np.array(feature_affinity, dtype=float, copy=True)
        )
        self._setup_equation_file()
        self._clear_equation_file_contents()

        runtime_params = self._validate_and_modify_params()
        parallelism, numprocs = _map_parallelism_params(
            self.parallelism,
            self.procs,
            getattr(self, "multithreading", None),
        )

        (
            X,
            y,
            weights,
            sigma,
            sigma_minus,
            sigma_plus,
            variable_names,
            complexity_of_variables,
            X_dimensions,
            y_dimensions,
        ) = self._validate_and_set_fit_params(
            X,
            y,
            weights,
            sigma,
            sigma_minus,
            sigma_plus,
            variable_names,
            complexity_of_variables,
            X_dimensions,
            y_dimensions,
        )

        random_state = check_random_state(self.random_state)  # For np random
        seed = cast(int, random_state.randint(0, 2**31 - 1))  # For julia random

        # Input feature engineering and selection preserve the target values.
        X, y, variable_names, complexity_of_variables, X_dimensions, y_dimensions = (
            self._pre_transform_training_data(
                X,
                y,
                variable_names,
                complexity_of_variables,
                X_dimensions,
                y_dimensions,
                random_state,
                sample_weight=(
                    _feature_selection_weights(weights, sigma, sigma_minus, sigma_plus)
                    if self.select_k_features is not None
                    else None
                ),
            )
        )

        # Assertion checks
        use_custom_variable_names = variable_names is not None
        # TODO: this is always true.

        _check_assertions(
            X,
            use_custom_variable_names,
            variable_names,
            complexity_of_variables,
            weights,
            y,
            X_dimensions,
            y_dimensions,
            self._supports_export("sympy"),
        )

        if not self.temp_equation_file and not (
            self.warm_start and self.julia_state_stream_ is not None
        ):
            self._checkpoint()

        self._run(
            X,
            y,
            runtime_params,
            weights=weights,
            sigma=sigma,
            sigma_minus=sigma_minus,
            sigma_plus=sigma_plus,
            seed=seed,
            parallelism=parallelism,
            numprocs=numprocs,
        )
        self.__dict__.pop("_legacy_profile_configuration_", None)
        self.__dict__.pop("_legacy_search_extensions_", None)
        self.__dict__.pop("_legacy_dimension_configuration_", None)

        # Then, after fit, we save again, so the pickle file contains
        # the equations:
        if not self.temp_equation_file:
            self._checkpoint()

        return self

    def refresh(self, run_directory: PathLike | None = None) -> None:
        """
        Update self.equations_ with any new options passed.

        For example, updating `extra_sympy_mappings`
        will require a `.refresh()` to update the equations.

        Parameters
        ----------
        checkpoint_file : str or Path
            Path to checkpoint hall of fame file to be loaded.
            The default will use the set `equation_file_`.
        """
        if run_directory is not None:
            self.output_directory_ = str(Path(run_directory).parent)
            self.run_id_ = Path(run_directory).name
            self._clear_equation_file_contents()
        check_is_fitted(self, attributes=["run_id_", "output_directory_"])
        self.equations_ = self.get_hof()
        self._record_feature_engineering_usage()

    def predict(
        self,
        X,
        index: int | list[int] | None = None,
    ) -> ndarray:
        """
        Predict y from input X using the equation chosen by `model_selection`.

        You may see what equation is used by printing this object. X should
        have the same columns as the training data.

        Unlabeled inputs use the original training column order and width,
        including columns removed by feature selection. DataFrame columns
        are matched by name; prediction does not rename caller columns.

        Parameters
        ----------
        X : ndarray | pandas.DataFrame
            Training data of shape `(n_samples, n_features)`.
        index : int | list[int]
            If you want to compute the output of an expression using a
            particular row of `self.equations_`, you may specify the index here.
            For multiple output equations, you must pass a list of indices
            in the same order.
        Returns
        -------
        y_predicted : ndarray of shape (n_samples, nout_)
            Values predicted by substituting `X` into the fitted symbolic
            regression model.

        Raises
        ------
        ValueError
            Raises if the `best_equation` cannot be evaluated.
        """
        check_is_fitted(
            self, attributes=["selection_mask_", "feature_names_in_", "nout_"]
        )
        best_equation = self.get_best(index=index)

        if not isinstance(X, pd.DataFrame) and not self.auto_feature_engineering:
            # Validate the complete original input before selecting columns.
            # Fitted names keep the existing sklearn schema checks and warnings.
            X = check_array(X)
            if self.selection_mask_ is not None:
                X = X[:, self.selection_mask_]
            X = self._validate_data_X(pd.DataFrame(X, columns=self.feature_names_in_))
        else:
            if isinstance(X, pd.DataFrame) and isinstance(X.columns, pd.RangeIndex):
                # Assigning fitted names below must not rename caller-owned columns.
                X = X.copy(deep=False)
            if not isinstance(X, pd.DataFrame):
                X = pd.DataFrame(check_array(X))
            columns = X.columns.astype(str)
            _check_unique_feature_names(columns.str.replace(" ", "_", regex=False))
            if columns.str.contains(" ").any():
                X = X.copy()
                X.columns = columns.str.replace(" ", "_")
                warnings.warn(
                    "Spaces in DataFrame column names are not supported. "
                    "Spaces have been replaced with underscores. \n"
                    "Please rename the columns to valid names."
                )

            if self.auto_feature_engineering and self.feature_engineer_ is not None:
                raw_names = pd.Index(self.raw_feature_names_in_)
                if isinstance(X.columns, pd.RangeIndex):
                    if X.shape[1] != len(raw_names):
                        raise ValueError(
                            "Prediction X must contain the original number of features "
                            "when automatic feature engineering is enabled"
                        )
                    X.columns = raw_names
                else:
                    X = X.reindex(columns=raw_names)
                X_values = check_array(X)
                X_augmented = self.feature_engineer_.transform(X_values)
                X = pd.DataFrame(
                    X_augmented,
                    columns=pd.Index(self.augmented_feature_names_),
                )
                if self.selection_mask_ is not None:
                    X = X.iloc[:, self.selection_mask_]
                X.columns = self.feature_names_in_
            else:
                if isinstance(X.columns, pd.RangeIndex):
                    if self.selection_mask_ is not None:
                        X = X[X.columns[self.selection_mask_]]
                    X.columns = self.feature_names_in_
                X = X.reindex(columns=self.feature_names_in_)
                X = self._validate_data_X(X)
        if self.expression_spec_.evaluates_in_julia:
            X = np.asarray(X)
            X = X.astype(self._get_precision_mapped_dtype(X))

        try:
            if isinstance(best_equation, list):
                assert self.nout_ > 1
                return np.stack(
                    [cast(ndarray, eq["lambda_format"](X)) for eq in best_equation],
                    axis=1,
                )
            else:
                return cast(ndarray, best_equation["lambda_format"](X))
        except Exception as error:
            raise ValueError(
                "Failed to evaluate the expression. "
                "If you are using a custom operator, make sure to define it in `extra_sympy_mappings`, "
                "e.g., `model.set_params(extra_sympy_mappings={'inv': lambda x: 1/x})`, where "
                "`lambda x: 1/x` is a valid SymPy function defining the operator. "
                "You can then run `model.refresh()` to re-load the expressions."
            ) from error

    def sympy(self, index: int | list[int] | None = None):
        """
        Return sympy representation of the equation(s) chosen by `model_selection`.

        Parameters
        ----------
        index : int | list[int]
            If you wish to select a particular equation from
            `self.equations_`, give the index number here. This overrides
            the `model_selection` parameter. If there are multiple output
            features, then pass a list of indices with the order the same
            as the output feature.

        Returns
        -------
        best_equation : str, list[str] of length nout_
            SymPy representation of the best equation.
        """
        if not self._supports_export("sympy"):
            raise ValueError(
                f"`expression_spec={self.expression_spec_}` does not support sympy export."
            )
        self.refresh()
        best_equation = self.get_best(index=index)
        if isinstance(best_equation, list):
            assert self.nout_ > 1
            return [eq["sympy_format"] for eq in best_equation]
        else:
            return best_equation["sympy_format"]

    def latex(
        self, index: int | list[int] | None = None, precision: int = 3
    ) -> str | list[str]:
        """
        Return latex representation of the equation(s) chosen by `model_selection`.

        Parameters
        ----------
        index : int | list[int]
            If you wish to select a particular equation from
            `self.equations_`, give the index number here. This overrides
            the `model_selection` parameter. If there are multiple output
            features, then pass a list of indices with the order the same
            as the output feature.
        precision : int
            The number of significant figures shown in the LaTeX
            representation.
            Default is `3`.

        Returns
        -------
        best_equation : str or list[str] of length nout_
            LaTeX expression of the best equation.
        """
        if not self._supports_export("latex"):
            raise ValueError(
                f"`expression_spec={self.expression_spec_}` does not support latex export."
            )
        self.refresh()
        sympy_representation = self.sympy(index=index)
        if self.nout_ > 1:
            output = []
            for s in sympy_representation:
                latex = sympy2latex(s, prec=precision)
                output.append(latex)
            return output
        return sympy2latex(sympy_representation, prec=precision)

    def jax(self, index=None):
        """
        Return jax representation of the equation(s) chosen by `model_selection`.

        Each equation (multiple given if there are multiple outputs) is a dictionary
        containing {"callable": func, "parameters": params}. To call `func`, pass
        func(X, params). This function is differentiable using `jax.grad`.

        Parameters
        ----------
        index : int | list[int]
            If you wish to select a particular equation from
            `self.equations_`, give the index number here. This overrides
            the `model_selection` parameter. If there are multiple output
            features, then pass a list of indices with the order the same
            as the output feature.

        Returns
        -------
        best_equation : dict[str, Any]
            Dictionary of callable jax function in "callable" key,
            and jax array of parameters as "parameters" key.
        """
        if not self._supports_export("jax"):
            raise ValueError(
                f"`expression_spec={self.expression_spec_}` does not support jax export."
            )
        self.set_params(output_jax_format=True)
        self.refresh()
        best_equation = self.get_best(index=index)
        if isinstance(best_equation, list):
            assert self.nout_ > 1
            return [eq["jax_format"] for eq in best_equation]
        else:
            return best_equation["jax_format"]

    def pytorch(self, index=None):
        """
        Return pytorch representation of the equation(s) chosen by `model_selection`.

        Each equation (multiple given if there are multiple outputs) is a PyTorch module
        containing the parameters as trainable attributes. You can use the module like
        any other PyTorch module: `module(X)`, where `X` is a tensor with the same
        column ordering as trained with.

        Parameters
        ----------
        index : int | list[int]
            If you wish to select a particular equation from
            `self.equations_`, give the index number here. This overrides
            the `model_selection` parameter. If there are multiple output
            features, then pass a list of indices with the order the same
            as the output feature.

        Returns
        -------
        best_equation : torch.nn.Module
            PyTorch module representing the expression.
        """
        if not self._supports_export("torch"):
            raise ValueError(
                f"`expression_spec={self.expression_spec_}` does not support torch export."
            )
        self.set_params(output_torch_format=True)
        self.refresh()
        best_equation = self.get_best(index=index)
        if isinstance(best_equation, list):
            return [eq["torch_format"] for eq in best_equation]
        else:
            return best_equation["torch_format"]

    def get_equation_file(self, i: int | None = None) -> Path:
        if i is not None:
            return (
                Path(self.output_directory_)
                / self.run_id_
                / f"hall_of_fame_output{i}.csv"
            )
        else:
            return Path(self.output_directory_) / self.run_id_ / "hall_of_fame.csv"

    def _read_equation_file(self) -> list[pd.DataFrame]:
        """Read the hall of fame file created by `SymbolicRegression.jl`."""

        try:
            if self.nout_ > 1:
                all_outputs = []
                for i in range(1, self.nout_ + 1):
                    cur_filename = str(self.get_equation_file(i)) + ".bak"
                    if not os.path.exists(cur_filename):
                        cur_filename = str(self.get_equation_file(i))
                    with open(cur_filename, "r", encoding="utf-8") as f:
                        buf = f.read()
                    buf = _preprocess_julia_floats(buf)
                    df = self._postprocess_dataframe(pd.read_csv(StringIO(buf)))
                    all_outputs.append(df)
            else:
                filename = str(self.get_equation_file()) + ".bak"
                if not os.path.exists(filename):
                    filename = str(self.get_equation_file())
                with open(filename, "r", encoding="utf-8") as f:
                    buf = f.read()
                buf = _preprocess_julia_floats(buf)
                all_outputs = [self._postprocess_dataframe(pd.read_csv(StringIO(buf)))]

        except FileNotFoundError:
            raise RuntimeError(
                "Couldn't find equation file! The equation search likely exited "
                "before a single iteration completed."
            )
        return all_outputs

    def _postprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.rename(
            columns={
                "Complexity": "complexity",
                "Loss": "loss",
                "Equation": "equation",
            },
        )

        return df

    def get_hof(
        self,
        search_output=None,
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """Get the equations from a hall of fame file or search output.

        If no arguments entered, the ones used
        previously from a call to MySR will be used.
        """
        check_is_fitted(
            self,
            attributes=[
                "nout_",
                "run_id_",
                "output_directory_",
                "selection_mask_",
                "feature_names_in_",
            ],
        )
        should_read_from_file = (
            not hasattr(self, "equation_file_contents_")
            or self.equation_file_contents_ is None
        )
        if should_read_from_file:
            self.equation_file_contents_ = self._read_equation_file()

        _validate_export_mappings(self.extra_jax_mappings, self.extra_torch_mappings)

        def create_exports(output: pd.DataFrame, output_index: int):
            return self.expression_spec_.create_exports(
                self,
                output,
                search_output,
                output_index if self.nout_ > 1 else None,
            )

        equation_file_contents = cast(list[pd.DataFrame], self.equation_file_contents_)

        ret_outputs: list[pd.DataFrame] = [
            cast(
                pd.DataFrame,
                pd.concat(
                    [
                        output,
                        *(
                            [calculate_scores(output)]
                            if self.loss_scale == "log"
                            else []
                        ),
                        create_exports(output, i),
                    ],
                    axis=1,
                ),
            )
            for i, output in enumerate(equation_file_contents)
        ]

        if self.nout_ > 1:
            return ret_outputs
        return ret_outputs[0]

    def latex_table(
        self,
        indices: list[int] | None = None,
        precision: int = 3,
        columns: list[str] | None = None,
    ) -> str:
        """Create a LaTeX/booktabs table for all, or some, of the equations.

        Parameters
        ----------
        indices : list[int] | list[list[int]]
            If you wish to select a particular subset of equations from
            `self.equations_`, give the row numbers here. By default,
            all equations will be used. If there are multiple output
            features, then pass a list of lists.
        precision : int
            The number of significant figures shown in the LaTeX
            representations.
            Default is `3`.
        columns : list[str]
            Which columns to include in the table.
            Default is `["equation", "complexity", "loss", "score"]`.

        Returns
        -------
        latex_table_str : str
            A string that will render a table in LaTeX of the equations.
        """
        if columns is None:
            columns = ["equation", "complexity", "loss", "score"]
        if not self._supports_export("latex"):
            raise ValueError(
                f"`expression_spec={self.expression_spec_}` does not support latex export."
            )
        self.refresh()

        if isinstance(self.equations_, list):
            if indices is not None:
                assert isinstance(indices, list)
                assert isinstance(indices[0], list)
                assert len(indices) == self.nout_

            table_string = sympy2multilatextable(
                self.equations_, indices=indices, precision=precision, columns=columns
            )
        elif isinstance(self.equations_, pd.DataFrame):
            if indices is not None:
                assert isinstance(indices, list)
                assert isinstance(indices[0], int)

            table_string = sympy2latextable(
                self.equations_, indices=indices, precision=precision, columns=columns
            )
        else:
            raise ValueError(  # noqa: TRY004 - preserve public validation API
                "Invalid type for equations_ to pass to `latex_table`. "
                "Expected a DataFrame or a list of DataFrames."
            )

        return with_preamble(table_string)


def idx_model_selection(
    equations: pd.DataFrame, model_selection: str, *, loss_tolerance: float = 0.0
):
    """Select an expression and return its index."""

    if model_selection == "simplicity":
        return select_simplicity(equations, loss_tolerance)

    # We must default to "accuracy" if no score column is present (like in the case of linear loss_scale)
    model_selection = model_selection if "score" in equations.columns else "accuracy"

    if model_selection == "accuracy":
        chosen_idx = equations["loss"].idxmin()
    elif model_selection == "best":
        threshold = 1.5 * equations["loss"].min()
        filtered_equations = equations.query(f"loss <= {threshold}")
        chosen_idx = filtered_equations["score"].idxmax()
    elif model_selection == "score":
        chosen_idx = equations["score"].idxmax()
    else:
        raise NotImplementedError(
            f"{model_selection} is not a valid model selection strategy."
        )
    return chosen_idx


def calculate_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate scores for each equation based on loss and complexity.

    Score is defined as the negated derivative of the log-loss with respect to complexity.
    A higher score means the equation achieved a much better loss at a slightly higher complexity.
    """
    scores = []
    lastMSE = None
    lastComplexity = 0

    for _, row in df.iterrows():
        curMSE = row["loss"]
        curComplexity = row["complexity"]

        if lastMSE is None:
            cur_score = 0.0
        else:
            if curMSE > 0.0:
                cur_score = -np.log(curMSE / lastMSE) / (curComplexity - lastComplexity)
            else:
                cur_score = np.inf

        scores.append(cur_score)
        lastMSE = curMSE
        lastComplexity = curComplexity

    return pd.DataFrame(
        {
            "score": np.array(scores),
        },
        index=df.index,
    )


def _prepare_guesses_for_julia(guesses, nout) -> VectorValue | None:
    """Convert Python guesses to Julia format.

    Parameters
    ----------
    guesses : list[str] | list[list[str]] | list[dict[str, str]] | list[list[dict[str, str]]] | None
        Initial guesses for equations
    nout : int
        Number of output dimensions

    Returns
    -------
    jl_guesses: VectorValue | None
        Julia-compatible guesses array or None if no guesses provided
    """
    if guesses is None:
        return None

    g = guesses

    if nout == 1:
        if not isinstance(g, list):
            raise ValueError("guesses must be a list for single-output regression")
        elif len(g) == 0:
            g = [[]]
        elif not isinstance(g[0], list):
            g = [g]
        elif len(g) != 1:
            raise ValueError(
                "For single output, provide a list of strings/dicts or "
                "a single-element list of lists"
            )
    else:
        if not (isinstance(g, list) and all(isinstance(x, list) for x in g)):
            raise ValueError(
                "For multi-output (nout > 1) guesses must be a list of lists"
            )
        if len(g) != nout:
            raise ValueError(
                f"Number of guess lists ({len(g)}) must match number of outputs ({nout})"
            )

    julia_guesses = []
    for output_guesses in g:
        julia_output_guesses = []
        for item in output_guesses:
            if isinstance(item, dict):
                # Convert dict to NamedTuple for template expressions
                julia_output_guesses.append(jl_named_tuple(item))
            else:
                # Keep strings as-is
                julia_output_guesses.append(item)
        julia_guesses.append(jl_array(julia_output_guesses))

    return jl_array(julia_guesses)


def _mutate_parameter(param_name: str, param_value):
    if param_name == "batch_size" and param_value is not None and param_value < 1:
        warnings.warn(
            "Given `batch_size` must be greater than or equal to one. "
            "`batch_size` has been increased to equal one."
        )
        return 1

    if (
        param_name == "progress"
        and param_value == True
        and "buffer" not in sys.stdout.__dir__()
    ):
        warnings.warn(
            "Note: it looks like you are running in Jupyter. "
            "The progress bar will be turned off."
        )
        return False

    return param_value


def _map_parallelism_params(
    parallelism: Literal["serial", "multithreading", "multiprocessing"] | None,
    procs: int | None,
    multithreading: bool | None,
) -> tuple[Literal["serial", "multithreading", "multiprocessing"], int | None]:
    """Map old and new parallelism parameters to the new format.

    Parameters
    ----------
    parallelism : str or None
        New parallelism parameter. Can be "serial", "multithreading", or "multiprocessing".
    procs : int or None
        Number of processes parameter.
    multithreading : bool or None
        Old multithreading parameter.

    Returns
    -------
    parallelism : str
        Mapped parallelism mode.
    procs : int or None
        Mapped number of processes.

    Raises
    ------
    ValueError
        If both old and new parameters are specified, or if invalid combinations are given.
    """
    # Check for mixing old and new parameters
    using_new = parallelism is not None
    using_old = multithreading is not None

    if using_new and using_old:
        raise ValueError(
            "Cannot mix old and new parallelism parameters. "
            "Use either `parallelism` and `numprocs`, or `procs` and `multithreading`."
        )
    elif using_old:
        warnings.warn(
            "The `multithreading: bool` parameter has been deprecated in favor "
            "of `parallelism: Literal['multithreading', 'serial', 'multiprocessing']`.\n"
            "Previous usage of `multithreading=True` (default) is now `parallelism='multithreading'`; "
            "`multithreading=False, procs=0` is now `parallelism='serial'`; and "
            "`multithreading=True, procs={int}` is now `parallelism='multiprocessing', procs={int}`."
        )
        if multithreading:
            _parallelism: Literal["multithreading", "multiprocessing", "serial"] = (
                "multithreading"
            )
            _procs = None
        elif procs is not None and procs > 0:
            _parallelism = "multiprocessing"
            _procs = procs
        else:
            _parallelism = "serial"
            _procs = None
    elif using_new:
        _parallelism = cast(
            Literal["serial", "multithreading", "multiprocessing"], parallelism
        )
        _procs = procs
    else:
        _parallelism = "multithreading"
        _procs = None

    if _parallelism not in {"serial", "multithreading", "multiprocessing"}:
        raise ValueError(
            "`parallelism` must be one of 'serial', 'multithreading', or 'multiprocessing'"
        )
    elif _parallelism == "serial" and _procs is not None:
        warnings.warn(
            "`numprocs` is specified but will be ignored since `parallelism='serial'`"
        )
        _procs = None
    elif parallelism == "multithreading" and _procs is not None:
        warnings.warn(
            "`numprocs` is specified but will be ignored since `parallelism='multithreading'`"
        )
        _procs = None
    elif parallelism == "multiprocessing" and _procs is None:
        _procs = cpu_count()

    return _parallelism, _procs
