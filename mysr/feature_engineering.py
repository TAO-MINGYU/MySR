"""AI Feynman-inspired automatic input feature engineering.

This module is an independent implementation for MySR. It borrows the ideas of
surrogate interpolation, symmetry tests, separability, compositionality, and
recursive dimensional reduction from AI Feynman, but it does not copy or import
AI Feynman source code. MySRCore remains responsible for the final SR search.

References: Udrescu and Tegmark, "AI Feynman" (Science Advances, 2020);
Udrescu et al., "AI Feynman 2.0" (NeurIPS, 2020); and the MIT-licensed official
implementation at https://github.com/SJ001/AI-Feynman.
"""

from __future__ import annotations

import inspect
import re
import warnings
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from itertools import chain, combinations, combinations_with_replacement, islice, product, zip_longest
from time import perf_counter
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh
from scipy.stats import rankdata  # type: ignore
from scipy.optimize import minimize, minimize_scalar  # type: ignore
from sklearn.exceptions import ConvergenceWarning  # type: ignore
from sklearn.inspection import permutation_importance  # type: ignore
from sklearn.metrics import r2_score  # type: ignore
from sklearn.model_selection import train_test_split  # type: ignore
from sklearn.neural_network import MLPRegressor  # type: ignore
from sklearn.pipeline import Pipeline  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore
from sklearn.utils import check_random_state  # type: ignore

from .dimensions import (
    DimensionVector,
    dimension_add,
    dimension_equal,
    dimension_is_zero,
    dimension_scale,
    dimension_sub,
    dimension_to_string,
)
from .exponent_policy import ExponentPolicy, allows_feature_node

def _round_robin(streams):
    queue = deque(map(iter, streams))
    while queue:
        stream = queue.popleft()
        node = next(stream, None)
        if node is not None:
            yield node
            queue.append(stream)


CandidateOperator = Literal["sub", "add", "mul", "div"]
CompositionOperator = Literal[
    "sub",
    "add",
    "mul",
    "div",
    "normalized_sub",
    "hypot",
    "log_ratio",
    "exp_ratio",
    "sin_ratio",
    "cos_ratio",
]
UnaryOperator = Literal[
    "square",
    "cube",
    "sqrt_abs",
    "reciprocal",
    "abs",
    "log_abs",
    "exp",
    "sin",
    "cos",
]


@dataclass(frozen=True)
class SurrogateEngineConfig:
    """Configuration for the AI Feynman-inspired surrogate branch."""

    enabled: bool = True
    candidate_operators: tuple[CandidateOperator, ...] = (
        "sub",
        "add",
        "mul",
        "div",
    )
    # Operators used by the bounded recursive composition search.  The original
    # four operators remain available for backwards compatibility; the additional
    # families mirror common AI-Feynman reductions without enabling arbitrary
    # expression enumeration.
    composition_operators: tuple[CompositionOperator, ...] = ()
    candidate_unary_operators: tuple[UnaryOperator, ...] = (
        "square",
        "cube",
        "sqrt_abs",
        "reciprocal",
        "abs",
        "log_abs",
        "exp",
        "sin",
        "cos",
    )
    enable_pairwise_symmetry: bool = True
    enable_unary_composition: bool = True
    enable_recursive_composition: bool = True
    enable_separability: bool = True
    enable_parameterized_symmetry: bool = True
    enable_power_composition: bool = True
    # Structural candidates are part of the default AFE path.  Every branch is
    # bounded by the candidate/beam budgets below; callers can still disable a
    # family explicitly when running an ablation.
    enable_structural_basis: bool = True
    enable_anti_invariance: bool = True
    enable_gradient_probes: bool = True
    enable_structural_unary_basis: bool = True
    enable_elementary_symmetric_basis: bool = True
    enable_dimensionless_basis: bool = True
    enable_permutation_basis: bool = True
    gradient_min_score: float = 0.85
    gradient_step_fraction: float = 1.0e-3
    max_gradient_pairs: int = 128
    max_structural_candidates: int = 256
    structural_min_score: float = 0.10
    power_exponents: tuple[float, ...] = (0.5, 1.5, 2.5, -0.5)
    surrogate_min_r2: float = 0.80
    surrogate_ensemble_size: int = 3
    surrogate_stability_min_fraction: float = 2.0 / 3.0
    construction_fraction: float = 0.15
    validation_fraction: float = 0.15
    invariance_min_score: float = 0.90
    separability_min_score: float = 0.92
    composition_min_score: float = 0.35
    composition_min_improvement: float = 0.05
    high_confidence_composition_score: float = 0.98
    relevance_min_fraction: float = 0.05
    invariance_relative_tolerance: float = 0.01
    n_perturbations: int = 4
    perturbation_scales: tuple[float, ...] = (0.18, 0.35, 0.55)
    max_candidate_pairs: int = 256
    max_parameterized_candidates: int = 24
    parameter_search_min_score: float = 0.40
    parameter_min: float = 0.125
    parameter_max: float = 8.0
    parameter_grid_size: int = 9
    parameter_identity_tolerance: float = 0.05
    parameter_boundary_tolerance: float = 0.04
    parameter_min_improvement: float = 0.04
    max_composition_candidates: int = 512
    max_separability_partitions: int = 32
    max_subset_size: int = 3
    max_composition_depth: int = 3
    composition_beam_width: int = 32
    max_generated_features: int = 24
    max_total_candidates: int = 1024
    complexity_penalty: float = 0.015
    exp_input_limit: float = 20.0
    hidden_layer_sizes: tuple[int, ...] = (32, 32)
    max_iter: int = 1000


@dataclass(frozen=True)
class PairSymmetryCandidate:
    """Internal parameterized pairwise symmetry hypothesis."""

    operator: CandidateOperator
    left_index: int
    right_index: int
    parameter: float = 1.0
    parameterized: bool = False


@dataclass(frozen=True)
class FEATEngineConfig:
    """Configuration for the lightweight MySR-native FEAT-like branch."""

    enabled: bool = False
    population_size: int = 24
    generations: int = 8
    max_evaluations: int = 240
    max_depth: int = 3
    max_bundle_size: int = 4
    max_generated_features: int = 6
    max_seed_nodes: int = 96
    binary_operators: tuple[CandidateOperator, ...] = (
        "add",
        "sub",
        "mul",
        "div",
        "normalized_sub",
    )
    unary_operators: tuple[UnaryOperator, ...] = (
        "square",
        "cube",
        "sqrt_abs",
        "abs",
        "log_abs",
        "reciprocal",
        "exp",
        "sin",
        "cos",
    )
    construction_fraction: float = 0.20
    validation_fraction: float = 0.20
    ridge_alpha: float = 1.0e-3
    crossover_rate: float = 0.45
    mutation_rate: float = 0.85
    min_validation_improvement: float = 0.03
    max_abs_value: float = 1.0e12
    min_feature_std: float = 1.0e-10
    duplicate_correlation: float = 0.9995
    complexity_tiebreak: float = 1.0e-4
    seed_search: bool = False
    seed_max_terms: int = 3
    seed_layout: str = "legacy"
    evolution_reserve: int = 0
    seed_screen_budget: int = 256
    proxy_model: str = "ridge"
    proxy_max_terms: int = 3
    proxy_max_complexity: int = 18
    parameterized_trig_budget: int = 0
    parameterized_trig_pair_budget: int = 0
    parameterized_curve_budget: int = 0
    parameterized_curve_interactions: bool = False
    parameterized_curve_families: tuple[str, ...] | None = None


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Top-level automatic feature-engineering configuration.

    The formula type is owned by :class:`MySRRegressor`. Keeping a second
    public formula-type field here would allow feature engineering and the
    MySRCore search to use different dimensional policies.
    """

    surrogate_engine: SurrogateEngineConfig = field(
        default_factory=SurrogateEngineConfig
    )
    feat_engine: FEATEngineConfig = field(default_factory=FEATEngineConfig)
    max_generated_features: int = 12


def coerce_feature_engineering_config(
    config: FeatureEngineeringConfig | dict[str, Any],
) -> FeatureEngineeringConfig:
    """Normalize a public config object or a convenient nested dictionary."""

    if isinstance(config, FeatureEngineeringConfig):
        normalized = config
    elif isinstance(config, dict):
        if "mode" in config:
            raise ValueError(
                "feature_engineering_config.mode was removed; automatic feature "
                "engineering always injects accepted features into the search"
            )
        if "formula_type" in config:
            raise ValueError(
                "formula_type is owned by MySRRegressor; pass it as "
                "MySRRegressor(formula_type=...) instead of nesting it in "
                "feature_engineering_config"
            )
        surrogate_value = config.get("surrogate_engine", {})
        feat_value = config.get("feat_engine", {})
        surrogate = (
            surrogate_value
            if isinstance(surrogate_value, SurrogateEngineConfig)
            else SurrogateEngineConfig(**surrogate_value)
        )
        feat = (
            feat_value
            if isinstance(feat_value, FEATEngineConfig)
            else FEATEngineConfig(**feat_value)
        )
        normalized = FeatureEngineeringConfig(
            surrogate_engine=surrogate,
            feat_engine=feat,
            # Preserve the raw value until the shared validation below. Casting
            # here would silently turn values such as 2.5 into 2 and booleans
            # into integers, hiding malformed public configuration.
            max_generated_features=config.get("max_generated_features", 12),
        )
    else:
        raise TypeError(
            "feature_engineering_config must be a FeatureEngineeringConfig or dictionary"
        )
    surrogate_value = normalized.surrogate_engine
    feat_value = normalized.feat_engine
    if isinstance(surrogate_value, dict):
        surrogate_value = SurrogateEngineConfig(**surrogate_value)
    if isinstance(feat_value, dict):
        feat_value = FEATEngineConfig(**feat_value)
    if (
        surrogate_value is not normalized.surrogate_engine
        or feat_value is not normalized.feat_engine
    ):
        normalized = replace(
            normalized,
            surrogate_engine=surrogate_value,
            feat_engine=feat_value,
        )
    if not isinstance(normalized.max_generated_features, int) or isinstance(
        normalized.max_generated_features, bool
    ):
        raise TypeError("max_generated_features must be an integer")
    if normalized.max_generated_features < 1:
        raise ValueError("max_generated_features must be positive")
    return normalized


@dataclass(frozen=True)
class FeatureComplexitySpec:
    """Cross-language complexity contract for replayable feature trees.

    MySRCore computes a custom complexity by recursively summing variable leaves,
    constant leaves, and operator nodes. This immutable Python specification
    mirrors that public ``ComplexityMapping`` subset so generated feature columns
    can carry the cost of their expanded expression instead of being treated as
    free terminal variables.
    """

    variable_complexities: tuple[float, ...]
    constant_complexity: float = 1.0
    operator_complexities: tuple[tuple[str, float], ...] = ()

    @classmethod
    def from_user(
        cls,
        n_features: int,
        complexity_of_variables: float | Sequence[float] | None = None,
        complexity_of_constants: float | None = None,
        complexity_of_operators: Mapping[str, float] | None = None,
    ) -> FeatureComplexitySpec:
        if n_features < 1:
            raise ValueError("n_features must be positive")
        if complexity_of_variables is None:
            variable_values = [1.0] * n_features
        elif isinstance(complexity_of_variables, Sequence) and not isinstance(
            complexity_of_variables, (str, bytes)
        ):
            if len(complexity_of_variables) != n_features:
                raise ValueError(
                    "The number of elements in `complexity_of_variables` must equal "
                    "the number of input features for automatic feature engineering."
                )
            variable_values = [float(value) for value in complexity_of_variables]
        else:
            variable_values = [float(complexity_of_variables)] * n_features
        constant_value = (
            1.0 if complexity_of_constants is None else float(complexity_of_constants)
        )
        if not np.isfinite(variable_values).all() or not np.isfinite(constant_value):
            raise ValueError("complexity values must be finite")
        operator_values: list[tuple[str, float]] = []
        if complexity_of_operators is not None:
            for name, value in complexity_of_operators.items():
                numeric_value = float(value)
                if not np.isfinite(numeric_value):
                    raise ValueError("operator complexity values must be finite")
                operator_values.append((str(name), numeric_value))
        return cls(
            variable_complexities=tuple(variable_values),
            constant_complexity=constant_value,
            operator_complexities=tuple(sorted(operator_values)),
        )

    @property
    def operator_map(self) -> dict[str, float]:
        return dict(self.operator_complexities)

    def variable_cost(self, index: int) -> float:
        try:
            return self.variable_complexities[index]
        except IndexError as error:  # pragma: no cover - defensive tree validation
            raise ValueError(f"feature index {index} is outside the complexity specification") from error

    def operator_cost(self, feature_operator: str) -> float:
        """Return the backend cost for a FeatureNode operator.

        The feature engine uses readable internal names while MySRCore stores the
        actual operator spelling. Composite helpers intentionally resolve to the
        operators present in their expanded expression.
        """

        aliases = {
            "add": "+",
            "sub": "-",
            "mul": "*",
            "div": "/",
            "power": "^",
            "square": "^",
            "cube": "^",
            "sqrt_abs": "sqrt",
            "log_abs": "log",
            "reciprocal": "/",
        }
        mapping = self.operator_map
        # Honor an explicitly configured readable helper name (for example
        # "square") before falling back to its expanded backend operator.
        if feature_operator in mapping:
            return float(mapping[feature_operator])
        backend_name = aliases.get(feature_operator, feature_operator)
        return float(mapping.get(backend_name, mapping.get(feature_operator, 1.0)))


@dataclass(frozen=True)
class FeatureDimensionSpec:
    """Dimension context used to screen generated feature ASTs."""

    input_dimensions: tuple[DimensionVector, ...]
    target_dimension: DimensionVector | None
    policy: Literal["ignore", "compatible", "strict"]

    def __post_init__(self) -> None:
        if self.policy not in {"ignore", "compatible", "strict"}:
            raise ValueError("dimension policy must be 'ignore', 'compatible', or 'strict'")
        for index, dimension in enumerate(self.input_dimensions):
            if len(dimension) != 7 or not np.all(np.isfinite(dimension)):
                raise ValueError(
                    f"input_dimensions[{index}] must be a finite seven-component vector"
                )
        if self.target_dimension is not None and (
            len(self.target_dimension) != 7
            or not np.all(np.isfinite(self.target_dimension))
        ):
            raise ValueError(
                "target_dimension must be a finite seven-component vector"
            )

    def _infer(self, node: FeatureNode) -> tuple[DimensionVector | None, str, str | None]:
        if node.operator == "variable":
            if node.index is None or not isinstance(node.index, int) or node.index < 0:
                return None, "unknown", "feature_index"
            try:
                dimension = self.input_dimensions[node.index]
            except IndexError:
                return None, "1", "feature_index"
            return dimension, dimension_to_string(dimension), None
        if node.operator == "constant":
            return (0.0,) * 7, "1", None

        child_results = [self._infer(child) for child in node.children]
        if any(result[2] is not None for result in child_results):
            return None, "unknown", "dimension_unknown" if self.policy == "ignore" else "dimension_constraint"
        dimensions_raw = [result[0] for result in child_results]
        if any(dimension is None for dimension in dimensions_raw):
            return None, "unknown", "dimension_unknown" if self.policy == "ignore" else "dimension_constraint"
        dimensions = [cast(DimensionVector, dimension) for dimension in dimensions_raw]
        zero = (0.0,) * 7

        if node.operator == "square":
            output = dimension_scale(dimensions[0], 2.0)
            return output, dimension_to_string(output), None
        if node.operator == "cube":
            output = dimension_scale(dimensions[0], 3.0)
            return output, dimension_to_string(output), None
        if node.operator == "sqrt_abs":
            output = dimension_scale(dimensions[0], 0.5)
            return output, dimension_to_string(output), None
        if node.operator == "log_abs":
            if not dimension_is_zero(dimensions[0]):
                if self.policy == "ignore":
                    return None, "unknown", "dimension_unknown"
                return None, "1", "dimension_constraint"
            return zero, "1", None
        if node.operator == "reciprocal":
            output = dimension_scale(dimensions[0], -1.0)
            return output, dimension_to_string(output), None
        if node.operator == "power":
            if node.value is None:
                return None, "1", "missing_exponent"
            output = dimension_scale(dimensions[0], node.value)
            return output, dimension_to_string(output), None
        if node.operator in {"normalized_sub", "hypot"}:
            if not dimension_equal(dimensions[0], dimensions[1]):
                if self.policy == "ignore":
                    return None, "unknown", "dimension_unknown"
                return None, "1", "dimension_constraint"
            if node.operator == "normalized_sub":
                return zero, "1", None
            return dimensions[0], dimension_to_string(dimensions[0]), None
        if node.operator in {"log_ratio", "exp_ratio", "sin_ratio", "cos_ratio"}:
            ratio_dimension = dimension_sub(dimensions[0], dimensions[1])
            if not dimension_is_zero(ratio_dimension):
                if self.policy == "ignore":
                    return None, "unknown", "dimension_unknown"
                return None, "1", "dimension_constraint"
            if node.operator == "log_ratio":
                return zero, "1", None
            return zero, "1", None
        if node.operator in {"add", "sub"}:
            if not dimension_equal(dimensions[0], dimensions[1]):
                if self.policy == "ignore":
                    return None, "unknown", "dimension_unknown"
                return None, "1", "dimension_constraint"
            return dimensions[0], dimension_to_string(dimensions[0]), None
        if node.operator == "mul":
            output = dimension_add(dimensions[0], dimensions[1])
            return output, dimension_to_string(output), None
        if node.operator == "div":
            output = dimension_sub(dimensions[0], dimensions[1])
            return output, dimension_to_string(output), None
        if node.operator in {"exp", "sin", "cos"}:
            if not dimension_is_zero(dimensions[0]):
                if self.policy == "ignore":
                    return None, "unknown", "dimension_unknown"
                return None, "1", "dimension_constraint"
            return zero, "1", None
        if node.operator == "abs":
            return dimensions[0], dimension_to_string(dimensions[0]), None
        return None, "1", "unsupported_operator"

    def validate(self, node: FeatureNode) -> tuple[bool, str, str | None]:
        dimension, expression, reason = self._infer(node)
        if self.policy == "ignore":
            # Empirical mode never rejects a candidate because of dimensions.
            # Keep an explicit marker when propagation is not physically defined.
            return True, expression, None
        if reason is not None or dimension is None:
            return False, expression, reason or "dimension_constraint"
        if self.policy == "strict":
            if self.target_dimension is None:
                return False, expression, "missing_output_dimension"
            if not dimension_equal(dimension, self.target_dimension):
                return False, expression, "output_dimension_mismatch"
        return True, expression, None


_BINARY_FEATURE_OPERATORS = frozenset(
    {
        "add",
        "sub",
        "mul",
        "div",
        "normalized_sub",
        "hypot",
        "log_ratio",
        "exp_ratio",
        "sin_ratio",
        "cos_ratio",
    }
)
_UNARY_FEATURE_OPERATORS = frozenset(
    {
        "square",
        "cube",
        "sqrt_abs",
        "reciprocal",
        "abs",
        "log_abs",
        "exp",
        "sin",
        "cos",
    }
)


def _format_feature_number(value: float) -> str:
    """Retain compact legacy tokens when they round-trip to the exact Float64."""
    number = float(value)
    if number == 0 and np.signbit(number):
        return "-0.0"
    compact = format(number, ".10g")
    return compact if float(compact).hex() == number.hex() else repr(number)



@dataclass(frozen=True)
class FeatureNode:
    """A small replayable expression tree built only from input columns."""

    operator: str
    children: tuple[FeatureNode, ...] = ()
    index: int | None = None
    value: float | None = None

    def __post_init__(self) -> None:
        """Reject malformed public trees before they reach replay or inference."""

        if self.operator == "variable":
            if (
                self.children
                or self.value is not None
                or self.index is None
                or not isinstance(self.index, int)
                or isinstance(self.index, bool)
                or self.index < 0
            ):
                raise ValueError(
                    "variable FeatureNode requires a non-negative integer index "
                    "and no children or value"
                )
            return
        if self.operator == "constant":
            if self.children or self.index is not None or self.value is None:
                raise ValueError(
                    "constant FeatureNode requires a finite value and no children or index"
                )
            if not np.isfinite(float(self.value)):
                raise ValueError("constant FeatureNode value must be finite")
            return
        if self.operator == "power":
            if (
                len(self.children) != 1
                or self.index is not None
                or self.value is None
                or not np.isfinite(float(self.value))
            ):
                raise ValueError(
                    "power FeatureNode requires one child and a finite exponent"
                )
            return
        if self.operator in _UNARY_FEATURE_OPERATORS:
            if len(self.children) != 1 or self.index is not None or self.value is not None:
                raise ValueError(
                    f"{self.operator} FeatureNode requires exactly one child"
                )
            return
        if self.operator in _BINARY_FEATURE_OPERATORS:
            if len(self.children) != 2 or self.index is not None or self.value is not None:
                raise ValueError(
                    f"{self.operator} FeatureNode requires exactly two children"
                )
            return
        raise ValueError(f"Unsupported feature operator: {self.operator}")

    @staticmethod
    def variable(index: int) -> FeatureNode:
        return FeatureNode("variable", index=index)

    @staticmethod
    def constant(value: float) -> FeatureNode:
        return FeatureNode("constant", value=float(value))

    @staticmethod
    def power(child: FeatureNode, exponent: float) -> FeatureNode:
        return FeatureNode("power", (child,), value=float(exponent))

    @property
    def depth(self) -> int:
        if self.operator in {"variable", "constant"}:
            return 0
        if self.operator == "normalized_sub":
            # normalized_sub expands to one binary root and one binary child.
            return 2 + max(child.depth for child in self.children)
        if self.operator in {"hypot", "log_ratio"}:
            # hypot expands to sqrt(add(power(...), power(...))); log_ratio
            # expands to log(abs(div(...))).
            return 3 + max(child.depth for child in self.children)
        if self.operator in {"exp_ratio", "sin_ratio", "cos_ratio"}:
            return 2 + max(child.depth for child in self.children)
        return 1 + max(child.depth for child in self.children)

    @property
    def complexity(self) -> int:
        if self.operator in {"variable", "constant"}:
            return 1
        return 1 + sum(child.complexity for child in self.children)

    def ast_complexity(self, spec: FeatureComplexitySpec) -> float:
        """Compute the MySRCore-compatible expanded AST complexity.

        ``FeatureNode`` helper operators such as ``square`` and ``reciprocal``
        are expanded to the expression that is sent to the backend metadata
        contract, including exponent/reciprocal constants where applicable.
        """

        if self.operator == "variable":
            assert self.index is not None
            return spec.variable_cost(self.index)
        if self.operator == "constant":
            return spec.constant_complexity

        child_costs = [child.ast_complexity(spec) for child in self.children]
        # An explicitly named feature operator is a deliberate user override of
        # the default expanded-AST fallback. This is important for helper names
        # such as square/cube and for custom composition operators.
        if self.operator in spec.operator_map:
            hidden_constant = spec.constant_complexity if self.operator == "power" else 0.0
            return (
                spec.operator_cost(self.operator)
                + sum(child_costs)
                + hidden_constant
            )
        if self.operator == "square":
            # MySRCore's built-in square is defined as x * x.
            return spec.operator_cost("*") + 2.0 * child_costs[0]
        if self.operator == "cube":
            # MySRCore's built-in cube is defined as x * x * x.
            return (
                2.0 * spec.operator_cost("*")
                + 3.0 * child_costs[0]
            )
        if self.operator == "power":
            return (
                spec.operator_cost("^")
                + child_costs[0]
                + spec.constant_complexity
            )
        if self.operator == "sqrt_abs":
            return (
                spec.operator_cost("sqrt")
                + spec.operator_cost("abs")
                + child_costs[0]
            )
        if self.operator == "log_abs":
            return (
                spec.operator_cost("log")
                + spec.operator_cost("abs")
                + child_costs[0]
            )
        if self.operator == "reciprocal":
            return (
                spec.operator_cost("/")
                + spec.constant_complexity
                + child_costs[0]
            )
        if self.operator == "normalized_sub":
            # (a - b) / (a + b) expands both children twice.
            return (
                spec.operator_cost("-")
                + spec.operator_cost("+")
                + spec.operator_cost("/")
                + 2.0 * sum(child_costs)
            )
        if self.operator == "hypot":
            # sqrt(a² + b²), represented explicitly with two power nodes and
            # their constant leaves in the replayed AST.
            return (
                spec.operator_cost("sqrt")
                + spec.operator_cost("+")
                + 2.0 * (spec.operator_cost("^") + spec.constant_complexity)
                + sum(child_costs)
            )
        if self.operator == "log_ratio":
            return (
                spec.operator_cost("log")
                + spec.operator_cost("abs")
                + spec.operator_cost("/")
                + sum(child_costs)
            )
        if self.operator in {"exp_ratio", "sin_ratio", "cos_ratio"}:
            return (
                spec.operator_cost(self.operator.removesuffix("_ratio"))
                + spec.operator_cost("/")
                + sum(child_costs)
            )
        return spec.operator_cost(self.operator) + sum(child_costs)

    @property
    def input_indices(self) -> tuple[int, ...]:
        if self.operator == "variable":
            assert self.index is not None
            return (self.index,)
        if self.operator == "constant":
            return ()
        return tuple(
            sorted({index for child in self.children for index in child.input_indices})
        )

    @property
    def signature(self) -> str:
        if self.operator == "variable":
            return f"x{self.index}"
        if self.operator == "constant":
            assert self.value is not None
            return f"c{_format_feature_number(self.value)}"
        if self.operator == "power":
            assert self.value is not None
            return f"power({self.children[0].signature},{_format_feature_number(self.value)})"
        child_signatures = [child.signature for child in self.children]
        if self.operator in {"add", "mul", "hypot"}:
            child_signatures.sort()
        return f"{self.operator}({','.join(child_signatures)})"

    def expression(self, variable_names: Sequence[str]) -> str:
        if self.operator == "variable":
            assert self.index is not None
            return variable_names[self.index]
        if self.operator == "constant":
            assert self.value is not None
            return f"{_format_feature_number(self.value)}"
        children = [child.expression(variable_names) for child in self.children]
        if (self.operator in {"div", "log_ratio", "exp_ratio", "sin_ratio", "cos_ratio"}
                and self.children[1].operator == "reciprocal"):
            children[1] = f"({children[1]})"
        if self.operator == "power":
            assert self.value is not None
            return f"({children[0]})^{_format_feature_number(self.value)}"
        if self.operator == "normalized_sub":
            return f"(({children[0]} - {children[1]}) / ({children[0]} + {children[1]}))"
        if self.operator == "hypot":
            return f"sqrt(({children[0]})^2 + ({children[1]})^2)"
        if self.operator == "log_ratio":
            return f"log(abs(({children[0]} / {children[1]})))"
        if self.operator in {"exp_ratio", "sin_ratio", "cos_ratio"}:
            function = self.operator.removesuffix("_ratio")
            return f"{function}(({children[0]} / {children[1]}))"
        symbols = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
        if self.operator in symbols:
            return f"({children[0]} {symbols[self.operator]} {children[1]})"
        formats = {
            "square": "({0})^2",
            "cube": "({0})^3",
            "sqrt_abs": "sqrt(abs({0}))",
            "reciprocal": "1/({0})",
            "abs": "abs({0})",
            "log_abs": "log(abs({0}))",
            "exp": "exp({0})",
            "sin": "sin({0})",
            "cos": "cos({0})",
        }
        return formats[self.operator].format(children[0])

    def evaluate(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.operator == "variable":
            assert self.index is not None
            return np.asarray(X[:, self.index], dtype=float)
        if self.operator == "constant":
            assert self.value is not None
            return np.full(X.shape[0], self.value, dtype=float)
        values = [child.evaluate(X) for child in self.children]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.operator == "add":
                result = values[0] + values[1]
            elif self.operator == "sub":
                result = values[0] - values[1]
            elif self.operator == "mul":
                result = values[0] * values[1]
            elif self.operator == "div":
                result = values[0] / values[1]
            elif self.operator == "square":
                result = values[0] ** 2
            elif self.operator == "cube":
                result = values[0] ** 3
            elif self.operator == "sqrt_abs":
                result = np.sqrt(np.abs(values[0]))
            elif self.operator == "reciprocal":
                result = 1.0 / values[0]
            elif self.operator == "abs":
                result = np.abs(values[0])
            elif self.operator == "log_abs":
                result = np.log(np.abs(values[0]))
            elif self.operator == "exp":
                result = np.exp(values[0])
            elif self.operator == "sin":
                result = np.sin(values[0])
            elif self.operator == "cos":
                result = np.cos(values[0])
            elif self.operator == "power":
                assert self.value is not None
                result = values[0] ** self.value
            elif self.operator == "normalized_sub":
                result = (values[0] - values[1]) / (values[0] + values[1])
            elif self.operator == "hypot":
                result = np.sqrt(values[0] ** 2 + values[1] ** 2)
            elif self.operator == "log_ratio":
                result = np.log(np.abs(values[0] / values[1]))
            elif self.operator == "exp_ratio":
                result = np.exp(values[0] / values[1])
            elif self.operator == "sin_ratio":
                result = np.sin(values[0] / values[1])
            elif self.operator == "cos_ratio":
                result = np.cos(values[0] / values[1])
            else:  # pragma: no cover
                raise ValueError(f"Unsupported feature operator: {self.operator}")
        return np.asarray(result, dtype=float)

    def dimension_expression(
        self, input_dimensions: Sequence[DimensionVector]
    ) -> str:
        """Build a compact dimension label for metadata replay."""

        _, expression, _ = FeatureDimensionSpec(
            tuple(input_dimensions), None, "ignore"
        )._infer(self)
        return expression


@dataclass(frozen=True)
class FeatureProposal:
    """An accepted or rejected replayable feature candidate."""

    operator: str
    left_index: int
    right_index: int
    name: str
    expression: str
    invariance_score: float
    relevance_score: float
    support_fraction: float
    accepted: bool
    rejection_reason: str | None = None
    feature_kind: Literal[
        "pairwise_symmetry",
        "unary_composition",
        "recursive_composition",
        "structural_invariant",
        "structural_anti_invariant",
        "feat_evolved",
    ] = "pairwise_symmetry"
    depth: int = 1
    complexity: float = 3.0
    validation_score: float = 0.0
    improvement_score: float = 0.0
    construction_score: float = 0.0
    stability_fraction: float = 1.0
    parameter: float | None = None
    relation_kind: str | None = None
    structural_score: float = 0.0
    structural_gate: bool = False
    utility_gate: bool = False
    selected_for_injection: bool = False
    selection_reason: str | None = None
    node: FeatureNode | None = field(default=None, repr=False, compare=False)

    @property
    def input_indices(self) -> tuple[int, ...]:
        if self.node is not None:
            return self.node.input_indices
        return tuple(sorted({self.left_index, self.right_index}))

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.node is not None:
            return self.node.evaluate(X)
        left = X[:, self.left_index]
        right = X[:, self.right_index]
        with np.errstate(divide="ignore", invalid="ignore"):
            values = {
                "sub": left - right,
                "add": left + right,
                "mul": left * right,
                "div": left / right,
            }[self.operator]
        return np.asarray(values, dtype=float)

    def to_record(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "input_indices": self.input_indices,
            "left_index": self.left_index,
            "right_index": self.right_index,
            "name": self.name,
            "expression": self.expression,
            "feature_kind": self.feature_kind,
            "depth": self.depth,
            "complexity": self.complexity,
            "invariance_score": self.invariance_score,
            "relevance_score": self.relevance_score,
            "validation_score": self.validation_score,
            "improvement_score": self.improvement_score,
            "construction_score": self.construction_score,
            "stability_fraction": self.stability_fraction,
            "parameter": self.parameter,
            "relation_kind": self.relation_kind,
            "structural_score": self.structural_score,
            "gates": {
                "structural": self.structural_gate,
                "utility": self.utility_gate,
            },
            "selected_for_injection": self.selected_for_injection,
            "selection_reason": self.selection_reason,
            "support_fraction": self.support_fraction,
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason,
        }

    def dimension_expression(
        self, input_dimensions: Sequence[DimensionVector]
    ) -> str:
        if self.node is not None:
            return self.node.dimension_expression(input_dimensions)
        left_dimension = input_dimensions[self.left_index]
        right_dimension = input_dimensions[self.right_index]
        if self.operator in {"add", "sub"}:
            return (
                dimension_to_string(left_dimension)
                if dimension_equal(left_dimension, right_dimension)
                else "unknown"
            )
        if self.operator == "mul":
            return dimension_to_string(dimension_add(left_dimension, right_dimension))
        return dimension_to_string(dimension_sub(left_dimension, right_dimension))


@dataclass(frozen=True)
class DecompositionProposal:
    """A diagnostic additive or multiplicative variable partition."""

    kind: Literal["additive", "multiplicative"]
    left_indices: tuple[int, ...]
    right_indices: tuple[int, ...]
    score: float
    support_fraction: float
    left_relevance: float
    right_relevance: float
    accepted: bool
    rejection_reason: str | None = None

    def to_record(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class _ProjectedSurrogate:
    model: Pipeline
    columns: tuple[int, ...]

    def predict(self, X):
        return self.model.predict(np.asarray(X)[:, self.columns])


class SurrogateFeatureEngineer:
    """Discover low-dimensional structure from a supervised data set."""

    def __init__(
        self,
        config: SurrogateEngineConfig | None = None,
        *,
        random_state: int | np.random.RandomState | None = None,
        complexity_spec: FeatureComplexitySpec | None = None,
        dimension_spec: FeatureDimensionSpec | None = None,
        exponent_policy: ExponentPolicy | None = None,
    ) -> None:
        self.config = config or SurrogateEngineConfig()
        self.random_state = random_state
        self.complexity_spec = complexity_spec
        self.dimension_spec = dimension_spec
        self.exponent_policy = exponent_policy
        self.report_: dict[str, Any]
        self.parameter_search_report_: list[dict[str, Any]] = []
        self.composition_search_layers_: list[dict[str, Any]] = []

    def _node_complexity(self, node: FeatureNode) -> float:
        if not hasattr(self, "complexity_spec_"):
            raise RuntimeError("complexity specification is not initialized")
        return node.ast_complexity(self.complexity_spec_)

    def _dimension_check(self, node: FeatureNode) -> tuple[bool, str | None]:
        if not allows_feature_node(node, self.exponent_policy):
            return False, "exponent_policy"
        if not hasattr(self, "dimension_spec_") or self.dimension_spec_ is None:
            return True, None
        valid, _, reason = self.dimension_spec_.validate(node)
        return valid, reason

    def _candidate_budgets(self) -> dict[str, int]:
        """Share the total proposal budget across enabled candidate families."""

        config = self.config
        capacities = {
            "pairwise": (
                config.max_candidate_pairs
                + (config.max_parameterized_candidates if config.enable_parameterized_symmetry else 0)
            ) if config.enable_pairwise_symmetry else 0,
            "structural": config.max_structural_candidates if config.enable_structural_basis else 0,
            "composition": config.max_composition_candidates if (
                config.enable_recursive_composition
                or config.enable_unary_composition
                or config.enable_power_composition
            ) else 0,
        }
        total = sum(capacities.values())
        if total <= config.max_total_candidates:
            return capacities
        budgets = {
            family: capacity * config.max_total_candidates // total
            for family, capacity in capacities.items()
        }
        remaining = config.max_total_candidates - sum(budgets.values())
        for family in sorted(
            capacities,
            key=lambda family: -(capacities[family] * config.max_total_candidates % total),
        )[:remaining]:
            budgets[family] += 1
        return budgets

    @staticmethod
    def _validate_config(config: SurrogateEngineConfig) -> None:
        binary_allowed = {"sub", "add", "mul", "div"}
        composition_allowed = binary_allowed | {
            "normalized_sub",
            "hypot",
            "log_ratio",
            "exp_ratio",
            "sin_ratio",
            "cos_ratio",
        }
        unary_allowed = {
            "square",
            "cube",
            "sqrt_abs",
            "reciprocal",
            "abs",
            "log_abs",
            "exp",
            "sin",
            "cos",
        }
        if config.enable_pairwise_symmetry and not config.candidate_operators:
            raise ValueError("candidate_operators must contain at least one operator")
        if any(op not in binary_allowed for op in config.candidate_operators):
            raise ValueError("candidate_operators contains an unsupported operator")
        if any(op not in composition_allowed for op in config.composition_operators):
            raise ValueError("composition_operators contains an unsupported operator")
        if any(op not in unary_allowed for op in config.candidate_unary_operators):
            raise ValueError("candidate_unary_operators contains an unsupported operator")
        for field_name in (
            "surrogate_min_r2",
            "invariance_min_score",
            "separability_min_score",
            "composition_min_score",
            "composition_min_improvement",
            "high_confidence_composition_score",
            "relevance_min_fraction",
            "invariance_relative_tolerance",
            "surrogate_stability_min_fraction",
            "construction_fraction",
            "validation_fraction",
            "parameter_search_min_score",
            "structural_min_score",
            "gradient_min_score",
        ):
            if not 0.0 <= float(getattr(config, field_name)) <= 1.0:
                raise ValueError(f"{field_name} must be between 0 and 1")
        integer_fields = (
            "n_perturbations",
            "surrogate_ensemble_size",
            "max_candidate_pairs",
            "max_parameterized_candidates",
            "parameter_grid_size",
            "max_composition_candidates",
            "max_separability_partitions",
            "max_subset_size",
            "max_composition_depth",
            "composition_beam_width",
            "max_generated_features",
            "max_total_candidates",
            "max_structural_candidates",
            "max_gradient_pairs",
            "max_iter",
        )
        for field_name in integer_fields:
            value = getattr(config, field_name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{field_name} must be an integer")
            if value < 1:
                raise ValueError(f"{field_name} must be positive")
        if (
            isinstance(config.hidden_layer_sizes, (str, bytes))
            or not isinstance(config.hidden_layer_sizes, Sequence)
            or not config.hidden_layer_sizes
            or any(
                not isinstance(size, int) or isinstance(size, bool) or size < 1
                for size in config.hidden_layer_sizes
            )
        ):
            raise TypeError("hidden_layer_sizes must be a non-empty sequence of positive integers")
        if config.exp_input_limit <= 0:
            raise ValueError("exp_input_limit must be positive")
        if config.gradient_step_fraction <= 0:
            raise ValueError("gradient_step_fraction must be positive")
        if config.complexity_penalty < 0:
            raise ValueError("complexity_penalty must be non-negative")
        if config.construction_fraction + config.validation_fraction >= 1.0:
            raise ValueError(
                "construction_fraction + validation_fraction must be less than 1"
            )
        if not config.perturbation_scales or any(
            scale <= 0 for scale in config.perturbation_scales
        ):
            raise ValueError("perturbation_scales must contain positive values")
        if config.parameter_min <= 0 or config.parameter_max <= config.parameter_min:
            raise ValueError("parameter bounds must satisfy 0 < min < max")
        if config.parameter_identity_tolerance < 0:
            raise ValueError("parameter_identity_tolerance must be non-negative")
        if not 0.0 <= config.parameter_boundary_tolerance < 0.5:
            raise ValueError("parameter_boundary_tolerance must be in [0, 0.5)")
        if config.parameter_min_improvement < 0:
            raise ValueError("parameter_min_improvement must be non-negative")
        if config.max_total_candidates < config.max_generated_features:
            raise ValueError(
                "max_total_candidates must be at least max_generated_features"
            )
        if not config.power_exponents or any(
            not np.isfinite(float(exponent)) or abs(float(exponent)) < 1.0e-12
            for exponent in config.power_exponents
        ):
            raise ValueError("power_exponents must contain finite non-zero values")

    @staticmethod
    def _as_float_matrix(X: Any) -> NDArray[np.float64]:
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional numeric matrix")
        if values.shape[0] < 20:
            raise ValueError(
                "at least 20 samples are required for surrogate feature engineering"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("X must contain only finite values")
        return values

    @staticmethod
    def _as_transform_matrix(X: Any) -> NDArray[np.float64]:
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional numeric matrix")
        if not np.all(np.isfinite(values)):
            raise ValueError("X must contain only finite values")
        return values

    @staticmethod
    def _as_target(y: Any, n_samples: int) -> NDArray[np.float64]:
        values = np.asarray(y, dtype=float).reshape(-1)
        if values.shape[0] != n_samples:
            raise ValueError("X and y have inconsistent numbers of samples")
        if not np.all(np.isfinite(values)):
            raise ValueError("y must contain only finite values")
        return values

    def _make_surrogate(self, seed: int, *, max_iter: int | None = None) -> Pipeline:
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=self.config.hidden_layer_sizes,
                        max_iter=self.config.max_iter if max_iter is None else max_iter,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=30,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def _fit_surrogate(
        self,
        values: NDArray[np.float64],
        target: NDArray[np.float64],
        seed: int,
    ) -> Pipeline:
        """Fit a surrogate, extending the iteration budget on non-convergence.

        Small AFE smoke datasets can legitimately need more Adam iterations than
        the user-facing first-pass budget.  Retry once with a bounded doubled
        budget instead of leaking a ``ConvergenceWarning`` or silently accepting
        an under-trained surrogate.  The retry uses the same seed, so successful
        runs remain deterministic.
        """
        initial_budget = int(self.config.max_iter)
        retry_budget = min(max(initial_budget * 2, initial_budget + 100), 4000)
        budgets = (initial_budget,) if retry_budget <= initial_budget else (
            initial_budget,
            retry_budget,
        )
        try:
            factory_parameters = inspect.signature(self._make_surrogate).parameters
            supports_budget = "max_iter" in factory_parameters or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in factory_parameters.values()
            )
        except (TypeError, ValueError):
            # Some extension callables do not expose an inspectable signature;
            # use the current factory contract in that case.
            supports_budget = True
        for attempt, budget in enumerate(budgets):
            model = (
                self._make_surrogate(seed, max_iter=budget)
                if supports_budget
                else self._make_surrogate(seed)
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(values, target)
            converged = not any(
                isinstance(item.message, ConvergenceWarning) for item in caught
            )
            if converged or attempt == len(budgets) - 1:
                self._last_surrogate_retry_count = attempt
                return model
        raise RuntimeError("surrogate fitting exhausted without returning a model")

    @staticmethod
    def _pair_directions(
        n_features: int,
        operators: Sequence[CandidateOperator],
        max_pairs: int,
        relevance: NDArray[np.float64] | None = None,
    ) -> list[tuple[CandidateOperator, int, int]]:
        pairs: list[tuple[CandidateOperator, int, int]] = []
        index_pairs = list(combinations(range(n_features), 2))
        if relevance is not None:
            index_pairs.sort(
                key=lambda pair: (
                    min(float(relevance[pair[0]]), float(relevance[pair[1]])),
                    float(relevance[pair[0]]) + float(relevance[pair[1]]),
                ),
                reverse=True,
            )
        for i, j in index_pairs:
            for operator in operators:
                pairs.append((operator, i, j))
                if len(pairs) >= max_pairs:
                    return pairs
        return pairs

    @staticmethod
    def _support_bounds(
        X: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        lower = np.min(X, axis=0)
        upper = np.max(X, axis=0)
        span = upper - lower
        margin = np.maximum(span * 0.02, 1e-12)
        return lower - margin, upper + margin

    def _perturb(
        self,
        X: NDArray[np.float64],
        operator: CandidateOperator,
        i: int,
        j: int,
        rng: np.random.RandomState,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        *,
        parameter: float = 1.0,
        perturbation_scale: float = 0.35,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        scales = np.std(X, axis=0)
        scales = np.where(scales > 1e-12, scales, 1.0)
        transformed = X.copy()
        valid = np.ones(X.shape[0], dtype=bool)
        if operator in ("sub", "add"):
            effective_scale = min(scales[i], abs(parameter) * scales[j])
            delta = rng.normal(
                0.0, perturbation_scale * effective_scale, X.shape[0]
            )
            transformed[:, i] += delta
            direction = 1.0 if operator == "sub" else -1.0
            transformed[:, j] += direction * delta / parameter
        else:
            factor = np.exp(rng.normal(0.0, perturbation_scale, X.shape[0]))
            if operator == "mul":
                transformed[:, i] *= factor
                with np.errstate(divide="ignore", invalid="ignore"):
                    transformed[:, j] /= factor ** (1.0 / parameter)
            else:
                transformed[:, i] *= factor
                transformed[:, j] *= factor ** (1.0 / parameter)
        valid &= np.all(transformed >= lower, axis=1)
        valid &= np.all(transformed <= upper, axis=1)
        valid &= np.all(np.isfinite(transformed), axis=1)
        if operator == "div":
            valid &= np.abs(transformed[:, j]) > 1e-12
        return transformed, valid

    def _invariance_score(
        self,
        model: Pipeline,
        X: NDArray[np.float64],
        y_prediction: NDArray[np.float64],
        candidate: PairSymmetryCandidate,
        rng: np.random.RandomState,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
    ) -> tuple[float, float]:
        operator = candidate.operator
        i = candidate.left_index
        j = candidate.right_index
        errors: list[float] = []
        supports: list[float] = []
        prediction_scale = max(float(np.std(y_prediction)), 1e-8)
        for perturbation_scale in self.config.perturbation_scales:
            for _ in range(self.config.n_perturbations):
                transformed, valid = self._perturb(
                    X,
                    operator,
                    i,
                    j,
                    rng,
                    lower,
                    upper,
                    parameter=candidate.parameter,
                    perturbation_scale=perturbation_scale,
                )
                if np.any(valid):
                    prediction = np.asarray(model.predict(transformed[valid]), dtype=float)
                    errors.append(
                        float(np.mean(np.abs(prediction - y_prediction[valid])))
                    )
                supports.append(float(np.mean(valid)))
        if not errors:
            return 0.0, float(np.mean(supports))
        relative_error = float(np.mean(errors)) / prediction_scale
        return max(0.0, min(1.0, 1.0 - relative_error)), float(np.mean(supports))

    @staticmethod
    def _association_score(values: NDArray[np.float64], y: NDArray[np.float64]) -> float:
        if values.size == 0 or float(np.std(values)) <= 1e-12:
            return 0.0
        correlation = float(np.corrcoef(values, y)[0, 1])
        return correlation * correlation if np.isfinite(correlation) else 0.0

    def _node_support(
        self, node: FeatureNode, X: NDArray[np.float64], *, remember=None
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        # Evaluate every subtree separately so an undefined intermediate value
        # cannot be hidden by a later operation (for example, 1 / (x / 0)
        # becoming the finite value 0 after IEEE-754 propagation).
        child_values: list[NDArray[np.float64]] = []
        valid = np.ones(X.shape[0], dtype=bool)
        for child in node.children:
            child_value, child_valid = (self._node_support(child, X) if remember is None else
                                       self._node_support(child, X, remember=remember))
            child_values.append(child_value)
            valid &= child_valid

        values = node.evaluate(X)
        valid &= np.isfinite(values)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if node.operator in {"reciprocal", "log_abs"}:
                valid &= np.abs(child_values[0]) > 1e-12
            if node.operator == "div":
                valid &= np.abs(child_values[1]) > 1e-12
            if node.operator == "normalized_sub":
                denominator = child_values[0] + child_values[1]
                valid &= np.abs(denominator) > 1e-12
            if node.operator in {"log_ratio", "exp_ratio", "sin_ratio", "cos_ratio"}:
                numerator = child_values[0]
                denominator = child_values[1]
                valid &= np.abs(denominator) > 1e-12
                if node.operator == "log_ratio":
                    valid &= np.abs(numerator) > 1e-12
                ratio = numerator / denominator
                if node.operator == "exp_ratio":
                    valid &= np.abs(ratio) <= self.config.exp_input_limit
            if node.operator == "power" and node.value is not None:
                base = child_values[0]
                exponent = float(node.value)
                non_integer = abs(exponent - round(exponent)) > 1e-10
                if non_integer:
                    valid &= base >= 0.0
                if exponent < 0.0:
                    valid &= np.abs(base) > 1e-12
            if node.operator == "exp":
                valid &= np.abs(child_values[0]) <= self.config.exp_input_limit
        if remember is not None:
            remember(node, values, valid)
        return values, valid

    @staticmethod
    def _candidate_name(node: FeatureNode) -> str:
        # Remove only canonical variable tokens (x0, x1, ...).  A global
        # ``replace("x", "")`` corrupts operator names such as ``exp`` and
        # ``exp_ratio`` (for example, ``exp(x0)`` became ``ep_0``).
        cleaned = re.sub(r"x(\d+)", r"\1", node.signature)
        return "afe_" + re.sub(r"[^0-9A-Za-z_]+", "_", cleaned).strip("_")

    @staticmethod
    def _binary_node(
        operator: CandidateOperator, left: FeatureNode, right: FeatureNode
    ) -> FeatureNode:
        """Canonicalize commutative nodes so the beam does not revisit duplicates."""

        if operator in {"add", "mul"} and right.signature < left.signature:
            left, right = right, left
        return FeatureNode(operator, (left, right))

    @staticmethod
    def _composition_node(
        operator: CompositionOperator, left: FeatureNode, right: FeatureNode
    ) -> FeatureNode:
        """Build a canonical node for an extended composition operator."""

        if operator in {"add", "mul", "hypot"} and right.signature < left.signature:
            left, right = right, left
        return FeatureNode(operator, (left, right))

    def _composition_operator_pool(self) -> tuple[CompositionOperator, ...]:
        """Return a de-duplicated, validated recursive-composition grammar."""

        if self.config.composition_operators:
            configured = self.config.composition_operators
        elif tuple(self.config.candidate_operators) == ("sub", "add", "mul", "div"):
            # Keep the historical candidate_operators switch meaningful while
            # enabling the richer grammar for the untouched default configuration.
            configured = (
                *self.config.candidate_operators,
                "normalized_sub",
                "hypot",
                "log_ratio",
                "exp_ratio",
                "sin_ratio",
                "cos_ratio",
            )
        else:
            configured = self.config.candidate_operators
        ordered: list[CompositionOperator] = []
        for operator in configured:
            if operator not in ordered:
                ordered.append(operator)
        return tuple(ordered)

    def _composition_proposal(
        self,
        node: FeatureNode,
        source_nodes: Sequence[FeatureNode],
        construction_X: NDArray[np.float64],
        domain_X: NDArray[np.float64],
        construction_y: NDArray[np.float64],
        validation_X: NDArray[np.float64],
        validation_y: NDArray[np.float64],
        names: Sequence[str],
        feature_kind: Literal["unary_composition", "recursive_composition"],
        reference_nodes: Sequence[FeatureNode] = (),
    ) -> FeatureProposal:
        construction_values, construction_valid = self._node_support(
            node, construction_X
        )
        validation_values, validation_valid = self._node_support(node, validation_X)
        _, domain_valid = self._node_support(node, domain_X)
        support = float(np.mean(domain_valid))
        raw_sources = [FeatureNode.variable(index) for index in node.input_indices]
        input_set = set(node.input_indices)
        comparable_references = [
            reference
            for reference in reference_nodes
            if reference.signature != node.signature
            and set(reference.input_indices).issubset(input_set)
        ]
        construction_source_score = max(
            (
                self._association_score(
                    source.evaluate(construction_X), construction_y
                )
                for source in (
                    *source_nodes,
                    *raw_sources,
                    *comparable_references,
                )
            ),
            default=0.0,
        )
        validation_source_score = max(
            (
                self._association_score(source.evaluate(validation_X), validation_y)
                for source in (
                    *source_nodes,
                    *raw_sources,
                    *comparable_references,
                )
            ),
            default=0.0,
        )
        construction_score = (
            self._association_score(
                construction_values[construction_valid],
                construction_y[construction_valid],
            )
            if np.any(construction_valid)
            else 0.0
        )
        validation_score = (
            self._association_score(
                validation_values[validation_valid], validation_y[validation_valid]
            )
            if np.any(validation_valid)
            else 0.0
        )
        construction_improvement = construction_score - construction_source_score
        validation_improvement = validation_score - validation_source_score
        improvement = min(construction_improvement, validation_improvement)
        simpler_references = (
            *source_nodes,
            *raw_sources,
            *comparable_references,
        )
        redundant_with_simpler = any(
            self._node_complexity(reference) < self._node_complexity(node)
            and self._association_score(
                construction_values[construction_valid],
                reference.evaluate(construction_X)[construction_valid],
            )
            >= 1.0 - 1e-10
            for reference in simpler_references
            if np.any(construction_valid)
        )
        structural_gate = support == 1.0 and not redundant_with_simpler
        utility_gate = (
            construction_score >= self.config.composition_min_score
            and validation_score >= self.config.composition_min_score
            and (
                improvement >= self.config.composition_min_improvement
                or (
                    node.operator
                    in {
                        "power",
                        "normalized_sub",
                        "hypot",
                        "log_ratio",
                        "exp_ratio",
                        "sin_ratio",
                        "cos_ratio",
                    }
                    and min(construction_score, validation_score)
                    >= self.config.high_confidence_composition_score
                )
            )
        )
        structural_archive_gate = (
            feature_kind == "unary_composition"
            and any(
                source.operator
                in {
                    "add",
                    "sub",
                    "mul",
                    "div",
                    "normalized_sub",
                    "hypot",
                    "log_ratio",
                    "exp_ratio",
                    "sin_ratio",
                    "cos_ratio",
                }
                for source in source_nodes
            )
        )
        accepted = structural_gate and (utility_gate or structural_archive_gate)
        reason = None
        dimension_valid, dimension_reason = self._dimension_check(node)
        if not dimension_valid:
            structural_gate = False
            accepted = False
            reason = dimension_reason or "dimension_constraint"
        if not accepted:
            if reason is not None:
                pass
            elif support < 1.0:
                reason = "unsafe_composition_domain"
            elif redundant_with_simpler:
                reason = "redundant_with_simpler_feature"
            elif min(construction_score, validation_score) < (
                self.config.composition_min_score
            ):
                reason = "weak_target_association"
            else:
                reason = "insufficient_composition_gain"
        indices = node.input_indices
        return FeatureProposal(
            operator=node.operator,
            left_index=indices[0],
            right_index=indices[1] if len(indices) > 1 else -1,
            name=self._candidate_name(node),
            expression=node.expression(names),
            invariance_score=0.0,
            relevance_score=construction_score,
            support_fraction=support,
            accepted=accepted,
            rejection_reason=reason,
            feature_kind=feature_kind,
            depth=node.depth,
            complexity=self._node_complexity(node),
            validation_score=validation_score,
            improvement_score=improvement,
            construction_score=construction_score,
            relation_kind=("structural_transform" if structural_archive_gate else None),
            node=node,
            structural_gate=structural_gate,
            utility_gate=utility_gate,
        )

    @staticmethod
    def _fold_nodes(
        operator: Literal["add", "mul"], nodes: Sequence[FeatureNode]
    ) -> FeatureNode:
        """Build a deterministic left-associated n-ary reduction."""

        if len(nodes) < 2:
            raise ValueError("at least two nodes are required for a structural fold")
        result = nodes[0]
        for node in nodes[1:]:
            result = SurrogateFeatureEngineer._binary_node(operator, result, node)
        return result

    def _gradient_structure_evidence(
        self,
        model: Pipeline,
        construction_X: NDArray[np.float64],
        validation_X: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
    ) -> tuple[dict[tuple[str, tuple[int, ...]], float], list[dict[str, Any]]]:
        """Estimate pairwise sum/difference structure with finite differences.

        For a target that depends on ``x_i-x_j``, the partial derivatives are
        approximately opposite; for a target that depends on ``x_i+x_j`` they
        are approximately equal.  This inexpensive probe supplies structural
        evidence even when the raw-coordinate surrogate has not yet learned a
        useful incremental feature gain.  The probe is diagnostic and bounded
        by ``max_gradient_pairs``.
        """

        if not self.config.enable_gradient_probes:
            return {}, []

        def gradients(X: NDArray[np.float64]) -> NDArray[np.float64]:
            X = np.asarray(X, dtype=float)
            result = np.zeros_like(X, dtype=float)
            span = np.maximum(upper - lower, 1.0)
            for index in range(X.shape[1]):
                step = max(1.0e-6, self.config.gradient_step_fraction * span[index])
                plus = np.array(X, copy=True)
                minus = np.array(X, copy=True)
                plus[:, index] = np.minimum(upper[index], plus[:, index] + step)
                minus[:, index] = np.maximum(lower[index], minus[:, index] - step)
                denominator = plus[:, index] - minus[:, index]
                valid = np.abs(denominator) > 1.0e-12
                if np.any(valid):
                    delta = np.asarray(model.predict(plus[valid]), dtype=float) - np.asarray(
                        model.predict(minus[valid]), dtype=float
                    )
                    result[valid, index] = delta / denominator[valid]
            return result

        construction_grad = gradients(construction_X)
        validation_grad = gradients(validation_X)
        evidence: dict[tuple[str, tuple[int, ...]], float] = {}
        records: list[dict[str, Any]] = []
        for pair_count, (left, right) in enumerate(
            combinations(range(construction_X.shape[1]), 2)
        ):
            if pair_count >= self.config.max_gradient_pairs:
                break
            scores: dict[str, float] = {}
            for relation, construction_values, validation_values in (
                ("sum_coordinate", construction_grad[:, left] - construction_grad[:, right],
                 validation_grad[:, left] - validation_grad[:, right]),
                ("difference_coordinate", construction_grad[:, left] + construction_grad[:, right],
                 validation_grad[:, left] + validation_grad[:, right]),
            ):
                scale = max(
                    float(np.mean(np.abs(construction_grad[:, left]))
                          + np.mean(np.abs(construction_grad[:, right]))),
                    1.0e-8,
                )
                validation_scale = max(
                    float(np.mean(np.abs(validation_grad[:, left]))
                          + np.mean(np.abs(validation_grad[:, right]))),
                    1.0e-8,
                )
                error = float(np.mean(np.abs(construction_values)) / scale)
                validation_error = float(np.mean(np.abs(validation_values)) / validation_scale)
                activity = max(
                    float(np.mean(np.abs(construction_grad[:, left]))),
                    float(np.mean(np.abs(construction_grad[:, right]))),
                    float(np.mean(np.abs(validation_grad[:, left]))),
                    float(np.mean(np.abs(validation_grad[:, right]))),
                )
                score = (
                    0.0
                    if activity < 1.0e-8
                    else float(np.clip(1.0 - max(error, validation_error), 0.0, 1.0))
                )
                scores[relation] = score
                if score >= self.config.gradient_min_score:
                    evidence[(relation, (left, right))] = score
            records.append(
                {
                    "indices": (left, right),
                    "sum_coordinate_score": scores["sum_coordinate"],
                    "difference_coordinate_score": scores["difference_coordinate"],
                    "accepted_relation": max(scores, key=scores.get)
                    if max(scores.values()) >= self.config.gradient_min_score
                    else None,
                }
            )
        return evidence, records

    @staticmethod
    def _rotating_subsets(indices, arity):
        """Sweep each relative offset pattern across columns before the next one."""
        n = len(indices)
        seen = set()
        for offsets in combinations(range(1, n), arity - 1):
            pattern = (0, *offsets)
            if pattern in seen:
                continue
            # Start with disjoint blocks for the initial contiguous pattern.
            for phase in range(arity):
                for start in range(phase, n, arity):
                    positions = tuple(sorted((start + offset) % n for offset in pattern))
                    if positions not in seen:
                        seen.add(positions)
                        yield tuple(indices[pos] for pos in positions)

    def _structural_nodes(
        self,
        indices: Sequence[int],
        *, balance_subsets: bool = False,
    ) -> Iterator[tuple[FeatureNode, str, str]]:
        """Interleave unary, pair and k-way bases without materializing them."""

        def unary_nodes() -> Iterator[tuple[FeatureNode, str, str]]:
            if not self.config.enable_structural_unary_basis:
                return
            for operator in self.config.candidate_unary_operators:
                relation = {
                    "square": "polynomial_square",
                    "cube": "polynomial_cube",
                }.get(operator, f"output_transform_{operator}")
                for index in indices:
                    yield (
                        FeatureNode(operator, (FeatureNode.variable(index),)),
                        relation,
                        "structural_invariant",
                    )

        def subset_nodes(arity: int) -> Iterator[tuple[FeatureNode, str, str]]:
            subsets = self._rotating_subsets(indices, arity) if balance_subsets else combinations(indices, arity)
            for subset in subsets:
                variables = [FeatureNode.variable(index) for index in sorted(subset)]
                yield self._fold_nodes("add", variables), "symmetric_sum", "structural_invariant"
                squares = [FeatureNode("square", (variable,)) for variable in variables]
                yield self._fold_nodes("add", squares), "radial_square", "structural_invariant"
                if arity == 2:
                    yield FeatureNode("mul", tuple(variables)), "symmetric_product", "structural_invariant"
                    if self.config.enable_anti_invariance:
                        yield FeatureNode("sub", tuple(variables)), "antisymmetric_difference", "structural_anti_invariant"
                    if self.config.enable_dimensionless_basis:
                        for pair in (variables, variables[::-1]):
                            yield FeatureNode("div", tuple(pair)), "dimensionless_ratio", "structural_invariant"
                if self.config.enable_elementary_symmetric_basis and arity >= 3:
                    products = [
                        FeatureNode("mul", (variables[left], variables[right]))
                        for left, right in combinations(range(arity), 2)
                    ]
                    yield self._fold_nodes("add", products), "elementary_symmetric_e2", "structural_invariant"
                    yield self._fold_nodes("mul", variables), "elementary_symmetric_product", "structural_invariant"
                if self.config.enable_permutation_basis and arity == 3:
                    differences = [
                        FeatureNode("sub", (variables[left], variables[right]))
                        for left, right in ((0, 1), (0, 2), (1, 2))
                    ]
                    yield self._fold_nodes("mul", differences), "alternating_vandermonde", "structural_anti_invariant"

        max_arity = min(max(2, self.config.max_subset_size), len(indices))
        streams = [unary_nodes()] + [
            subset_nodes(arity) for arity in range(2, max_arity + 1)
        ]
        while streams:
            remaining = []
            for stream in streams:
                candidate = next(stream, None)
                if candidate is not None:
                    yield candidate
                    remaining.append(stream)
            streams = remaining

    def _structural_basis_candidates(
        self,
        construction_X: NDArray[np.float64],
        domain_X: NDArray[np.float64],
        construction_y: NDArray[np.float64],
        validation_X: NDArray[np.float64],
        validation_y: NDArray[np.float64],
        names: Sequence[str],
        gradient_evidence: Mapping[tuple[str, tuple[int, ...]], float] | None = None,
        *,
        candidate_budget: int | None = None,
        relevance: NDArray[np.float64] | None = None,
        pair_context: tuple[dict[str, tuple[NDArray, NDArray]], NDArray, NDArray] | None = None,
    ) -> list[FeatureProposal]:
        """Generate low-arity invariant and anti-invariant coordinates.

        These are deliberately deterministic structural hypotheses.  They are
        scored against the target for ranking, but acceptance does not require
        an incremental gain over raw variables: recursive AFE can make an
        intermediate useful only after fitting an outer function.
        """

        if not self.config.enable_structural_basis:
            return []
        indices = sorted(
            range(construction_X.shape[1]),
            key=lambda index: (-float(relevance[index]) if relevance is not None else 0.0, index),
        )
        gradient_evidence = gradient_evidence or {}
        budget = self.config.max_structural_candidates
        if candidate_budget is not None:
            budget = min(budget, candidate_budget)
        proposals: list[FeatureProposal] = []
        seen: set[str] = set()
        for node, relation_kind, feature_kind in islice(self._structural_nodes(indices), budget):
            if node.signature in seen:
                continue
            seen.add(node.signature)
            gradient_relation = {
                "symmetric_sum": "sum_coordinate",
                "antisymmetric_difference": "difference_coordinate",
            }.get(relation_kind)
            gradient_score = gradient_evidence.get(
                (gradient_relation, node.input_indices), 0.0
            ) if gradient_relation and len(node.input_indices) == 2 else 0.0
            cached = pair_context[0].pop(node.signature, None) if pair_context is not None else None
            if cached is None:
                construction_values, construction_valid = self._node_support(node, construction_X)
                validation_values, validation_valid = self._node_support(node, validation_X)
                _, domain_valid = self._node_support(node, domain_X)
            else:
                domain_values, domain_valid = cached
                _, construction_rows, validation_rows = pair_context
                construction_values = domain_values[construction_rows]
                construction_valid = domain_valid[construction_rows]
                validation_values = domain_values[validation_rows]
                validation_valid = domain_valid[validation_rows]
            support = float(
                min(
                    np.mean(construction_valid),
                    np.mean(validation_valid),
                    np.mean(domain_valid),
                )
            )
            construction_score = (
                self._association_score(
                    construction_values[construction_valid],
                    construction_y[construction_valid],
                )
                if np.any(construction_valid)
                else 0.0
            )
            validation_score = (
                self._association_score(
                    validation_values[validation_valid], validation_y[validation_valid]
                )
                if np.any(validation_valid)
                else 0.0
            )
            structural_score = float(
                max(min(construction_score, validation_score), gradient_score)
            )
            dimension_valid, dimension_reason = self._dimension_check(node)
            # Structural candidates are an auditable archive in their own
            # right.  A correct intermediate such as r² can have little
            # direct target correlation before an outer transform is fitted,
            # so utility gain is recorded separately and is not required for
            # structural acceptance.
            structural_gate = (
                support == 1.0
                and dimension_valid
                and (
                    gradient_score >= self.config.gradient_min_score
                    or relation_kind
                    in {
                        "symmetric_sum",
                        "radial_square",
                        "symmetric_product",
                        "elementary_symmetric_e2",
                        "elementary_symmetric_product",
                        "alternating_vandermonde",
                        "antisymmetric_difference",
                        "dimensionless_ratio",
                        "polynomial_square",
                        "polynomial_cube",
                        "output_transform_abs",
                        "output_transform_log_abs",
                        "output_transform_exp",
                        "output_transform_sin",
                        "output_transform_cos",
                        "output_transform_sqrt_abs",
                        "output_transform_reciprocal",
                    }
                )
            )
            utility_gate = (
                min(construction_score, validation_score) >= self.config.structural_min_score
            )
            accepted = structural_gate
            reason = None
            if not accepted:
                if not dimension_valid:
                    reason = dimension_reason or "dimension_constraint"
                elif support < 1.0:
                    reason = "unsafe_structural_domain"
                else:
                    reason = "weak_structural_evidence"
            indices = node.input_indices
            proposals.append(
                FeatureProposal(
                    operator=node.operator,
                    left_index=indices[0],
                    right_index=indices[1] if len(indices) > 1 else -1,
                    name=self._candidate_name(node),
                    expression=node.expression(names),
                    invariance_score=structural_score,
                    relevance_score=structural_score,
                    support_fraction=support,
                    accepted=accepted,
                    rejection_reason=reason,
                    feature_kind=cast(Any, feature_kind),
                    depth=node.depth,
                    complexity=self._node_complexity(node),
                    validation_score=validation_score,
                    improvement_score=0.0,
                    construction_score=construction_score,
                    stability_fraction=1.0 if accepted else 0.0,
                    relation_kind=relation_kind,
                    structural_score=structural_score,
                    structural_gate=structural_gate,
                    utility_gate=utility_gate,
                    node=node,
                )
            )
        return proposals

    @staticmethod
    def _polynomial_key(node):
        """Exact unit-coefficient polynomial expansion with the original input support."""
        def multiply(a, b):
            if len(a)*len(b) > 64:
                return None
            result = {}
            for left, x in a.items():
                for right, y in b.items():
                    if len(left)+len(right) > 16:
                        return None
                    term = tuple(sorted(left+right))
                    result[term] = result.get(term, 0) + x*y
            return {k:v for k,v in result.items() if v}

        def expand(n):
            op = n.operator
            if op == "power" and n.value in (2., 3.):
                op = "square" if n.value == 2. else "cube"
            if op == "variable":
                return {(n.index,): 1}
            if op not in {"add", "sub", "mul", "square", "cube"}:
                return None
            a = expand(n.children[0])
            if a is None:
                return None
            if op in {"square", "cube"}:
                result = multiply(a, a)
                return multiply(result, a) if op == "cube" and result is not None else result
            b = expand(n.children[1])
            if b is None:
                return None
            if op == "mul":
                return multiply(a, b)
            sign = 1 if op == "add" else -1
            for term, value in b.items():
                a[term] = a.get(term, 0) + sign*value
                if not a[term]:
                    del a[term]
            return a if len(a) <= 64 else None

        polynomial = expand(node)
        if polynomial is not None:
            return node.input_indices, tuple(sorted(polynomial.items()))
        return None

    def _polynomial_evidence(self, proposal):
        if proposal.support_fraction == 1.:
            if proposal.accepted:
                return "accepted"
            if min(proposal.construction_score, proposal.validation_score) < self.config.composition_min_score:
                return "below_score"
        return None

    def _composition_candidates(
        self,
        X: NDArray[np.float64],
        domain_X: NDArray[np.float64],
        y: NDArray[np.float64],
        validation_X: NDArray[np.float64],
        validation_y: NDArray[np.float64],
        names: Sequence[str],
        pairwise: Sequence[FeatureProposal],
        *,
        candidate_budget: int | None = None,
    ) -> list[FeatureProposal]:
        """Search bounded multi-level feature compositions with a beam frontier."""

        budget = self.config.max_composition_candidates
        if candidate_budget is not None:
            budget = min(budget, candidate_budget)
        proposals: list[FeatureProposal] = []
        raw_nodes = [FeatureNode.variable(i) for i in range(X.shape[1])]
        pairwise_seeds = [
            proposal
            for proposal in pairwise
            if proposal.accepted and proposal.node is not None
            and proposal.feature_kind == "pairwise_symmetry"
        ]
        # Structural-only archive entries are intentionally retained for
        # downstream diagnostics, but feeding every one into the composition
        # beam would spend the bounded grammar on unary transforms of noise.
        # Keep canonical coordinates even without independent target gain:
        # an outer transform can make them useful at a later beam depth.
        structural_seed_relations = {
            "symmetric_sum",
            "radial_square",
            "symmetric_product",
            "elementary_symmetric_e2",
            "elementary_symmetric_product",
            "alternating_vandermonde",
            "antisymmetric_difference",
            "dimensionless_ratio",
        }
        structural_seeds = [
            proposal
            for proposal in pairwise
            if proposal.accepted
            and proposal.node is not None
            and proposal.feature_kind
            in {"structural_invariant", "structural_anti_invariant"}
            and proposal.relation_kind in structural_seed_relations
        ]
        relation_priority = {
            "symmetric_sum": 0,
            "antisymmetric_difference": 1,
            "radial_square": 2,
            "dimensionless_ratio": 3,
            "symmetric_product": 4,
            "elementary_symmetric_e2": 5,
            "elementary_symmetric_product": 6,
            "alternating_vandermonde": 7,
        }
        structural_seeds.sort(
            key=lambda proposal: (
                relation_priority.get(proposal.relation_kind or "", 99),
                len(proposal.input_indices),
                -int(proposal.utility_gate),
                -self._selection_score(proposal),
                proposal.name,
            )
        )
        pairwise_seeds.sort(key=self._selection_score, reverse=True)
        reduced_proposals = []
        seen_seed_signatures: set[str] = set()
        for proposal in (*structural_seeds, *pairwise_seeds):
            assert proposal.node is not None
            if proposal.node.signature in seen_seed_signatures:
                continue
            seen_seed_signatures.add(proposal.node.signature)
            reduced_proposals.append(proposal)
            if len(reduced_proposals) >= max(self.config.composition_beam_width, 16):
                break
        reduced_nodes = [
            proposal.node for proposal in reduced_proposals if proposal.node is not None
        ]
        typed_reduced = cast(list[FeatureNode], reduced_nodes)
        # Reduced symmetry variables carry stronger structural evidence than
        # untouched columns.  Put them first so the bounded candidate budget
        # reaches compositions such as (x1+x2)*(x3-x4) before spending all
        # slots on raw/raw combinations.
        base_nodes = typed_reduced + raw_nodes
        seen: set[str] = {node.signature for node in base_nodes}
        seen.update(
            proposal.node.signature
            for proposal in pairwise
            if proposal.node is not None
        )
        frontier = base_nodes
        reference_nodes = list(base_nodes)
        composition_operators = self._composition_operator_pool()
        self.composition_search_layers_: list[dict[str, Any]] = []
        layer_proposals: list[FeatureProposal] = []

        for layer in range(1, self.config.max_composition_depth + 1):
            if not frontier or len(proposals) >= budget:
                break
            layer_proposals.clear()
            layer_limit = min(
                budget - len(proposals),
                max(1, int(np.ceil(budget / self.config.max_composition_depth))),
            )

            unary_limit = (layer_limit // 3 if self.config.enable_unary_composition
                           or self.config.enable_power_composition else 0)
            binary_limit = layer_limit - unary_limit
            closure_slots = 0
            skipped_unary = skipped_binary = weighted_slots = score_duplicates = transfer_duplicates = 0
            fund_weighted = (hasattr(self, "_assembly_context") and self.config.enable_parameterized_symmetry
                             and {"add", "mul"}.issubset(composition_operators))
            sliced_allowance = 0
            if (layer == self.config.max_composition_depth and layer >= 2 and hasattr(self, "_assembly_context")
                    and self.config.enable_recursive_composition and self.config.enable_parameterized_symmetry
                    and {"add", "mul"}.issubset(composition_operators) and binary_limit >= 80):
                sliced_allowance = min(64, binary_limit - 32)
            if (layer == self.config.max_composition_depth and hasattr(self, "_assembly_context")
                    and self.config.enable_recursive_composition and self.config.enable_unary_composition
                    and self.config.candidate_unary_operators):
                closure_slots = min(40, unary_limit)

            final_layer = layer == self.config.max_composition_depth
            proven = {}
            duplicates = {"accepted": 0, "below_score": 0}
            def remember(proposal, key):
                if key is not None and proven.get(key) != "accepted":
                    evidence = self._polynomial_evidence(proposal)
                    if evidence is not None:
                        proven[key] = evidence

            if final_layer:
                for prior in proposals:
                    remember(prior, self._polynomial_key(prior.node))

            def add_candidate(
                node: FeatureNode,
                sources: Sequence[FeatureNode],
                feature_kind: Literal[
                    "unary_composition", "recursive_composition"
                ],
            ) -> bool:
                nonlocal skipped_unary, skipped_binary, weighted_slots, score_duplicates, transfer_duplicates
                if node.depth > self.config.max_composition_depth:
                    return False
                if node.signature in seen:
                    return False
                binary = feature_kind == "recursive_composition"
                candidate_limit = binary_limit - sliced_allowance if binary else layer_limit - closure_slots - skipped_binary
                pending_transfer = skipped_binary < sliced_allowance if binary else skipped_unary < closure_slots
                occupied = len(layer_proposals) + weighted_slots
                if occupied >= candidate_limit and not pending_transfer:
                    return True
                key = self._polynomial_key(node) if final_layer else None
                evidence = proven.get(key)
                if evidence == "accepted" or (evidence == "below_score" and node.operator in {"add", "sub", "mul"}):
                    duplicates[evidence] += 1
                    if occupied < candidate_limit:
                        score_duplicates += 1
                        if fund_weighted and weighted_slots < 16:
                            weighted_slots += 1
                    else:
                        transfer_duplicates += 1
                    seen.add(node.signature)
                    return False
                if occupied >= candidate_limit:
                    if feature_kind == "recursive_composition" and skipped_binary < sliced_allowance:
                        seen.add(node.signature)
                        skipped_binary += 1
                        return skipped_binary == sliced_allowance
                    if feature_kind == "unary_composition" and skipped_unary < closure_slots:
                        # Count only requests that the original layer would actually score.
                        seen.add(node.signature)
                        skipped_unary += 1
                        return skipped_unary == closure_slots
                    return True
                seen.add(node.signature)
                layer_proposals.append(
                    self._composition_proposal(
                        node,
                        sources,
                        X,
                        domain_X,
                        y,
                        validation_X,
                        validation_y,
                        names,
                        feature_kind,
                        reference_nodes,
                    )
                )
                if final_layer:
                    remember(layer_proposals[-1], key)
                return False

            # Reserve the first part of each layer for binary composition.  A
            # unary-first loop can exhaust the bounded beam on transforms of a
            # single coordinate before it ever tries the structural product
            # or sum that defines the target.
            budget_reached = False
            if self.config.enable_recursive_composition:
                # Try pairings among the canonical structural seeds before the
                # broad beam.  This is the small, high-value portion of the
                # grammar that turns two discovered coordinates such as
                # ``x0+x1`` and ``x2-x3`` into their outer composition.
                priority_binary_operators = tuple(
                    operator
                    for operator in ("add", "mul")
                    if operator in composition_operators
                )
                for seed_index, left in enumerate(typed_reduced):
                    for right in typed_reduced[seed_index + 1 :]:
                        for binary_operator in priority_binary_operators:
                            budget_reached = add_candidate(
                                self._composition_node(
                                    binary_operator,
                                    left,
                                    right,
                                ),
                                (left, right),
                                "recursive_composition",
                            )
                            if budget_reached:
                                break
                        if budget_reached:
                            break
                    if budget_reached:
                        break

                # Always probe raw pairs for explicitly configured operators;
                # this keeps a narrow grammar such as only ``normalized_sub``
                # useful even when the structural archive is enabled.
                if not budget_reached:
                    for left_index, left in enumerate(raw_nodes):
                        for right in raw_nodes[left_index + 1 :]:
                            for binary_operator in composition_operators:
                                orientations = [(left, right)]
                                if binary_operator in {
                                    "sub",
                                    "div",
                                    "log_ratio",
                                    "exp_ratio",
                                    "sin_ratio",
                                    "cos_ratio",
                                }:
                                    orientations.append((right, left))
                                for oriented_left, oriented_right in orientations:
                                    budget_reached = add_candidate(
                                        self._composition_node(
                                            binary_operator,
                                            oriented_left,
                                            oriented_right,
                                        ),
                                        (oriented_left, oriented_right),
                                        "recursive_composition",
                                    )
                                    if budget_reached:
                                        break
                                if budget_reached:
                                    break
                            if budget_reached:
                                break
                        if budget_reached:
                            break

            if self.config.enable_recursive_composition and not budget_reached:
                right_pool = base_nodes if layer > 1 else frontier
                for left in frontier:
                    for right in right_pool:
                        if left.signature == right.signature:
                            continue
                        for binary_operator in composition_operators:
                            orientations = [(left, right)]
                            if binary_operator in {
                                "sub",
                                "div",
                                "log_ratio",
                                "exp_ratio",
                                "sin_ratio",
                                "cos_ratio",
                            }:
                                orientations.append((right, left))
                            for oriented_left, oriented_right in orientations:
                                budget_reached = add_candidate(
                                    self._composition_node(
                                        binary_operator,
                                        oriented_left,
                                        oriented_right,
                                    ),
                                    (oriented_left, oriented_right),
                                    "recursive_composition",
                                )
                                if budget_reached:
                                    break
                            if budget_reached:
                                break
                        if budget_reached:
                            break
                    if budget_reached:
                        break

            # ``budget_reached`` here means the reserved recursive slice was
            # filled, not that the whole layer is full.  Continue with unary
            # transforms in the remaining slice.
            budget_reached = False
            if self.config.enable_unary_composition and not budget_reached:
                for source in frontier:
                    for unary_operator in self.config.candidate_unary_operators:
                        budget_reached = add_candidate(
                            FeatureNode(unary_operator, (source,)),
                            (source,),
                            "unary_composition",
                        )
                        if budget_reached:
                            break
                    if budget_reached:
                        break

            if self.config.enable_power_composition and not budget_reached:
                for source in frontier:
                    for exponent in self.config.power_exponents:
                        budget_reached = add_candidate(
                            FeatureNode.power(source, float(exponent)),
                            (source,),
                            "unary_composition",
                        )
                        if budget_reached:
                            break
                    if budget_reached:
                        break

            if weighted_slots:
                self._assembly_context["weighted_slots"] = weighted_slots
            if skipped_binary:
                self._assembly_context["sliced_slots"] = skipped_binary
            if closure_slots:
                self._assembly_context["closure_slots"] = skipped_unary
            proposals.extend(layer_proposals)
            ranked = sorted(
                (
                    proposal
                    for proposal in layer_proposals
                    if proposal.support_fraction == 1.0 and proposal.node is not None
                ),
                key=lambda proposal: (
                    proposal.construction_score
                    - self.config.complexity_penalty * proposal.complexity,
                    -proposal.complexity,
                ),
                reverse=True,
            )[: self.config.composition_beam_width]
            frontier = cast(
                list[FeatureNode],
                [proposal.node for proposal in ranked if proposal.node is not None],
            )
            reference_nodes.extend(frontier)
            self.composition_search_layers_.append(
                {
                    "layer": layer,
                    "binary_limit": binary_limit, "sliced_reserved": skipped_binary,
                    "polynomial_duplicates": duplicates, "score_duplicates": score_duplicates,
                    "transfer_duplicates": transfer_duplicates, "weighted_reserved": weighted_slots,
                    "binary_count": sum(p.feature_kind == "recursive_composition" for p in layer_proposals),
                    "closure_allowance": closure_slots,
                    "closure_reserved": skipped_unary,
                    "generated_count": len(layer_proposals),
                    "frontier_count": len(frontier),
                    "accepted_count": sum(
                        proposal.accepted for proposal in layer_proposals
                    ),
                    "frontier": [
                        {
                            "expression": proposal.expression,
                            "score": proposal.construction_score,
                            "depth": proposal.depth,
                            "complexity": proposal.complexity,
                        }
                        for proposal in ranked
                    ],
                }
            )
        return proposals

    def _partitions(self, n_features: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        all_indices = tuple(range(n_features))
        partitions: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        max_size = min(self.config.max_subset_size, n_features // 2)
        for subset_size in range(1, max_size + 1):
            for left in combinations(all_indices, subset_size):
                right = tuple(index for index in all_indices if index not in left)
                if not right or left > right:
                    continue
                partitions.append((left, right))
                if len(partitions) >= self.config.max_separability_partitions:
                    return partitions
        return partitions

    def _separability_candidates(
        self,
        model: Pipeline,
        X: NDArray[np.float64],
        importance: NDArray[np.float64],
        rng: np.random.RandomState,
    ) -> list[DecompositionProposal]:
        if not self.config.enable_separability or X.shape[1] < 2:
            return []
        proposals: list[DecompositionProposal] = []
        prediction = np.asarray(model.predict(X), dtype=float)
        scale = max(float(np.std(prediction)), 1e-8)
        permutation = rng.permutation(X.shape[0])
        paired = X[permutation]
        paired_prediction = np.asarray(model.predict(paired), dtype=float)
        for left, right in self._partitions(X.shape[1]):
            mixed_left = paired.copy()
            mixed_left[:, left] = X[:, left]
            mixed_right = X.copy()
            mixed_right[:, left] = paired[:, left]
            pred_left = np.asarray(model.predict(mixed_left), dtype=float)
            pred_right = np.asarray(model.predict(mixed_right), dtype=float)
            finite = (
                np.isfinite(prediction)
                & np.isfinite(paired_prediction)
                & np.isfinite(pred_left)
                & np.isfinite(pred_right)
            )
            support = float(np.mean(finite))
            additive_score = multiplicative_score = 0.0
            if np.any(finite):
                additive_delta = (
                    prediction[finite]
                    + paired_prediction[finite]
                    - pred_left[finite]
                    - pred_right[finite]
                )
                additive_score = float(
                    np.clip(1.0 - float(np.mean(np.abs(additive_delta))) / scale, 0.0, 1.0)
                )
                multiplicative_delta = (
                    prediction[finite] * paired_prediction[finite]
                    - pred_left[finite] * pred_right[finite]
                )
                product_scale = max(
                    float(
                        np.mean(
                            np.abs(prediction[finite] * paired_prediction[finite])
                            + np.abs(pred_left[finite] * pred_right[finite])
                        )
                    ),
                    scale * scale,
                    1e-8,
                )
                multiplicative_score = float(
                    np.clip(
                        1.0
                        - float(np.mean(np.abs(multiplicative_delta))) / product_scale,
                        0.0,
                        1.0,
                    )
                )
            left_relevance = float(np.sum(importance[list(left)]))
            right_relevance = float(np.sum(importance[list(right)]))
            for kind, score in (
                ("additive", additive_score),
                ("multiplicative", multiplicative_score),
            ):
                accepted = (
                    support == 1.0
                    and score >= self.config.separability_min_score
                    and left_relevance >= self.config.relevance_min_fraction
                    and right_relevance >= self.config.relevance_min_fraction
                )
                reason = None
                if not accepted:
                    if support < 1.0:
                        reason = "non_finite_surrogate_prediction"
                    elif min(left_relevance, right_relevance) < self.config.relevance_min_fraction:
                        reason = "irrelevant_partition"
                    else:
                        reason = "weak_separability"
                proposals.append(
                    DecompositionProposal(
                        kind=cast(Any, kind),
                        left_indices=left,
                        right_indices=right,
                        score=score,
                        support_fraction=support,
                        left_relevance=left_relevance,
                        right_relevance=right_relevance,
                        accepted=accepted,
                        rejection_reason=reason,
                    )
                )
        return proposals

    @staticmethod
    def _pair_node(candidate: PairSymmetryCandidate) -> FeatureNode:
        left = FeatureNode.variable(candidate.left_index)
        right = FeatureNode.variable(candidate.right_index)
        if not candidate.parameterized:
            return FeatureNode(candidate.operator, (left, right))
        if candidate.operator in {"add", "sub"}:
            transformed_right = FeatureNode(
                "mul", (FeatureNode.constant(candidate.parameter), right)
            )
        else:
            transformed_right = FeatureNode.power(right, candidate.parameter)
        return FeatureNode(candidate.operator, (left, transformed_right))

    @staticmethod
    def _parameter_name(value: float) -> str:
        text = f"{value:.6g}".replace("-", "m").replace(".", "p")
        return text.replace("+", "")

    def _ensemble_invariance(
        self,
        models: Sequence[Pipeline],
        X: NDArray[np.float64],
        predictions: Sequence[NDArray[np.float64]],
        candidate: PairSymmetryCandidate,
        seed: int,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
    ) -> tuple[float, float, list[float]]:
        scores: list[float] = []
        supports: list[float] = []
        for model_index, (model, prediction) in enumerate(zip(models, predictions)):
            model_rng = np.random.RandomState(seed + 104729 * model_index)
            score, support = self._invariance_score(
                model,
                X,
                prediction,
                candidate,
                model_rng,
                lower,
                upper,
            )
            scores.append(score)
            supports.append(support)
        return float(np.mean(scores)), float(np.mean(supports)), scores

    def _optimized_parameter(
        self,
        models: Sequence[Pipeline],
        X: NDArray[np.float64],
        predictions: Sequence[NDArray[np.float64]],
        operator: CandidateOperator,
        i: int,
        j: int,
        seed: int,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
    ) -> tuple[float, float]:
        """Optimize one positive coefficient using construction data only."""

        def objective(log_parameter: float) -> float:
            parameter = float(np.exp(log_parameter))
            candidate = PairSymmetryCandidate(
                operator, i, j, parameter=parameter, parameterized=True
            )
            score, _, _ = self._ensemble_invariance(
                models, X, predictions, candidate, seed, lower, upper
            )
            return -score

        return self._search_positive_parameter(objective)

    def _search_positive_parameter(self, objective):
        log_grid = np.linspace(
            np.log(self.config.parameter_min),
            np.log(self.config.parameter_max),
            self.config.parameter_grid_size,
        )

        grid_scores = np.asarray([-objective(value) for value in log_grid], dtype=float)
        best_index = int(np.argmax(grid_scores))
        best_log_parameter = float(log_grid[best_index])
        best_score = float(grid_scores[best_index])
        if 0 < best_index < len(log_grid) - 1:
            result = minimize_scalar(
                objective,
                bounds=(float(log_grid[best_index - 1]), float(log_grid[best_index + 1])),
                method="bounded",
                options={"maxiter": 12, "xatol": 1e-3},
            )
            if result.success and -float(result.fun) > best_score:
                best_log_parameter = float(result.x)
                best_score = -float(result.fun)
        return float(np.exp(best_log_parameter)), best_score

    def _observed_weighted_pairs(self, X, y, train, build, verify, names, sources,
                                 pairwise, slots, budget):
        """Fit a cubic response to a standardized two-column projection."""
        report = {"readout_budget": budget, "readouts": 0, "slots": slots, "pairs": []}
        if (slots <= 0 or not self.config.enable_parameterized_symmetry
                or (self.dimension_spec_ and self.dimension_spec_.policy != "ignore")):
            return [], report
        max_search = self.config.parameter_grid_size + 12
        scales = np.std(X[train], axis=0)
        existing = {p.node.signature for p in pairwise if p.node is not None}
        ranked = sorted(
            (p for p in sources if p.accepted and p.operator in {"add", "sub"}
             and p.operator in self.config.candidate_operators and len(p.input_indices) == 2
             and p.node is not None and all(n.operator == "variable" for n in p.node.children)
             and min(scales[list(p.input_indices)]) > 0),
            key=lambda p: (-p.construction_score, p.complexity, p.name),
        )
        if not ranked or budget < X.shape[1] + 1 + max_search:
            return [], report
        splits = (build, verify)

        def fit(column):
            # Center and scale the polynomial basis using training rows only.
            sample = column[train]
            width = np.std(sample)
            z = (column - np.mean(sample)) / (width or 1.0)
            basis = np.polynomial.polynomial.polyvander(z, 3)
            coeff = np.linalg.lstsq(basis[train], y[train], rcond=None)[0]
            report["readouts"] += 1
            return basis @ coeff

        def held(pred):
            return np.array([r2_score(y[idx], pred[idx]) for idx in splits])

        raw = np.max([held(fit(col)) for col in X.T], axis=0)
        report["raw_holdout_r2"] = raw.tolist()
        proposals = []
        for source in ranked[:min(2, slots)]:
            if report["readouts"] + max_search + 1 > budget:
                break
            i, j = (child.index for child in source.node.children)
            signed = X[:, j] if source.operator == "add" else -X[:, j]
            fixed = held(fit(X[:, i] + signed))
            conversion = scales[i] / scales[j]
            fitted = {}
            def objective(log_parameter):
                q = float(np.exp(log_parameter))
                pred = fit(X[:, i] + q * conversion * signed)
                fitted[q] = pred
                return float(np.mean((y[train] - pred[train]) ** 2))

            q, _ = self._search_positive_parameter(objective)
            coefficient = q * conversion
            candidate = PairSymmetryCandidate(source.operator, i, j, coefficient, True)
            node = self._pair_node(candidate)
            scores = held(fitted[q])
            gain = float(min(scores - np.maximum(fixed, raw)))
            normalized_log = np.log(q / self.config.parameter_min) / np.log(
                self.config.parameter_max / self.config.parameter_min)
            rec = dict(operator=source.operator, inputs=[i, j], coefficient=float(coefficient),
                       standardized_coefficient=q, construction_score=float(scores[0]),
                       validation_score=float(scores[1]), min_gain=gain)
            report["pairs"].append(rec)
            if (node.signature in existing
                    or abs(np.log(coefficient)) <= self.config.parameter_identity_tolerance
                    or min(normalized_log, 1-normalized_log) <= self.config.parameter_boundary_tolerance
                    or gain < max(self.config.parameter_min_improvement, self.config.composition_min_improvement)
                    or min(scores) < self.config.composition_min_score
                    or not self._dimension_check(node)[0]
                    or not np.all(self._node_support(node, X)[1])):
                rec["accepted"] = False
                continue
            rec["accepted"] = True
            existing.add(node.signature)
            proposals.append(replace(
                source, name=self._candidate_name(node), expression=node.expression(names),
                invariance_score=0.0, relevance_score=float(min(scores)), parameter=float(coefficient),
                relation_kind="observed_weighted_pair", depth=node.depth,
                complexity=self._node_complexity(node), construction_score=float(scores[0]),
                validation_score=float(scores[1]), improvement_score=gain,
                structural_score=float(min(scores)), structural_gate=False, utility_gate=True,
                node=node,
            ))
        return proposals, report

    def _observed_weighted_axis(self, X, y, train, build, verify, names, structures,
                                existing, slots, pair_report):
        """Fit at most one multivariate ridge coordinate using the remaining readouts."""
        budget = pair_report["readout_budget"] - pair_report["readouts"]
        report = {"readout_budget": budget, "readouts": 0, "accepted": False}
        raw = pair_report.get("raw_holdout_r2")
        if (slots < 1 or budget < (X.shape[1] if raw is None else 0) + 4
                or not self.config.enable_parameterized_symmetry
                or "add" not in self.config.candidate_operators
                or "mul" not in self.config.candidate_operators
                or (self.dimension_spec_ and self.dimension_spec_.policy != "ignore")):
            return [], report
        source = max((p for p in structures if p.accepted and len(p.input_indices) in (3, 4)),
                     key=lambda p: (p.construction_score, -p.complexity), default=None)
        if source is None:
            return [], report
        indices = source.input_indices
        cols = X[:, indices]
        scale = np.std(cols[train], axis=0)
        if not np.all(scale > 0):
            return [], report
        Z = (cols - np.mean(cols[train], axis=0)) / scale
        T = Z[train]
        target = y[train]
        # The cubic surface's derivatives need no surrogate or finite differences.
        terms = [term for degree in range(1, 4)
                 for term in combinations_with_replacement(range(len(indices)), degree)]
        basis = np.column_stack([np.ones(len(train))] + [np.prod(T[:, term], axis=1) for term in terms])
        beta = np.linalg.lstsq(basis, target, rcond=None)[0]
        report["readouts"] += 1
        gradient = np.zeros_like(T)
        for term, coefficient in zip(terms, beta[1:]):
            for pos, column in enumerate(term):
                factors = term[:pos] + term[pos+1:]
                gradient[:, column] += coefficient * np.prod(T[:, factors], axis=1)
        if not np.any(gradient):
            return [], report
        _, singular, axes = np.linalg.svd(gradient, full_matrices=False)
        direction = axes[0]
        pivot = np.argmax(np.abs(direction))
        direction = direction / direction[pivot]
        report.update(inputs=list(indices), gradient_fraction=float(singular[0]**2 / (singular @ singular)))

        def cubic(column):
            design = np.polynomial.polynomial.polyvander(column, 3)
            report["readouts"] += 1
            return np.linalg.lstsq(design[train], target, rcond=None)[0]

        def held(pred):
            return np.array([r2_score(y[ix], pred[ix]) for ix in (build, verify)])

        def baseline(column):
            center = np.mean(column[train])
            z = (column - center) / (np.std(column[train]) or 1.0)
            return held(np.polynomial.polynomial.polyval(z, cubic(z)))

        if raw is None:
            raw = np.max([baseline(col) for col in X.T], axis=0)
        floor = np.maximum(raw, baseline(source.transform(X)))
        smaller = max((p for p in existing if p.accepted and 1 < len(p.input_indices) < len(indices)
                       and set(p.input_indices).issubset(indices)),
                      key=lambda p: p.construction_score, default=None)
        if smaller is not None:
            floor = np.maximum(floor, baseline(smaller.transform(X)))

        best_loss, winner = np.inf, None
        y_variance = np.var(target) or 1.0
        def objective(w):
            nonlocal best_loss, winner
            if report["readouts"] >= budget:
                raise StopIteration
            z = Z @ w
            beta = cubic(z)
            pred = np.polynomial.polynomial.polyval(z[train], beta)
            residual = pred - target
            loss = float(np.mean(residual**2) / y_variance)
            if loss < best_loss:
                best_loss, winner = loss, (w.copy(), beta)
            slope = beta[1] + 2*beta[2]*z[train] + 3*beta[3]*z[train]**2
            grad = 2 * (T.T @ (residual * slope)) / (len(train) * y_variance)
            return loss, grad

        bounds = [(-self.config.parameter_max, self.config.parameter_max)] * len(indices)
        bounds[pivot] = (1., 1.)
        try:
            minimize(objective, direction, jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 12, "ftol": 1e-13, "gtol": 1e-8})
        except StopIteration:
            pass
        if winner is None:
            return [], report
        w, beta = winner
        scores = held(np.polynomial.polynomial.polyval(Z @ w, beta))
        gain = float(min(scores - floor))
        coefficients = (w / scale) / (w[pivot] / scale[pivot])
        leaves = [FeatureNode.variable(index) for index in indices]
        for k, weight in enumerate(coefficients):
            if k != pivot:
                leaves[k] = FeatureNode("mul", (FeatureNode.constant(float(weight)), leaves[k]))
        while len(leaves) > 1:
            leaves = [FeatureNode("add", tuple(leaves[k:k+2])) if k+1 < len(leaves)
                      else leaves[k] for k in range(0, len(leaves), 2)]
        node = leaves[0]
        report.update(coefficients=coefficients.tolist(), holdout_r2=scores.tolist(), min_gain=gain)
        if (node.depth > self.config.max_composition_depth or not self._dimension_check(node)[0]
                or not np.all(self._node_support(node, X)[1])
                or any(p.node is not None and p.node.signature == node.signature for p in existing)
                or min(scores) < self.config.composition_min_score
                or gain < max(self.config.parameter_min_improvement, self.config.composition_min_improvement)):
            return [], report
        report["accepted"] = True
        return [replace(source, name=self._candidate_name(node), expression=node.expression(names),
                        operator=node.operator, node=node, depth=node.depth, complexity=self._node_complexity(node),
                        relation_kind="observed_weighted_axis", invariance_score=0., structural_gate=False,
                        utility_gate=True, construction_score=float(scores[0]), validation_score=float(scores[1]),
                        structural_score=float(min(scores)), improvement_score=gain)], report

    def _observed_shifted_ratio(self, X, y, train, build, verify, names, existing,
                                slots, budget, raw_scores=None):
        """Train shifted ratios and confirm the construction winner once."""
        report = {"readout_budget": budget, "readouts": 0, "attempted": 0, "accepted": False}
        if (slots < 1 or budget < (X.shape[1] if raw_scores is None else 0) + 4
                or not self.config.enable_recursive_composition
                or not self.config.enable_parameterized_symmetry
                or not {"add", "div"}.issubset(self._composition_operator_pool())
                or not {"add", "div"}.issubset(self.config.candidate_operators)
                or (self.dimension_spec_ and self.dimension_spec_.policy != "ignore")
                or self.config.max_composition_depth < 2):
            return [], report

        def fit(design, target):
            report["readouts"] += 1
            return np.linalg.lstsq(design, target, rcond=None)[0]

        def readout(column, degree=1):
            scale = column[train].std() or 1.
            z = (column-column[train].mean()) / scale
            design = np.polynomial.polynomial.polyvander(z, degree)
            return design @ fit(design[train], y[train])

        def score(idx, pred):
            return float(r2_score(y[idx], pred[idx]))

        raw = sorted((FeatureNode.variable(i) for i in range(X.shape[1])),
                     key=lambda n: -self._association_score(X[train, n.index], y[train]))
        if raw_scores is None:
            predictions = [readout(col, 3) for col in X.T]
            raw_scores = [max(score(ix, pred) for pred in predictions) for ix in (build, verify)]
        shallow = sorted((p for p in existing if p.accepted and p.node is not None
                          and p.node.depth == 1 and len(p.input_indices) == 2
                          and p.support_fraction == 1.0),
                         key=lambda p: (-p.construction_score, p.complexity))
        # Alternate raw pairs with shallow/raw pairs, retaining both directions.
        raw_pairs = ((u, v) for u in raw for v in raw if u != v)
        small = list(dict.fromkeys(p.node for p in shallow))[:3]
        mixed_pairs = (pair for node in small for atom in raw if atom.index not in node.input_indices
                       for pair in ((node, atom), (atom, node)))
        streams = [raw_pairs, mixed_pairs]
        candidates = []
        used = {p.node.signature for p in existing if p.node is not None}
        while streams and report["attempted"] < 12:
            active = []
            for stream in streams:
                pair = next(stream, None)
                if pair is None:
                    continue
                num, den = pair
                if report["readouts"] + 4 > budget or report["attempted"] >= 12:
                    break
                active.append(stream)
                if max(num.depth+1, den.depth+2) > self.config.max_composition_depth:
                    continue
                u, v = num.evaluate(X), den.evaluate(X)
                if not np.isfinite(u).all() or not np.isfinite(v).all():
                    continue
                report["attempted"] += 1
                design = np.column_stack((v[train], u[train], np.ones(len(train)), -y[train]))
                shift = float(fit(design, y[train]*v[train])[3])
                lo, hi = self._support_bounds(v[:, None])
                lo, hi = float(lo[0]), float(hi[0])
                if not (-shift < lo or -shift > hi):
                    continue

                def projection(c):
                    pred = readout(u/(v+c))
                    return float(np.mean((pred[train]-y[train])**2)), pred

                best_mse, pred = projection(shift)
                # One profiled training refinement with the same side of the pole.
                # Exact initial shifts are retained unless training error decreases.
                margin = min(abs(-shift-lo), abs(-shift-hi))
                eps = min(0.25*margin, 0.02*(hi-lo))
                if eps > 0 and report["readouts"] + 7 <= budget:
                    left = projection(shift-eps)[0]
                    right = projection(shift+eps)[0]
                    curvature = left + right - 2*best_mse
                    if curvature > 0:
                        delta = np.clip(0.5*eps*(left-right)/curvature, -eps, eps)
                        improved, refined = projection(shift+delta)
                        if improved < best_mse:
                            shift, pred = float(shift+delta), refined
                node = FeatureNode("div", (num, FeatureNode("add", (den, FeatureNode.constant(shift)))))
                if node.signature in used or not self._dimension_check(node)[0]:
                    continue
                if not self._node_support(node, X)[1].all():
                    continue
                ordinary_ratio_legal = lo > 0 or hi < 0
                needed = 1 + int(ordinary_ratio_legal) + int(num.depth > 0) + int(den.depth > 0)
                if report["readouts"] + needed > budget:
                    continue
                controls = [readout(u*v)]
                if ordinary_ratio_legal:
                    controls.append(readout(u/v))
                for child, values in ((num, u), (den, v)):
                    if child.depth:
                        controls.append(readout(values, 3))
                construction = score(build, pred)
                gain = construction - max(raw_scores[0], *(score(build, p) for p in controls))
                if (construction >= self.config.composition_min_score
                        and gain >= self.config.composition_min_improvement):
                    candidates.append((gain, node, shift, pred, controls, construction))
            streams = active if report["readouts"] + 4 <= budget else []
        if not candidates:
            return [], report
        gain, node, shift, pred, controls, construction = max(candidates, key=lambda row: row[0])
        validation = score(verify, pred)
        improvement = min(gain, validation-max(raw_scores[1], *(score(verify, p) for p in controls)))
        report.update(shift=shift, expression=node.expression(names), construction_r2=construction,
                      validation_r2=validation, min_gain=improvement)
        if validation < self.config.composition_min_score or improvement < self.config.composition_min_improvement:
            return [], report
        report["accepted"] = True
        indices = node.input_indices
        return [FeatureProposal(
            operator="div", left_index=indices[0], right_index=indices[1], name=self._candidate_name(node),
            expression=node.expression(names), invariance_score=0., relevance_score=min(construction, validation),
            support_fraction=1., accepted=True, feature_kind="recursive_composition",
            depth=node.depth, complexity=self._node_complexity(node), validation_score=validation,
            improvement_score=improvement, construction_score=construction, parameter=shift,
            relation_kind="observed_shifted_ratio", utility_gate=True, node=node,
        )], report

    def _pairwise_overlap_indices(self, candidates, relevance, limit, structural_budget):
        """Find the last raw requests covered by the actual structural prefix."""
        width = len(relevance)
        if not limit or not structural_budget:
            return set()
        order = sorted(range(width), key=lambda i: (-float(relevance[i]), i))
        structural = {node.signature for node, _, _ in islice(
            self._structural_nodes(order), min(structural_budget, self.config.max_structural_candidates))}
        removed = set()
        for i in range(len(candidates) - 1, -1, -1):
            node = self._pair_node(PairSymmetryCandidate(*candidates[i]))
            if node.signature in structural:
                removed.add(i)
                if len(removed) == limit:
                    break
        return removed

    def _pairwise_candidates(
        self,
        models: Sequence[Pipeline],
        construction_X: NDArray[np.float64],
        validation_X: NDArray[np.float64],
        domain_X: NDArray[np.float64],
        construction_predictions: Sequence[NDArray[np.float64]],
        validation_predictions: Sequence[NDArray[np.float64]],
        relevance: NDArray[np.float64],
        names: Sequence[str],
        seed: int,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        *,
        candidate_budget: int | None = None,
        structural_budget: int = 0,
        overlap_report: dict | None = None,
        pair_support: dict[str, tuple[NDArray, NDArray]] | None = None,
    ) -> list[FeatureProposal]:
        if not self.config.enable_pairwise_symmetry:
            return []
        self.parameter_search_report_ = []
        proposals: list[FeatureProposal] = []
        budget = self.config.max_candidate_pairs + self.config.max_parameterized_candidates
        if candidate_budget is not None:
            budget = min(budget, candidate_budget)
        if budget == 0:
            return []
        raw_cap = min(self.config.max_candidate_pairs, budget)
        raw_candidates = self._pair_directions(
            construction_X.shape[1],
            self.config.candidate_operators,
            raw_cap,
            relevance,
        )
        indexed = enumerate(raw_candidates)
        if overlap_report is not None:
            width = len(relevance)
            possible = width * (width - 1) // 2 * len(self.config.candidate_operators)
            unsaturated = possible <= raw_cap
            limit = min(24, raw_cap // 6, len(raw_candidates) // 3) if unsaturated else min(40, raw_cap // 6)
            removed = self._pairwise_overlap_indices(raw_candidates, relevance, limit, structural_budget)
            kept = [(i, c) for i, c in indexed if i not in removed]
            # Saturated runs retain V60's compact ordinals. A complete raw grid
            # retains its original perturbation seed even after a neighbor is pruned.
            indexed = kept if unsaturated else enumerate(c for _, c in kept)
            overlap_report.update(raw_cap=raw_cap, before=len(raw_candidates), removed=len(removed),
                                  preserved_seed_indices=unsaturated)
        fixed_evidence: list[
            tuple[PairSymmetryCandidate, float, float, list[float], float]
        ] = []
        for candidate_index, (operator, i, j) in indexed:
            candidate = PairSymmetryCandidate(operator, i, j)
            node = self._pair_node(candidate)
            node_values, node_domain_valid = self._node_support(node, domain_X)
            if pair_support is not None:
                pair_support[node.signature] = node_values, node_domain_valid
            node_domain_support = float(np.mean(node_domain_valid))
            unsafe_division = operator == "div" and np.any(
                np.abs(domain_X[:, j]) <= 1e-12
            )
            unsafe_division = unsafe_division or node_domain_support < 1.0
            if unsafe_division:
                construction_score = validation_score = support = 0.0
                construction_scores: list[float] = []
                validation_scores: list[float] = []
            else:
                candidate_seed = seed + 1009 * candidate_index
                construction_score, construction_support, construction_scores = (
                    self._ensemble_invariance(
                        models,
                        construction_X,
                        construction_predictions,
                        candidate,
                        candidate_seed,
                        lower,
                        upper,
                    )
                )
                validation_score, validation_support, validation_scores = (
                    self._ensemble_invariance(
                        models,
                        validation_X,
                        validation_predictions,
                        candidate,
                        candidate_seed + 17,
                        lower,
                        upper,
                    )
                )
                support = min(
                    construction_support, validation_support, node_domain_support
                )
            pair_relevance = float(min(relevance[i], relevance[j]))
            stability = (
                float(
                    np.mean(
                        [
                            min(construction, validation)
                            >= self.config.invariance_min_score
                            for construction, validation in zip(
                                construction_scores, validation_scores
                            )
                        ]
                    )
                )
                if construction_scores
                else 0.0
            )
            structural_gate = (
                construction_score >= self.config.invariance_min_score
                and validation_score >= self.config.invariance_min_score
                and stability >= self.config.surrogate_stability_min_fraction
                and support >= 0.5
            )
            utility_gate = pair_relevance >= self.config.relevance_min_fraction
            accepted = structural_gate and utility_gate
            reason = None
            if not accepted:
                if unsafe_division:
                    reason = "unsafe_division_domain"
                elif support < 0.5:
                    reason = "insufficient_support"
                elif pair_relevance < self.config.relevance_min_fraction:
                    reason = "low_pair_relevance"
                elif stability < self.config.surrogate_stability_min_fraction:
                    reason = "unstable_across_surrogates"
                else:
                    reason = "weak_invariance"
            dimension_valid, dimension_reason = self._dimension_check(node)
            if not dimension_valid:
                structural_gate = False
                accepted = False
                reason = dimension_reason or "dimension_constraint"
            proposals.append(
                FeatureProposal(
                    operator=operator,
                    left_index=i,
                    right_index=j,
                    name=f"afe_{operator}_{i}_{j}",
                    expression=node.expression(names),
                    invariance_score=min(construction_score, validation_score),
                    relevance_score=pair_relevance,
                    support_fraction=support,
                    accepted=accepted,
                    rejection_reason=reason,
                    feature_kind="pairwise_symmetry",
                    depth=node.depth,
                    complexity=self._node_complexity(node),
                    validation_score=validation_score,
                    improvement_score=min(construction_score, validation_score),
                    construction_score=construction_score,
                    stability_fraction=stability,
                    structural_gate=structural_gate,
                    utility_gate=utility_gate,
                    node=node,
                )
            )
            fixed_evidence.append(
                (
                    candidate,
                    construction_score,
                    pair_relevance,
                    construction_scores,
                    support,
                )
            )

        parameterized_sources = sorted(
            (
                evidence
                for evidence in fixed_evidence
                if self.config.enable_parameterized_symmetry
                and evidence[1] >= self.config.parameter_search_min_score
                and evidence[2] >= self.config.relevance_min_fraction
                and evidence[4] >= 0.5
            ),
            key=lambda evidence: (evidence[2], evidence[1]),
            reverse=True,
        )[: self.config.max_parameterized_candidates]
        for parameter_index, (
            fixed,
            fixed_construction_score,
            pair_relevance,
            _,
            _,
        ) in enumerate(
            parameterized_sources
        ):
            if len(proposals) >= budget:
                break
            parameter_seed = seed + 1_000_003 + 1009 * parameter_index
            parameter, optimized_score = self._optimized_parameter(
                models,
                construction_X,
                construction_predictions,
                fixed.operator,
                fixed.left_index,
                fixed.right_index,
                parameter_seed,
                lower,
                upper,
            )
            search_record: dict[str, Any] = {
                "operator": fixed.operator,
                "input_indices": (fixed.left_index, fixed.right_index),
                "fixed_construction_score": fixed_construction_score,
                "optimized_parameter": parameter,
                "optimized_construction_score": optimized_score,
            }
            if abs(np.log(parameter)) <= self.config.parameter_identity_tolerance:
                search_record["status"] = "identity_parameter"
                self.parameter_search_report_.append(search_record)
                continue
            log_parameter = np.log(parameter)
            log_minimum = np.log(self.config.parameter_min)
            log_maximum = np.log(self.config.parameter_max)
            relative_position = (log_parameter - log_minimum) / (
                log_maximum - log_minimum
            )
            if (
                relative_position <= self.config.parameter_boundary_tolerance
                or relative_position >= 1.0 - self.config.parameter_boundary_tolerance
            ):
                search_record["status"] = "boundary_optimum_rejected"
                self.parameter_search_report_.append(search_record)
                continue
            if optimized_score < (
                fixed_construction_score + self.config.parameter_min_improvement
            ):
                search_record["status"] = "insufficient_parameter_gain"
                self.parameter_search_report_.append(search_record)
                continue
            candidate = replace(
                fixed, parameter=parameter, parameterized=True
            )
            node = self._pair_node(candidate)
            _, node_domain_valid = self._node_support(node, domain_X)
            node_domain_support = float(np.mean(node_domain_valid))
            non_integer_power = abs(parameter - round(parameter)) > 1e-8
            unsafe_power = (
                fixed.operator in {"mul", "div"}
                and non_integer_power
                and np.any(domain_X[:, fixed.right_index] <= 0.0)
            )
            unsafe_division = fixed.operator == "div" and np.any(
                np.abs(domain_X[:, fixed.right_index]) <= 1e-12
            )
            if node_domain_support < 1.0:
                if fixed.operator == "mul":
                    unsafe_power = True
                elif fixed.operator == "div":
                    unsafe_division = True
            if unsafe_power or unsafe_division:
                construction_score = validation_score = support = stability = 0.0
            else:
                construction_score, construction_support, construction_scores = (
                    self._ensemble_invariance(
                        models,
                        construction_X,
                        construction_predictions,
                        candidate,
                        parameter_seed,
                        lower,
                        upper,
                    )
                )
                validation_score, validation_support, validation_scores = (
                    self._ensemble_invariance(
                        models,
                        validation_X,
                        validation_predictions,
                        candidate,
                        parameter_seed + 17,
                        lower,
                        upper,
                    )
                )
                support = min(
                    construction_support, validation_support, node_domain_support
                )
                stability = float(
                    np.mean(
                        [
                            min(construction, validation)
                            >= self.config.invariance_min_score
                            for construction, validation in zip(
                                construction_scores, validation_scores
                            )
                        ]
                    )
                )
            structural_gate = (
                construction_score >= self.config.invariance_min_score
                and validation_score >= self.config.invariance_min_score
                and stability >= self.config.surrogate_stability_min_fraction
                and support >= 0.5
            )
            utility_gate = True
            accepted = structural_gate
            reason = None
            if not accepted:
                if unsafe_power:
                    reason = "unsafe_parameterized_power_domain"
                elif unsafe_division:
                    reason = "unsafe_division_domain"
                elif support < 0.5:
                    reason = "insufficient_support"
                elif stability < self.config.surrogate_stability_min_fraction:
                    reason = "unstable_across_surrogates"
                else:
                    reason = "weak_parameterized_invariance"
            parameter_name = self._parameter_name(parameter)
            dimension_valid, dimension_reason = self._dimension_check(node)
            if not dimension_valid:
                structural_gate = False
                accepted = False
                reason = dimension_reason or "dimension_constraint"
            proposals.append(
                FeatureProposal(
                    operator=f"parameterized_{fixed.operator}",
                    left_index=fixed.left_index,
                    right_index=fixed.right_index,
                    name=(
                        f"afe_{fixed.operator}_{fixed.left_index}_"
                        f"{fixed.right_index}_a_{parameter_name}"
                    ),
                    expression=node.expression(names),
                    invariance_score=min(construction_score, validation_score),
                    relevance_score=pair_relevance,
                    support_fraction=support,
                    accepted=accepted,
                    rejection_reason=reason,
                    feature_kind="pairwise_symmetry",
                    depth=node.depth,
                    complexity=self._node_complexity(node),
                    validation_score=validation_score,
                    improvement_score=min(construction_score, validation_score),
                    construction_score=construction_score,
                    stability_fraction=stability,
                    parameter=parameter,
                    structural_gate=structural_gate,
                    utility_gate=utility_gate,
                    node=node,
                )
            )
            search_record["status"] = "accepted" if accepted else "rejected"
            search_record["validation_score"] = validation_score
            search_record["stability_fraction"] = stability
            search_record["rejection_reason"] = reason
            self.parameter_search_report_.append(search_record)
        best_by_pair: dict[tuple[int, int], float] = {}
        for proposal in proposals:
            if proposal.accepted:
                pair = cast(
                    tuple[int, int],
                    tuple(sorted((proposal.left_index, proposal.right_index))),
                )
                best_by_pair[pair] = max(
                    best_by_pair.get(pair, 0.0), proposal.invariance_score
                )
        return [
            replace(
                proposal,
                accepted=False,
                rejection_reason="dominated_by_stronger_invariance",
            )
            if proposal.accepted
            and proposal.invariance_score
            < best_by_pair[
                cast(
                    tuple[int, int],
                    tuple(sorted((proposal.left_index, proposal.right_index))),
                )
            ]
            - self.config.invariance_relative_tolerance
            else proposal
            for proposal in proposals
        ]

    def _observed_extensions(self, parents, raw_nodes):
        """Interleave outer transforms and combinations with one raw coordinate."""
        def unary():
            operators = ([(op, None) for op in self.config.candidate_unary_operators]
                         if self.config.enable_unary_composition else [])
            if self.config.enable_power_composition:
                operators.extend(("power", value) for value in self.config.power_exponents)
            for step in range(len(operators)):
                for index, parent in enumerate(parents):
                    operator, exponent = operators[(step + index) % len(operators)]
                    orientations = (parent,)
                    # exp(-z) is not an affine replay of exp(z). Nonintegral
                    # powers can additionally change real support under z -> -z.
                    sign_sensitive = operator == "exp" or (
                        operator == "power" and not float(exponent).is_integer()
                    )
                    if parent.operator == "sub" and sign_sensitive:
                        orientations += (FeatureNode("sub", parent.children[::-1]),)
                    for source in orientations:
                        yield (FeatureNode.power(source, exponent) if operator == "power"
                               else FeatureNode(operator, (source,)))

        def binary():
            if not self.config.enable_recursive_composition:
                return
            operators = self._composition_operator_pool()
            # Rotate partners and operators across the frontier so a short
            # budget does not reserve all extensions for the first raw column.
            for level in range(len(raw_nodes) * len(operators)):
                for index, parent in enumerate(parents):
                    atom = raw_nodes[(level + index) % len(raw_nodes)]
                    operator = operators[(level // len(raw_nodes) + index) % len(operators)]
                    yield self._composition_node(operator, parent, atom)
                    if operator not in {"add", "mul", "hypot"}:
                        yield self._composition_node(operator, atom, parent)

        streams = [(unary(), "unary_composition"), (binary(), "recursive_composition")]
        while streams:
            active = []
            for stream, kind in streams:
                node = next(stream, None)
                if node is not None:
                    yield node, "observed_composition", kind
                    active.append((stream, kind))
            streams = active

    @staticmethod
    def _pure_fold_key(node):
        """Identify only a sum or product of distinct unmodified raw columns."""
        if node.operator not in {"add", "mul"}:
            return None
        leaves = set()
        pending = [node]
        while pending:
            part = pending.pop()
            if part.operator == node.operator:
                pending.extend(part.children)
            elif part.operator == "variable" and part.index not in leaves:
                leaves.add(part.index)
            else:
                return None
        return node.operator, tuple(sorted(leaves))

    def _balanced_prefixes(self, inputs, operators, covered):
        families = [op for op in ("add", "mul") if op in operators]
        for turn in range(len(families)):
            for size in range(3, len(inputs) + 1):
                if (size - 1).bit_length() > self.config.max_composition_depth:
                    break
                op = families[(size - 3 + turn) % len(families)]
                prefix = inputs[:size]
                if (op, tuple(sorted(prefix))) in covered:
                    continue
                layer = [FeatureNode.variable(i) for i in prefix]
                while len(layer) > 1:
                    layer = [self._composition_node(op, layer[i], layer[i+1])
                             if i+1 < len(layer) else layer[i] for i in range(0, len(layer), 2)]
                yield layer[0]

    def _prefix_extensions(self, inputs, parents):
        """Wrap or join shallow coordinates that cover the same evidence prefix."""
        by_scope = {}
        raw = [(0., FeatureNode.variable(i)) for i in inputs]
        for score, node in sorted([*raw, *parents], key=lambda row: (row[1].depth, -row[0])):
            if node.depth < self.config.max_composition_depth:
                by_scope.setdefault(frozenset(node.input_indices), []).append(node)
        unary = ([(op, None) for op in self.config.candidate_unary_operators]
                 if self.config.enable_unary_composition else [])
        if self.config.enable_power_composition:
            unary.extend(("power", e) for e in self.config.power_exponents)
        binary = self._composition_operator_pool() if self.config.enable_recursive_composition else ()

        def wraps(scope):
            for step in range(len(unary)):
                for index, parent in enumerate(by_scope.get(scope, ())):
                    op, exponent = unary[(step + index + len(scope)) % len(unary)]
                    node = (FeatureNode.power(parent, exponent) if exponent is not None
                            else FeatureNode(op, (parent,)))
                    yield node, "prefix_unary"

        def joins(scope):
            pairs = []
            for part, lefts in by_scope.items():
                other = scope - part
                if not part < scope or other not in by_scope or min(part) > min(other):
                    continue
                # Shallow representatives preserve room for the outer operator.
                pairs.append((lefts[0], by_scope[other][0]))
            pairs.sort(key=lambda pair: max(p.depth for p in pair))
            for step in range(len(binary)):
                for index, (left, right) in enumerate(pairs):
                    op = binary[(step + index + len(scope)) % len(binary)]
                    yield self._composition_node(op, left, right), "prefix_binary"
                    if op not in {"add", "mul", "hypot"}:
                        yield self._composition_node(op, right, left), "prefix_binary"

        groups = []
        for size in range(2, len(inputs) + 1):
            if (size-1).bit_length() > self.config.max_composition_depth:
                break
            scope = frozenset(inputs[:size])
            streams = [wraps(scope), joins(scope)]
            groups.append(streams if size % 2 else streams[::-1])
        while groups:
            active = []
            for streams in groups:
                while streams:
                    stream = streams.pop(0)
                    item = next(stream, None)
                    if item is not None:
                        yield item
                        streams.append(stream)
                        active.append(streams)
                        break
            groups = active

    def _training_moment_evidence(self, X_train, y_train):
        centered_y = y_train - np.mean(y_train)
        evidence = []
        for column in X_train.T:
            centered = column - np.mean(column)
            evidence.append(max(self._association_score(x, y)
                                for x in (centered, centered**2)
                                for y in (centered_y, centered_y**2)))
        return evidence

    def _moment_extensions(self, parents, X_train, y_train, seen=(), *, covered=(), prefix_limit=0,
                           extend_prefixes=None, allowed_indices=None):
        """Bridge an observed parent to an unused column using training moments."""
        columns = range(X_train.shape[1]) if allowed_indices is None else allowed_indices
        if allowed_indices is None:
            evidence = self._training_moment_evidence(X_train, y_train)
        else:
            evidence = dict(zip(columns, self._training_moment_evidence(X_train[:, columns], y_train)))
        inputs = sorted(columns, key=lambda i: -evidence[i])

        def rank(parent):
            scores = [evidence[i] for i in parent.input_indices]
            return -min(scores), -np.mean(scores), self._node_complexity(parent)

        pool = sorted((p for _, p in parents if 2 <= len(p.input_indices) < len(inputs)), key=rank)
        frontier = [(p, [i for i in inputs if i not in p.input_indices])
                    for p in pool[:self.config.composition_beam_width]]
        operators = self._composition_operator_pool()
        if prefix_limit:
            prefixes = (node for node in self._balanced_prefixes(inputs, operators, covered)
                        if node.signature not in seen)
            for node in islice(prefixes, prefix_limit):
                yield node, "moment_prefix"

        # Give each available arity and associative root one continuation
        # before the regular beam, keeping the original evidence ordering.
        first_round = {}
        for parent in pool:
            op = parent.operator
            group = (op, len(parent.input_indices))
            if op not in ("add", "mul") or op not in operators or group in first_round:
                continue
            for i in inputs:
                if i in parent.input_indices:
                    continue
                node = self._composition_node(op, parent, FeatureNode.variable(i))
                if node.depth <= self.config.max_composition_depth and node.signature not in seen:
                    first_round[group] = node
                    break
        for group in sorted(first_round):
            yield first_round[group], "moment_fold"

        if extend_prefixes is not None:
            yield from extend_prefixes(inputs)

        for step in range(len(operators) * max((len(cols) for _, cols in frontier), default=0)):
            for index, (parent, cols) in enumerate(frontier):
                pos, op_offset = divmod(step, len(operators))
                if pos >= len(cols):
                    continue
                atom = FeatureNode.variable(cols[pos])
                op = operators[(index + op_offset) % len(operators)]
                yield self._composition_node(op, parent, atom), "moment_extension"
                if op not in {"add", "mul", "hypot"}:
                    yield self._composition_node(op, atom, parent), "moment_extension"

    def _observed_structural_candidates(self, values, target, train, construction,
                                        validation, names, budget, composition_budget=0,
                                        *, extension_report=None, subspace_context=None,
                                        allowed_indices=None, reuse_context=None, ordinary_handoff_slots=0,
                                        allow_residual_donor=False, paid_words=None):
        """Test a single-coordinate readout on both existing holdouts."""
        if not budget or (self.dimension_spec_ and self.dimension_spec_.policy != "ignore"):
            return [], 0
        # Reuse one fitted one-dimensional function on both holdouts. Averaging
        # within equal-frequency bins prevents a single training point from
        # defining the local response; tied bin centers are merged by weight.
        holdout = np.concatenate((construction, validation))
        bins = max(2, int(np.sqrt(len(train))))
        edges = np.linspace(0, len(train), min(bins, len(train)) + 1, dtype=int)
        counts = np.diff(edges)

        def readout(column):
            ordered = train[np.argsort(column[train], kind="stable")]
            centers = np.add.reduceat(column[ordered], edges[:-1]) / counts
            knots, inverse = np.unique(centers, return_inverse=True)
            target_sums = np.add.reduceat(target[ordered], edges[:-1])
            totals = np.bincount(inverse, weights=target_sums)
            sizes = np.bincount(inverse, weights=counts)
            return np.interp(column[holdout], knots, totals / sizes)

        def scores(column):
            predicted = readout(column)
            cut = len(construction)
            return np.array([r2_score(target[construction], predicted[:cut]),
                             r2_score(target[validation], predicted[cut:])])

        columns = range(values.shape[1]) if allowed_indices is None else allowed_indices
        proposals = []
        tested = 0
        parents = []
        if reuse_context is None:
            baseline = np.max([scores(column) for column in values.T], axis=0)
            seen = set()
            covered_folds = set()
            cached_parents = {}
        else:
            # Use the full-input baseline and original holdouts; only nomination is restricted.
            readout = reuse_context["readout"]
            baseline = reuse_context["baseline"]
            seen = reuse_context["seen"]
            covered_folds = reuse_context["covered_folds"].copy()
            cached_parents = {p.signature: (score, p) for score, p in reuse_context["parents"]}
        start_count = len(seen)
        new_prefixes = set()
        legal_first_round = []

        support = self._node_support if paid_words is None else partial(
            self._node_support, remember=partial(paid_words.remember, train_only=False))

        def evaluate(node, relation, kind, *, base):
            nonlocal tested
            if not self._dimension_check(node)[0]:
                return
            column, valid = support(node, values)
            if not np.all(valid):
                return
            if base or relation == "moment_prefix":
                key = self._pure_fold_key(node)
                if key is not None:
                    covered_folds.add(key)
                    if relation == "moment_prefix":
                        new_prefixes.add(key)
            tested += 1
            held_scores = scores(column)
            if relation in {"moment_prefix", "moment_fold"} and node.depth < self.config.max_composition_depth:
                legal_first_round.append((float(held_scores[0]), node))
            if base and node.depth < self.config.max_composition_depth:
                parents.append((float(held_scores[0]), node))
            proposal = make_proposal(node, relation, kind, held_scores)
            if proposal is not None:
                proposals.append(proposal)

        def make_proposal(node, relation, kind, held_scores):
            strength = float(np.min(held_scores))
            gain = float(np.min(held_scores - baseline))
            if not (strength >= self.config.composition_min_score
                    and gain >= self.config.composition_min_improvement):
                return
            inputs = node.input_indices
            return FeatureProposal(
                operator=node.operator, left_index=inputs[0],
                right_index=inputs[1] if len(inputs) > 1 else -1,
                name=self._candidate_name(node), expression=node.expression(names),
                invariance_score=0.0, relevance_score=strength, support_fraction=1.0,
                accepted=True, feature_kind=kind, depth=node.depth,
                complexity=self._node_complexity(node), construction_score=float(held_scores[0]),
                validation_score=float(held_scores[1]), improvement_score=gain,
                relation_kind=relation, structural_score=strength, structural_gate=False,
                utility_gate=True, node=node,
            )

        nodes = self._structural_nodes(columns, balance_subsets=True)
        if reuse_context is None:
            nodes = islice(nodes, budget)
        for node, relation, kind in nodes:
            signature = node.signature
            if signature in cached_parents:
                parents.append(cached_parents.pop(signature))
            elif signature not in seen:
                seen.add(signature)
                evaluate(node, relation, kind, base=True)
                if len(seen) - start_count >= budget:
                    break
        structure_attempts = len(seen) - start_count

        if composition_budget:
            width = min(self.config.composition_beam_width, len(parents))
            ranked = sorted(parents, key=lambda entry: -entry[0])
            # Keep a small, score-independent slice of the structural stream.
            # Equally spaced entries span the stream without using validation.
            reserve = width // 4
            frontier = [node for _, node in ranked[:width - reserve]]
            if reserve:
                selected = {node.signature for node in frontier}
                others = [node for _, node in parents if node.signature not in selected]
                indices = np.linspace(0, len(others) - 1, reserve, dtype=int)
                frontier.extend(others[index] for index in indices)
            raw = [FeatureNode.variable(i) for i in columns]
            priority_limit = composition_budget // 8 if self.config.enable_recursive_composition else 0
            def extend_prefixes(inputs):
                # The generator resumes after the original prefix and fold nominations.
                # Only actual, depth-legal unseen candidates advance the shared counter.
                end = charged + (priority_limit - charged) // 2
                if charged >= end:
                    return
                for node, relation in self._prefix_extensions(inputs, [*parents, *legal_first_round]):
                    if self._pure_fold_key(node) in covered_folds:
                        continue
                    yield node, relation
                    if charged >= end:
                        return

            priority_nodes = self._moment_extensions(
                parents, values[train], target[train], seen,
                covered=covered_folds, prefix_limit=priority_limit // 2, extend_prefixes=extend_prefixes,
                allowed_indices=allowed_indices,
            )
            priority = ((node, relation, "unary_composition" if relation == "prefix_unary"
                         else "recursive_composition") for node, relation in priority_nodes)
            ordinary = self._observed_extensions(frontier, raw)
            charged = 0
            folds_attempted = folds_passed = 0
            prefixes_attempted = prefixes_passed = 0
            extra_counts = {"prefix_unary": {"attempted": 0, "passed": 0},
                            "prefix_binary": {"attempted": 0, "passed": 0}}
            for label, stream, ceiling in (("moment", priority, priority_limit),
                                           ("ordinary", ordinary, composition_budget)):
                start = charged
                funded_tail = residual_funded = 0
                handoff = min(4, ordinary_handoff_slots)
                binary_ceiling = min(128, ceiling - start - handoff)
                can_fund_split = (allow_residual_donor and label == "ordinary" and handoff > 0
                                  and binary_ceiling >= self._residual_split_min_budget(values.shape[1], 8))
                before = len(proposals)
                if charged < ceiling:
                    for node, relation, kind in stream:
                        if node.depth > self.config.max_composition_depth or node.signature in seen:
                            continue
                        if new_prefixes and self._pure_fold_key(node) in new_prefixes:
                            continue
                        seen.add(node.signature)
                        previous_count = len(proposals)
                        # Keep the original signature and ordinal, but release the evaluation
                        # only when the ordinary stream actually reaches a reserved tail slot.
                        if label == "ordinary" and charged >= ceiling - handoff:
                            funded_tail += 1
                        elif (can_fund_split and kind == "recursive_composition" and residual_funded < 128
                              and charged >= ceiling - 2*128 - ordinary_handoff_slots):
                            residual_funded += 1
                        else:
                            evaluate(node, relation, kind, base=False)
                        if relation == "moment_fold":
                            folds_attempted += 1
                            folds_passed += len(proposals) - previous_count
                        elif relation == "moment_prefix":
                            prefixes_attempted += 1
                            prefixes_passed += len(proposals) - previous_count
                        elif relation in extra_counts:
                            extra_counts[relation]["attempted"] += 1
                            extra_counts[relation]["passed"] += len(proposals) - previous_count
                        charged += 1
                        if charged >= ceiling:
                            break
                if extension_report is not None:
                    extension_report[label] = {"attempted": charged-start-funded_tail-residual_funded, "passed": len(proposals)-before}
                    if label == "ordinary" and ordinary_handoff_slots:
                        extension_report[label].update(funded_tail=funded_tail, residual_funded=residual_funded)
                    if label == "moment":
                        extension_report[label].update(folds_attempted=folds_attempted,
                                                       folds_passed=folds_passed,
                                                       prefixes_attempted=prefixes_attempted,
                                                       prefixes_passed=prefixes_passed, **extra_counts)
        if subspace_context is not None:
            subspace_context.update(seen=seen, parents=parents, readout=readout, baseline=baseline,
                                    covered_folds=covered_folds, scores=scores, make_proposal=make_proposal)
        if reuse_context is not None and extension_report is not None:
            extension_report.update(structure_attempts=structure_attempts,
                                    composition_attempts=len(seen)-start_count-structure_attempts)
        return proposals, tested

    @staticmethod
    def _residual_split_min_budget(width, anchor_count):
        # Background audit, all raw readouts and moments, one parent and one split.
        return 3 + 3*anchor_count + 5*width + 2

    def _residual_compact_split(self, X, y, train, folds, names, observed, budget, *, assembled=False):
        """Search one cross-fitted residual using the supplied stage balance."""
        costs = dict(raw_fits=0, anchor_replays=0, anchor_fits=0, frozen_fit=0,
                     raw_readouts=0, structural_attempts=0, moment_associations=0, split_attempts=0)
        report = dict(costs=costs, passed=0)
        if assembled:
            anchors = observed[:8]
        else:
            anchors = sorted((p for p in observed if p.accepted and p.node is not None),
                             key=self._selection_score, reverse=True)[:8]
        width = X.shape[1]
        if not anchors or budget < self._residual_split_min_budget(width, 8 if assembled else len(anchors)):
            return None, report

        halves = train[::2], train[1::2]
        raw = np.column_stack((np.ones(len(y)), X))

        def cross_errors(design, key):
            errors = []
            for fit, test in (halves, halves[::-1]):
                beta = np.linalg.lstsq(design[fit], y[fit], rcond=None)[0]
                costs[key] += 1
                errors.append(y[test] - design[test] @ beta)
            return errors

        linear = cross_errors(raw, "raw_fits")
        floor = np.array([r @ r for r in linear])
        energy = np.array([y[h] @ y[h] for h in halves[::-1]])
        if np.any(floor <= np.finfo(float).eps * energy):
            return None, report
        best_gain = 0.0
        best = None
        for parent in anchors:
            z = parent.transform(X)
            costs["anchor_replays"] += 1
            scale = z[train].std()
            if not np.isfinite(z).all() or scale <= 0:
                continue
            z = (z-z[train].mean())/scale
            design = np.column_stack((raw, z, z**2, z**3))
            errors = cross_errors(design, "anchor_fits")
            gain = float(np.min(1-np.array([r @ r for r in errors])/floor))
            if gain > best_gain:
                best_gain = gain
                best = design, errors
                report.update(anchor=parent.node.signature if parent.node is not None else parent.name, min_gain=gain)
        if best is None or (best_gain <= .35 if assembled else best_gain < .5):
            return None, report

        design, errors = best
        beta = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
        costs["frozen_fit"] = 1
        residual = y - design @ beta
        for h, r in zip(halves[::-1], errors):
            residual[h] = r
        costs.update(raw_readouts=width, moment_associations=4*width)
        init = min(8, self.config.max_structural_candidates, budget-sum(costs.values())-1)
        context = {}
        parents, _ = self._observed_structural_candidates(
            X, residual, train, *folds, names, init, subspace_context=context)
        costs["structural_attempts"] = len(context["seen"])
        stats = dict(attempts=0, passed=0)
        winner = self._split_nominee(X, residual, train, parents, context,
                                     budget-sum(costs.values()), stats)
        costs["split_attempts"] = stats["attempts"]
        report["passed"] = stats["passed"]
        if winner is not None:
            winner = replace(winner, relation_kind="residual_support_split")
            report["signature"] = winner.node.signature
        return winner, report

    def _late_split_output_slot(self, X, y, train, folds, working, proposal, slot):
        sums = np.asarray([np.sum((y[h] - y[h].mean())**2) for h in folds])
        if np.any(sums <= 0):
            return None
        decision = self._compare_closure_slot(X, y, train, folds, sums, working, [proposal], False, slot)
        if decision is None:
            return None
        baseline = np.asarray(slot["baseline_r2"])
        gain = np.asarray(slot["candidates"][0]["r2"]) - baseline
        relative = gain / np.maximum(1 - baseline, 1e-12)
        slot.update(absolute=gain.tolist(), relative=relative.tolist())
        return decision[1] if np.all(gain > 1e-6) and np.all(relative >= .15) else None

    def _split_nominee(self, X, y, train, observed, context, budget, report):
        """Join disjoint halves of high-evidence prefixes using the unused pair budget."""
        operators = self._composition_operator_pool()
        directions = [(op, False) for op in operators] + [
            (op, True) for op in operators
            if op not in {"add", "mul", "hypot", "sub", "log_ratio", "normalized_sub"}
        ]
        inputs = np.argsort(-np.asarray(self._training_moment_evidence(X[train], y[train])),
                            kind="stable")[:6].tolist()
        parents = {}
        def branch(indices):
            scope = tuple(sorted(indices))
            if scope not in parents:
                canonical = [FeatureNode.variable(scope[0])] if len(scope) == 1 else []
                if len(scope) == 2:
                    canonical.extend(self._composition_node(op, *map(FeatureNode.variable, scope))
                                     for op in ("add", "mul") if op in operators)
                elif len(scope) == 3:
                    canonical.extend(self._balanced_prefixes(scope, operators, set()))
                choices = sorted((p.node for p in observed if p.node is not None
                                  and tuple(sorted(set(p.node.input_indices))) == scope),
                                 key=lambda n: (n.depth, n.signature))
                roots = {}
                for n in chain(canonical, choices):
                    if n.depth < self.config.max_composition_depth:
                        roots.setdefault(n.operator, n)
                parents[scope] = list(roots.values())
            return parents[scope]

        seen = context["seen"]
        seen.update(p.node.signature for p in observed if p.node is not None)
        def joins(left, right, offset):
            pairs = list(product(branch(left), branch(right)))
            for phase in range(len(pairs)):
                for index in range(len(directions)):
                    op, flip = directions[(index + offset) % len(directions)]
                    a, b = pairs[(index + offset + phase) % len(pairs)]
                    node = self._composition_node(op, b, a) if flip else self._composition_node(op, a, b)
                    if node.depth <= self.config.max_composition_depth and node.signature not in seen:
                        yield node

        def splits(size):
            scope = inputs[:size]
            halves = (left for left in combinations(scope, size // 2)
                      if size % 2 or scope[0] in left)
            return _round_robin(joins(left, set(scope) - set(left), size + index)
                          for index, left in enumerate(halves))

        best = None
        best_rank = None
        for node in _round_robin(splits(k) for k in range(2, len(inputs) + 1)):
            seen.add(node.signature)
            report["attempts"] += 1
            if self._dimension_check(node)[0]:
                column, valid = self._node_support(node, X)
                if valid.all():
                    proposal = context["make_proposal"](
                        node, "support_split", "recursive_composition", context["scores"](column)
                    )
                    if proposal is not None:
                        report["passed"] += 1
                        rank = (proposal.improvement_score, proposal.validation_score, -proposal.complexity)
                        if best_rank is None or rank > best_rank:
                            best, best_rank = proposal, rank
            if report["attempts"] >= budget:
                break
        return best

    def _subspace_proposal(self, projected, context, X, y, build, verify, names, seed, budget, report):
        """Use one projected model to nominate a parent, then verify one observed extension."""
        report.update(budget=budget, pair_probes=0, new_attempts=0, passed=0)
        if not context or budget < 2:
            return []
        columns = projected.columns
        active = X[:, columns]
        model = projected.model
        pred = model.predict(active[build])
        importance = permutation_importance(model, active[build], y[build], scoring="r2",
                                            n_repeats=1, random_state=seed).importances_mean
        importance = importance / max(float(np.max(importance)), 1e-12)
        bounds = self._support_bounds(active)
        best_parent = None
        for operator, i, j in self._pair_directions(
            len(columns), self.config.candidate_operators,
            min(self.config.max_candidate_pairs, budget - 1), importance,
        ):
            if min(importance[i], importance[j]) < self.config.relevance_min_fraction:
                continue
            raw_pair = PairSymmetryCandidate(operator, columns[i], columns[j])
            node = self._pair_node(raw_pair)
            if not self._dimension_check(node)[0] or not self._node_support(node, X)[1].all():
                continue
            score, support = self._invariance_score(
                model, active[build], pred, PairSymmetryCandidate(operator, i, j),
                np.random.RandomState(seed), *bounds,
            )
            report["pair_probes"] += 1
            if support >= 0.5 and score >= self.config.invariance_min_score:
                if best_parent is None or score > best_parent[0]:
                    best_parent = score, node
        if best_parent is None:
            return []
        parent_score, parent = best_parent
        report.update(parent=parent.expression(names), parent_score=float(parent_score))
        remaining = set(columns) - set(parent.input_indices)
        partners = [FeatureNode.variable(i) for i in columns if i in remaining]
        partners.extend(node for _, node in sorted(context["parents"], key=lambda row: -row[0])
                        if len(node.input_indices) > 1 and set(node.input_indices).issubset(remaining))
        candidates = chain([(parent, "", "pairwise_symmetry")], self._observed_extensions([parent], partners))
        best = None
        for node, _, kind in candidates:
            if node.depth > self.config.max_composition_depth or node.signature in context["seen"]:
                continue
            context["seen"].add(node.signature)
            report["new_attempts"] += 1
            if self._dimension_check(node)[0]:
                values, valid = self._node_support(node, X)
                if valid.all():
                    prediction = context["readout"](values)
                    score = float(r2_score(y[build], prediction[:len(build)]))
                    if best is None or score > best[0]:
                        best = score, node, kind, prediction[len(build):]
            if report["new_attempts"] + report["pair_probes"] >= budget:
                break
        if best is None:
            return []
        construction, node, kind, prediction = best
        baseline = context["baseline"]
        if (construction < self.config.composition_min_score
                or construction - baseline[0] < self.config.composition_min_improvement):
            return []
        validation = float(r2_score(y[verify], prediction))
        gain = min(construction - baseline[0], validation - baseline[1])
        report.update(nomination=node.expression(names), nomination_construction_r2=construction,
                      nomination_validation_r2=validation, nomination_gain=float(gain))
        if validation < self.config.composition_min_score or gain < self.config.composition_min_improvement:
            return []
        report["passed"] = 1
        i, j = node.input_indices[:2]
        return [FeatureProposal(
            node.operator, i, j, self._candidate_name(node), node.expression(names),
            invariance_score=0., relevance_score=min(construction, validation),
            support_fraction=1., accepted=True, feature_kind=kind, depth=node.depth,
            complexity=self._node_complexity(node), construction_score=construction,
            validation_score=validation, improvement_score=float(gain), utility_gate=True,
            relation_kind="projected_surrogate_extension", node=node,
        )]

    @staticmethod
    def _cubic_scores(column, *, y, train, partitions, sums):
        center = np.mean(column[train])
        scale = np.std(column[train]) or 1.0
        design = np.polynomial.polynomial.polyvander((column - center) / scale, 3)
        weights = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
        return 1 - np.array([
            np.sum((y[ix] - design[ix] @ weights)**2) for ix in partitions
        ]) / sums

    def _shallow_nodes(self, X, prefix, seen):
        """Interleave two-column wrappers and balanced three/four-column roots."""
        operators = self._composition_operator_pool()
        directions = [(op, False) for op in operators] + [
            (op, True) for op in operators if op not in {"add", "mul", "hypot", "sub", "log_ratio", "normalized_sub"}
        ]
        def combine(op, flip, a, b):
            return self._composition_node(op, b, a) if flip else self._composition_node(op, a, b)

        parents = {}
        def branch(indices):
            key = tuple(sorted(indices))
            if key not in parents:
                atoms = [FeatureNode.variable(i) for i in key]
                nodes = atoms if len(key) == 1 else [combine(op, flip, *atoms) for op, flip in directions]
                parents[key] = [n for n in nodes if n.depth <= self.config.max_composition_depth
                                and self._dimension_check(n)[0] and self._node_support(n, X)[1].all()]
            return parents[key]

        def wraps(nodes):
            unary = ([(op, None) for op in self.config.candidate_unary_operators]
                     if self.config.enable_unary_composition else [])
            powers = ([("power", e) for e in self.config.power_exponents]
                      if self.config.enable_power_composition else [])
            wrappers = list(_round_robin((unary, powers)))
            for step in range(len(nodes)):
                for i, (op, exponent) in enumerate(wrappers):
                    node = nodes[(step + i) % len(nodes)]
                    yield FeatureNode.power(node, exponent) if op == "power" else FeatureNode(op, (node,))

        def joins(left, right, offset):
            a, b = branch(left), branch(right)
            same, mixed = [], []
            for shift in range(len(b)):
                for i, first in enumerate(a):
                    second = b[(i + shift) % len(b)]
                    (same if first.operator == second.operator else mixed).append((first, second))
            pairs = list(_round_robin((same, mixed)))
            for phase in range(len(pairs)):
                for j in range(len(directions)):
                    op, flip = directions[(j + offset) % len(directions)]
                    yield combine(op, flip, *pairs[(phase + j + offset) % len(pairs)])

        def group(size):
            ids = prefix[:size]
            cuts = (left for left in combinations(ids, size // 2) if size % 2 or ids[0] in left)
            return _round_robin(joins(left, set(ids)-set(left), k) for k, left in enumerate(cuts))

        def unseen(stream):
            for node in stream:
                if node.depth <= self.config.max_composition_depth and node.signature not in seen:
                    yield node
        base = branch(prefix[:2])
        streams = [_round_robin((base, wraps(base))), *(group(k) for k in range(3, len(prefix)+1))]
        for node in _round_robin(unseen(stream) for stream in streams):
            seen.add(node.signature)
            yield node

    def _signed_axis_nodes(self, parts, operators):
        """Enumerate balanced signed sums in the configured grammar (at most four terms)."""
        if len(parts) == 1:
            if parts[0][1] > 0:
                yield parts[0][0]
            return
        for indices in combinations(range(len(parts)), len(parts) // 2):
            left = [parts[i] for i in indices]
            right = [term for i, term in enumerate(parts) if i not in indices]
            for op in operators:
                rhs = right if op == "add" else [(n, -sign) for n, sign in right]
                for a, b in product(self._signed_axis_nodes(left, operators),
                                    self._signed_axis_nodes(rhs, operators)):
                    node = self._composition_node(op, a, b)
                    if node.depth <= self.config.max_composition_depth:
                        yield node

    def _quadratic_axes(self, X, y, ordered, limit, seen, counts, sliced_context=None, weighted_supports=None):
        """Fit sparse directions on a complete bounded quadratic training dictionary."""
        cfg = self.config
        grammar = self._composition_operator_pool()
        roots = [op for op in ("add", "sub") if op in grammar]
        if not roots or cfg.max_composition_depth < 1:
            return
        square = cfg.enable_unary_composition and "square" in cfg.candidate_unary_operators
        power = cfg.enable_power_composition and 2 in cfg.power_exponents
        for width in range(min(8, len(ordered)), 0, -1):
            size = width + width * int(square or power) + ("mul" in grammar) * width * (width - 1) // 2
            if size + 22 <= limit:  # Background fit, three paths of four fits and three outputs.
                break
        else:
            return
        atoms = [FeatureNode.variable(i) for i in ordered[:width]]
        dictionary = list(atoms)
        if "mul" in grammar:
            dictionary.extend(self._composition_node("mul", a, b) for a, b in combinations(atoms, 2))
        if square or power:
            dictionary.extend(FeatureNode("square", (n,)) if square else FeatureNode.power(n, 2.) for n in atoms)
        terms, cols = [], []
        for node in dictionary:
            if node.depth >= cfg.max_composition_depth:
                continue
            counts["terms"] += 1
            if self._dimension_check(node)[0]:
                col, valid = self._node_support(node, X)
                if valid.all() and np.isfinite(col.std()) and col.std() > 0:
                    terms.append(node)
                    cols.append(col)
        if len(terms) < 2:
            return
        design = np.column_stack(cols)
        scales = design.std(axis=0)
        centers = design.mean(axis=0)
        design = (design - centers) / scales
        background = np.column_stack((np.ones(len(y)), X))
        weights = np.linalg.lstsq(background, y, rcond=None)[0]
        counts["background_fits"] = 1
        if sliced_context is not None:
            sliced_context.update(paid=(terms,design,centers,scales), columns={n.signature: (design[:, i], scales[i]) for i, n in enumerate(terms)},
                                  beta=weights, residual=y-background @ weights)
        for path, response in enumerate((y, rankdata(y), y - background @ weights)):
            target = response - response.mean()
            residual = target
            selected = []
            for _ in range(min(4, len(terms))):
                correlation = np.abs(design.T @ residual)
                correlation[selected] = -np.inf
                index = int(np.argmax(correlation))
                if correlation[index] <= np.finfo(float).eps * max(1., np.linalg.norm(target)) * len(y):
                    break
                selected.append(index)
                sub = design[:, selected]
                beta = np.linalg.lstsq(sub, target, rcond=None)[0]
                counts["omp_fits"] += 1
                residual = target - sub @ beta
                if len(selected) < 2:
                    continue
                if weighted_supports is not None and path < 2 and len(selected) <= 3 and beta[0] != 0:
                    key = tuple(sorted(selected))
                    if key not in weighted_supports:
                        quality = 1-float(residual @ residual)/float(target @ target)
                        weighted_supports[key] = (quality, [terms[i] for i in selected],
                                                  sub, scales[selected], beta/beta[0])
                parts = [(terms[i], 1 if b >= 0 else -1) for i, b in zip(selected, beta / scales[selected])]
                reversed_parts = [(n, -sign) for n, sign in parts]
                node = min(chain(self._signed_axis_nodes(parts, roots),
                                 self._signed_axis_nodes(reversed_parts, roots)),
                           key=lambda n: (n.depth, n.signature), default=None)
                if node is not None and node.signature not in seen:
                    seen.add(node.signature)
                    counts["terminal_attempts"] += 1
                    yield node

    def _cheap_weighted_nodes(self, supports, y, budget, seen, costs):
        roots = [op for op in ("add", "sub") if op in self._composition_operator_pool()]
        def tree(terms, weights):
            parts = [(n if abs(c) == 1 else self._composition_node("mul", FeatureNode.constant(float(abs(c))), n),
                      np.sign(c)) for n, c in zip(terms, weights)]
            return min(chain(self._signed_axis_nodes(parts, roots),
                             self._signed_axis_nodes([(n,-s) for n,s in parts], roots)),
                       key=lambda n:(n.depth,n.signature), default=None)

        def emit(terms, weights):
            if np.all(np.isfinite(weights)) and np.all(weights != 0):
                node = tree(terms, weights)
                if node is not None and node.signature not in seen:
                    seen.add(node.signature)
                    costs["terminal_attempts"] += 1
                    yield node

        choices = sorted(supports.values(), key=lambda row:(len(row[1]),-row[0]))
        choices = [r for r in choices if tree(r[1], [1.] + [1.5]*(len(r[1])-1)) is not None][:3]
        for rational in (False, True):
            for _, terms, _, scales, initial in choices:
                if sum(costs.values()) >= budget:
                    return
                weights = initial * scales[0] / scales
                if not np.isfinite(weights).all():
                    continue
                if rational:
                    snapped = np.array([float(Fraction(float(w)).limit_denominator(8)) for w in weights])
                    if np.max(abs(snapped-weights)/np.maximum(abs(weights),1e-12)) > .05:
                        continue
                    weights = snapped
                yield from emit(terms, weights)
        for _, terms, design, scales, initial in choices:
            if sum(costs.values()) + 3 > budget:
                return
            z = design @ initial
            basis = np.polynomial.polynomial.polyvander(z, 3)
            q, r = np.linalg.qr(basis, mode="reduced")
            beta = np.linalg.lstsq(r, q.T@y, rcond=None)[0]
            slope = beta[1] + 2*beta[2]*z + 3*beta[3]*z*z
            jac = design[:,1:] * slope[:,None]
            jac -= q @ (q.T @ jac)
            step = np.linalg.lstsq(jac, y-basis@beta, rcond=None)[0]
            costs["projection_fits"] += 2
            bound = self.config.parameter_max
            refined = np.r_[1., np.clip(initial[1:]+step, -bound, bound)]
            yield from emit(terms, refined * scales[0] / scales)

    def _archive_output_proposals(self, pool, seed):
        self.proposals_.extend(pool)
        for proposal in pool:
            record = proposal.to_record()
            self.report_["candidates"].append(record)
            group = "unary_compositions" if proposal.feature_kind == "unary_composition" else "recursive_compositions"
            self.report_.setdefault(group, []).append(record)
            self.feature_graph_["derived_nodes"].append(self._derived_record(proposal, seed))
        self.report_["candidate_count"] = len(self.proposals_)
        self.report_["accepted_archive_count"] = sum(p.accepted for p in self.proposals_)
        self.report_["utility_gate_count"] += len(pool)

    def _sliced_proposals(self, X, y, train, partitions, sums, names, seen, budget, context=None, *, ratio=False, paid_words=None, ratio_slot=None):
        raw = np.column_stack((np.ones(len(y)), X))
        costs = (dict(view_screens=0, step_fits=0, terminal_attempts=0) if ratio else
                 dict(terms=0, slice_fits=0, direction_fits=0, terminal_attempts=0))
        if context is None:
            beta = np.linalg.lstsq(raw[train], y[train], rcond=None)[0]
            costs["background_fits"] = 1
            context = dict(columns={}, beta=beta, residual=y[train]-raw[train]@beta, new_word_limit=64)
        error = y - raw @ context["beta"]
        floor = np.array([error[ix] @ error[ix] for ix in partitions])
        proposals = []
        minimum_floor = np.finfo(float).eps * sums if ratio else 0.
        if np.all(floor > minimum_floor) and np.all(sums > 0):
            if paid_words is not None:
                paid_words.beta = context["beta"]
                context["paid_words"] = paid_words
            generate = self._equal_response_ratio_nodes if ratio else self._sliced_index_nodes
            if ratio and ratio_slot is not None:
                stage_room, selected_signatures = ratio_slot

                def reserve_slot():
                    return (stage_room - sum(costs.values()) == 3 and bool(selected_signatures)
                            and any(p.node.signature not in selected_signatures for p in proposals))

                # Keep room for the incumbent fit, factorization and one challenger.
                discovery_room = stage_room - 3 if selected_signatures else stage_room
                generate = partial(generate, reserve_slot=reserve_slot, discovery_room=discovery_room)
            for node in generate(X[train], y[train], context, budget, seen, costs):
                if not self._dimension_check(node)[0]:
                    continue
                col, valid = self._node_support(node, X)
                if not valid.all():
                    continue
                z = (col-col[train].mean()) / (col[train].std() or 1.)
                design = np.column_stack((raw, z, z*z, z*z*z))
                weights = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
                err = y - design @ weights
                loss = np.array([err[ix] @ err[ix] for ix in partitions])
                score, gain = 1-loss/sums, float(np.min(1-loss/floor))
                if gain >= .35:
                    indices = node.input_indices
                    proposals.append(FeatureProposal(
                        node.operator, indices[0], indices[1] if len(indices)>1 else -1,
                        self._candidate_name(node), node.expression(names), 0., float(min(score)), 1., True,
                        node=node, feature_kind="recursive_composition", depth=node.depth,
                        complexity=self._node_complexity(node), construction_score=float(score[0]),
                        validation_score=float(score[1]), improvement_score=gain, utility_gate=True,
                        relation_kind="equal_response_ratio" if ratio else "sliced_index", selection_reason="conditional_archive"))
        return proposals, dict(costs, budget=budget, spent=sum(costs.values()), passed=len(proposals))

    def _refine_ratio_constant(self, X, y, train, partitions, sums, names, raw_beta, costs):
        """Refine one literal affine in an archived denominator using four paid steps."""
        def paths(node, path=()):
            if node.operator == "constant":
                yield path, node.value
            for i, child in enumerate(node.children):
                yield from paths(child, (*path, i))

        def change(node, path, value):
            if not path:
                return FeatureNode.constant(value)
            children = list(node.children)
            children[path[0]] = change(children[path[0]], path[1:], value)
            return replace(node, children=tuple(children))

        eligible = []
        known = set()
        for p in self.proposals_:
            node = p.node
            if node is None:
                continue
            known.add(node.signature)
            if (not p.accepted or node.operator != "div"
                    or p.relation_kind not in ("sliced_index", "equal_response_ratio")
                    or node.depth > self.config.max_composition_depth):
                continue
            denominator = node.children[1]
            literals = list(paths(denominator))
            if len(literals) != 1:
                continue
            path, old = literals[0]
            ancestor = denominator
            for i in path:
                if ancestor.operator not in ("add", "sub", "mul"):
                    break
                ancestor = ancestor.children[i]
            else:
                eligible.append((p, path, old))
        if not eligible:
            return None
        parent, path, old = min(eligible, key=lambda r: (
            -r[0].improvement_score, -r[0].validation_score, r[0].depth, r[0].node.signature))
        node = parent.node
        numerator, denominator = node.children
        raw = np.column_stack((np.ones(len(y)), X))
        residual = y - raw @ raw_beta
        floor = np.array([residual[ix] @ residual[ix] for ix in partitions])
        if not np.all(floor > np.finfo(float).eps * sums) or not np.all(sums > 0):
            return None
        costs.update(parent=node.signature, old=float(old), affine_denominator=1)
        sample, target = X[train], y[train]
        num, den = numerator.evaluate(sample), denominator.evaluate(sample)
        slope = change(denominator, path, old + 1.).evaluate(sample) - den
        intercept = den - old * slope
        order = np.argsort(target, kind="stable")
        i = np.concatenate((order[:-1], order[:-3]))
        j = np.concatenate((order[1:], order[3:]))
        weights = np.exp(-abs(target[i] - target[j]) / max(.06 * target.std(), 1e-12))
        a = num[i] * slope[j] - num[j] * slope[i]
        b = num[i] * intercept[j] - num[j] * intercept[i]
        costs["equal_response_fit"] = 1
        norm = (weights * a) @ a
        if norm <= 1e-24:
            return None
        initial = -((weights * a) @ b) / norm
        trial = intercept + initial * slope
        if np.any(trial * den <= 0) or np.min(abs(trial)) <= 1e-10:
            initial, trial = old, den
        value = num / trial
        scale = value.std()
        if scale <= 1e-12:
            return None
        z = (value - value.mean()) / scale
        design = np.column_stack((raw[train], z, z*z, z**3))
        costs["profile_step"] = 1
        U, singular, V = np.linalg.svd(design, full_matrices=False)
        keep = singular > singular[0] * max(design.shape) * np.finfo(float).eps
        U = U[:, keep]
        beta = V[keep].T @ ((U.T @ target) / singular[keep])
        derivative = (beta[-3] + 2*beta[-2]*z + 3*beta[-1]*z*z) * (-num*slope / (trial**2 * scale))
        derivative -= U @ (U.T @ derivative)
        norm = derivative @ derivative
        if norm <= 1e-24:
            return None
        estimate = float(initial + (target - design @ beta) @ derivative / norm)
        if not np.isfinite(estimate):
            return None
        candidate = change(node, (1, *path), estimate)
        costs["estimate"] = estimate
        if candidate.signature in known or not self._dimension_check(candidate)[0]:
            return None
        col, valid = self._node_support(candidate, X)
        if not valid.all() or np.any(candidate.children[1].evaluate(X)*denominator.evaluate(X) <= 0):
            return None
        scale = col[train].std()
        if scale <= 1e-12:
            return None
        z = (col - col[train].mean()) / scale
        design = np.column_stack((raw, z, z*z, z**3))
        costs["terminal_fit"] = 1
        beta = np.linalg.lstsq(design[train], target, rcond=None)[0]
        error = y - design @ beta
        loss = np.array([error[ix] @ error[ix] for ix in partitions])
        score, gain = 1 - loss/sums, float(np.min(1 - loss/floor))
        if gain >= .35 and np.all(score > [parent.construction_score, parent.validation_score]):
            return replace(parent, node=candidate, name=self._candidate_name(candidate),
                           expression=candidate.expression(names), relevance_score=float(min(score)),
                           construction_score=float(score[0]), validation_score=float(score[1]),
                           improvement_score=gain, relation_kind="refined_ratio_constant")
        return None

    def _equal_response_ratio_nodes(self, X, y, context, budget, seen, costs, *, reserve_slot=None, discovery_room=None):
        """Learn sparse N/D from pairs of training rows with neighboring responses."""
        terms, design, centers, scales = context["paid"]
        # Stable priority within a kind preserves the original training-variable ordering.
        order = sorted(range(len(terms)), key=lambda i: {"variable":0, "square":1, "power":1}.get(terms[i].operator,2))
        words = [terms[i] for i in order]
        D, centers, scales = design[:,order], centers[order], scales[order]
        if len(words)<2 or len(y)<10:
            return
        variables = [n.index for n in words if n.operator=="variable"]
        if not variables:
            return
        standardized = self._partner_standard(X[:,variables])
        roots = [op for op in ("add","sub") if op in self._composition_operator_pool()]
        grid = np.array([0.,.25,1/3,.5,2/3,1.,1.5,2.,3.,4.])

        def side(ids, weights, shift, snap, depth):
            peak = max(abs(weights))
            if peak <= 1e-12:
                return None
            w, shift = weights/peak, shift/peak
            if snap:
                w = np.sign(w)*grid[np.argmin(abs(abs(w[:,None])-grid),axis=1)]
                nearest = grid[np.argmin(abs(abs(shift)-grid))]
                if abs(abs(shift)-nearest) < .24*max(1.,abs(shift)):
                    shift = np.sign(shift)*nearest
            parts = []
            for i,c in zip(ids,w):
                if abs(c)>1e-12:
                    n = words[i] if abs(c)==1 else self._composition_node("mul",FeatureNode.constant(float(abs(c))),words[i])
                    parts.append((n,np.sign(c)))
            if abs(shift)>1e-12:
                parts.append((FeatureNode.constant(float(abs(shift))),np.sign(shift)))
            if not parts or sum(2**n.depth for n,_ in parts)>2**depth:
                return None
            return min(chain(self._signed_axis_nodes(parts,roots),
                             self._signed_axis_nodes([(n,-s) for n,s in parts],roots)),
                       key=lambda n:(n.depth,n.signature), default=None)

        residual = context["residual"]
        views = [y,residual]
        if np.linalg.norm(residual)<.55*np.linalg.norm(y-y.mean()):
            views.reverse()
        max_steps = 6
        # Allow one screen and a full numerical path per view, plus two terminal readouts.
        scheduling_room = budget if discovery_room is None else min(budget, discovery_room)
        defer = scheduling_room - sum(costs.values()) >= len(views) * (1 + max_steps) + 2
        paths = [[], []]
        for view_index, response in enumerate(views):
            if not defer and sum(costs.values())+6>=budget:
                break
            idx = np.argsort(response,kind="stable")
            left,right = [np.concatenate(group) for group in zip(*[(idx[:-g],idx[g:]) for g in (1,3,9)])]
            gap = abs(response[left]-response[right])/max(response.std(),1e-12)
            distance = np.mean((standardized[left]-standardized[right])**2,axis=1)
            weights = np.sqrt(np.exp(-gap/.06)/(1+.3*distance))
            A,B = D[left],D[right]
            first = int(np.argmax(abs(D.T@self._partner_standard(response))))
            costs["view_screens"] += 1
            num,den = [first],[]
            a,b,c = np.ones(1),np.empty(0),0.
            for step in range(max_steps):
                if not defer and sum(costs.values())+3>=budget:
                    break
                va,vb = A[:,num]@a+c,B[:,num]@a+c
                da,db = 1+A[:,den]@b,1+B[:,den]@b
                diff = (va*db-vb*da)*weights
                dn = (A*db[:,None]-B*da[:,None])*weights[:,None]
                dd = (B*va[:,None]-A*vb[:,None])*weights[:,None]
                jac = np.column_stack((dn,dd))
                priority = abs(jac.T@diff)/np.maximum(np.linalg.norm(jac,axis=0),1e-12)
                priority[[*num,*(i+len(words) for i in den)]] = -np.inf
                k = int(np.argmax(priority))
                if not np.isfinite(priority[k]):
                    break
                if k<len(words):
                    num.append(k)
                    a=np.r_[a,0.]
                else:
                    den.append(k-len(words))
                    b=np.r_[b,0.]
                free = np.r_[a[1:],c,b]
                pen = np.column_stack((np.zeros((len(left),len(num))),5*A[:,den]*(da<.08)[:,None]))
                J = np.column_stack((dn[:,num[1:]],(db-da)*weights,dd[:,den]))
                J = np.vstack((J,pen,.09*np.eye(len(free))))
                err = np.r_[diff,5*np.minimum(da-.08,0.),.09*free]
                free -= np.linalg.lstsq(J,err,rcond=None)[0]
                costs["step_fits"] += 1
                a,c,b = np.r_[1.,free[:len(num)-1]],free[len(num)-1],free[len(num):]
                alpha,beta = a/scales[num],b/scales[den]
                depth = self.config.max_composition_depth-bool(den)
                for snap in ((True,False) if step>=4 else (True,)):
                    n = side(num,alpha,c-centers[num]@alpha if den else 0.,snap,depth)
                    d = side(den,beta,1-centers[den]@beta,snap,depth) if den else None
                    if n is None or (den and d is None):
                        continue
                    node = self._composition_node("div",n,d) if d is not None else n
                    if len(node.input_indices)>0 and node.signature not in seen and node.depth<=self.config.max_composition_depth:
                        if defer:
                            paths[view_index].append((step, node))
                            continue
                        seen.add(node.signature)
                        costs["terminal_attempts"] += 1
                        yield node

        if defer:
            for node in self._ratio_readout_order(paths):
                if sum(costs.values()) >= budget:
                    break
                if node.signature not in seen:
                    if costs["terminal_attempts"] >= 2 and reserve_slot is not None and reserve_slot():
                        break
                    seen.add(node.signature)
                    costs["terminal_attempts"] += 1
                    yield node

    @staticmethod
    def _ratio_readout_order(paths):
        """Give the first view an early readout and the second its latest legal support."""
        early = [min(path, key=lambda p: (p[0], p[1].depth, p[1].complexity), default=None)
                 for path in paths]
        late = [min(path, key=lambda p: (-p[0], p[1].depth, p[1].complexity), default=None)
                for path in paths]
        for option in (early[0], late[1], late[0], early[1]):
            if option is not None:
                yield option[1]
        for row in zip_longest(*paths):
            for option in row:
                if option is not None:
                    yield option[1]

    def _sliced_index_nodes(self, X, y, context, budget, seen, costs):
        """Recover sparse coordinates with low within-response-slice variation."""
        standard = self._partner_standard
        residual = context["residual"]
        views = standard(np.column_stack((y, residual, residual**2)))
        scores = np.max(np.abs(standard(np.column_stack((X, X**2))).T @ views), axis=1)
        order = np.argsort(-np.maximum(*np.split(scores, 2)), kind="stable")[:8]
        costs["slice_fits"] += 1
        atoms = [FeatureNode.variable(int(i)) for i in order]
        mul = partial(self._composition_node, "mul")
        square = self.config.enable_unary_composition and "square" in self.config.candidate_unary_operators
        powers = self.config.enable_power_composition and 2 in self.config.power_exponents
        squares = ([FeatureNode("square", (a,)) if square else FeatureNode.power(a, 2.) for a in atoms]
                   if square or powers else [])
        dictionary = chain(atoms, squares, (mul(a,b) for a,b in combinations(atoms, 2)),
                           (mul(a,mul(b,c)) for a,b,c in islice(combinations(atoms, 3), 20)))
        words, columns, scales = [], [], []
        for node in dictionary:
            if node.depth >= self.config.max_composition_depth:
                continue
            cached = context["columns"].get(node.signature)
            if cached is None:
                if costs["terms"] >= min(context.get("new_word_limit", 20), budget // 2):
                    continue
                costs["terms"] += 1
                if not self._dimension_check(node)[0]:
                    continue
                collector = context.get("paid_words")
                column, valid = (self._node_support(node, X) if collector is None else
                                 self._node_support(node, X, remember=partial(collector.remember, train_only=True)))
                scale = column.std()
                if not valid.all() or scale <= 1e-12:
                    continue
                cached = ((column-column.mean())/scale, scale)
            words.append(node)
            columns.append(cached[0])
            scales.append(cached[1])
        if len(words) < 2:
            return
        values = np.column_stack(columns)
        scales = np.asarray(scales)
        covariance = values.T @ values + np.eye(len(words))*1e-6*len(y)
        roots = [op for op in ("add", "sub") if op in self._composition_operator_pool()]
        for response in (y, residual):
            if sum(costs.values()) + 2 > budget:
                break
            slices = np.array_split(np.argsort(response, kind="stable"), max(4,int(np.sqrt(len(y)))))
            scatter = np.concatenate([values[ix] - values[ix].mean(axis=0) for ix in slices])
            within = scatter.T @ scatter
            pool = np.argsort(np.diag(within)/np.diag(covariance), kind="stable")[:18]
            ix = np.ix_(pool,pool)
            _, directions = eigh(within[ix], covariance[ix], subset_by_index=[0,1])
            costs["slice_fits"] += 1
            costs["direction_fits"] += 1
            orders = [np.argsort(-np.abs(w), kind="stable") for w in directions.T] + [np.arange(len(pool))]
            for priority in orders:
                for size in (2,3,4):
                    if size > len(pool) or sum(costs.values()) + 3 > budget:
                        break
                    ids = pool[priority[:size]]
                    ix = np.ix_(ids,ids)
                    _, vector = eigh(within[ix],covariance[ix],subset_by_index=[0,0])
                    costs["direction_fits"] += 1
                    w = vector[:,0] / scales[ids]
                    w /= max(abs(w))
                    if min(abs(w)) < .1:
                        continue
                    for coeff in ([np.sign(w),w] if min(abs(w)) >= .55 else [w]):
                        terms = [(words[i] if abs(c)==1 else mul(FeatureNode.constant(float(abs(c))),words[i]),
                                  np.sign(c)) for i,c in zip(ids,coeff)]
                        nodes = chain(self._signed_axis_nodes(terms, roots),
                                      self._signed_axis_nodes([(n,-s) for n,s in terms],roots))
                        node = min(nodes,key=lambda n:(n.depth,n.signature),default=None)
                        if node is not None and node.signature not in seen:
                            seen.add(node.signature)
                            costs["terminal_attempts"] += 1
                            yield node

    @staticmethod
    def _partner_standard(v):
        sd = v.std(axis=0)
        return (v - v.mean(axis=0)) / np.where(sd > 0, sd, 1.)

    def _partner_targets(self, a, y):
        basis = np.polynomial.polynomial.polyvander(self._partner_standard(a), 3)
        residual = y - basis @ np.linalg.lstsq(basis, y, rcond=None)[0]
        return self._partner_standard(np.column_stack((residual, a * residual, a**2 * residual)))

    def _partner_correlations(self, v, targets):
        basis = self._partner_standard(np.column_stack((v, v**2)))
        return basis.T @ targets / len(v)

    def _retained_pair_nodes(self, X, y, selected, budget, seen, costs):
        """Join retained coordinates with training evidence of a multiplicative interaction."""
        ops = self._composition_operator_pool()
        if budget < 7 or "mul" not in ops:
            return
        seeds = [p.node for p in selected if p.node is not None and p.node.children
                 and len(set(p.input_indices)) >= 2][:6]
        cache, pairs = {}, []
        spent = 0
        for a, b in combinations(seeds, 2):
            if (not set(a.input_indices).isdisjoint(b.input_indices)
                    or max(a.depth, b.depth) + 1 > self.config.max_composition_depth):
                continue
            new = sum(n.signature not in cache for n in (a, b))
            if spent + new + 1 > (budget - 4) // 2:
                break
            for n in (a, b):
                if n.signature not in cache:
                    v = n.evaluate(X)
                    cache[n.signature] = v, self._partner_targets(v, y)
                    costs["anchor_fits"] += 1
            va, ta = cache[a.signature]
            vb, tb = cache[b.signature]
            directions = (self._partner_correlations(vb, ta)**2, self._partner_correlations(va, tb)**2)
            gain = max(float(np.max(m[:, 1:]) - np.max(m[:, 0])) for m in directions)
            spent += new + 1
            costs["pair_checks"] += 1
            if gain >= self.config.composition_min_improvement:
                pairs.append((gain, a, b))
        pairs.sort(key=lambda row: -row[0])

        def proposals(a, b, extend):
            prod = self._composition_node("mul", a, b)
            yield prod
            def wraps():
                if self.config.enable_unary_composition:
                    for op in self.config.candidate_unary_operators:
                        yield self._composition_node("mul", FeatureNode(op, (a,)), b)
                        yield self._composition_node("mul", a, FeatureNode(op, (b,)))

            def extra():
                nonlocal spent
                if not extend or prod.depth >= self.config.max_composition_depth or spent + 3 > budget:
                    return
                values, valid = self._node_support(prod, X)
                if not valid.all() or not self._dimension_check(prod)[0]:
                    return
                targets = self._partner_targets(values, y)
                costs["product_fits"] += 1
                spent += 1
                columns = []
                for i in range(X.shape[1]):
                    if i in prod.input_indices:
                        continue
                    if spent + 2 > budget:
                        break
                    columns.append((float(np.max(self._partner_correlations(X[:, i], targets)**2)), i))
                    costs["column_checks"] += 1
                    spent += 1
                columns.sort(key=lambda row: -row[0])
                for _, i in columns[:3]:
                    for op in ("add", "sub", "mul", "div"):
                        if op in ops:
                            yield self._composition_node(op, prod, FeatureNode.variable(i))
            yield from _round_robin((extra(), wraps()))

        for node in _round_robin(proposals(a, b, i == 0) for i, (_, a, b) in enumerate(pairs[:2])):
            if spent >= budget:
                break
            if node.depth <= self.config.max_composition_depth and node.signature not in seen:
                seen.add(node.signature)
                costs["terminal_attempts"] += 1
                spent += 1
                yield node

    def _anchor_partner_nodes(self, X, y, selected, budget, seen, costs, *, paired_wrappers=False):
        """Rank disjoint partner terms by their association with an anchor's training residual."""
        ops = self._composition_operator_pool()
        anchors = [p.node for p in selected if p.node is not None and p.node.children
                   and p.node.depth < self.config.max_composition_depth
                   and len(set(p.node.input_indices)) < X.shape[1]][:3]
        if "mul" not in ops or not anchors or budget < 3 * len(anchors):
            return

        groups = []
        for anchor in anchors:
            a = anchor.evaluate(X)
            target = self._partner_targets(a, y)
            groups.append((anchor, target, []))
            costs["anchor_fits"] += 1

        def raw_terms(group):
            for i in range(X.shape[1]):
                if i not in group[0].input_indices:
                    yield group, FeatureNode.variable(i)

        def pair_terms(group, offset):
            best = sorted(group[2], key=lambda entry: -entry[0])[:4]
            pairs = combinations([node for _, node in best], 2)
            legal = [op for op in ("add", "sub", "mul") if op in ops]
            for i, (a, b) in enumerate(pairs):
                for j in range(len(legal)):
                    yield group, self._composition_node(legal[(i+j+offset) % len(legal)], a, b)

        raw_stream = _round_robin(raw_terms(group) for group in groups)
        pair_stream = _round_robin(pair_terms(group, i) for i, group in enumerate(groups))
        word_limit = (budget - len(anchors)) // 2
        for group, word in islice(chain(raw_stream, pair_stream), word_limit):
            costs["word_checks"] += 1
            if word.depth >= self.config.max_composition_depth or not self._dimension_check(word)[0]:
                continue
            column, valid = self._node_support(word, X)
            if valid.all() and column.std() > 0:
                score = float(np.max(np.abs(self._partner_correlations(column, group[1]))))
                group[2].append((score, word))

        ordinary = [(None, None)]
        if self.config.enable_unary_composition:
            ordinary.extend((op, None) for op in self.config.candidate_unary_operators)
        powers = ([("power", e) for e in self.config.power_exponents]
                  if self.config.enable_power_composition else [])
        def terminals(group, phase):
            anchor, _, terms = group
            best = sorted(terms, key=lambda entry: -entry[0])[:2]
            if phase == "paired":
                left = anchor.children[0] if len(anchor.children) == 1 else anchor
                for _, partner in best[:1]:
                    for op, _ in ordinary[1:]:
                        a, b = FeatureNode(op, (left,)), FeatureNode(op, (partner,))
                        for root in ("add", "sub"):
                            if root in ops:
                                yield self._composition_node(root, a, b)
                return
            schedules = []
            if phase in ("first", "all"):
                schedules.append((best[:1], ordinary))
            if phase in ("rest", "all"):
                schedules.extend(((best[1:], ordinary), (best, powers)))
            for partners, wrappers in schedules:
                for (op, exp), (_, partner) in product(wrappers, partners):
                    node = (partner if op is None else FeatureNode.power(partner, exp) if op == "power"
                            else FeatureNode(op, (partner,)))
                    yield self._composition_node("mul", anchor, node)

        limit = budget - costs["anchor_fits"] - costs["word_checks"]
        phases = ("first", "paired", "rest") if paired_wrappers else ("all",)
        for phase in phases:
            for node in _round_robin(terminals(group, phase) for group in groups):
                if node.depth > self.config.max_composition_depth or node.signature in seen:
                    continue
                seen.add(node.signature)
                costs["terminal_attempts"] += 1
                if paired_wrappers:
                    by_phase = costs.setdefault("attempts_by_phase", {})
                    by_phase[phase] = by_phase.get(phase, 0) + 1
                yield node
                if costs["terminal_attempts"] >= limit:
                    return

    def _closure_nodes(self, X, y, selected, limit, seen, costs):
        """Try whole-coordinate unary roots first, then extend with unused raw columns."""
        anchors, scopes = [], set()
        for p in selected:
            node = p.node
            if node is None or not node.children or node.depth >= self.config.max_composition_depth:
                continue
            scope = frozenset(node.input_indices)
            if scope not in scopes:
                scopes.add(scope)
                anchors.append(node)
            if len(anchors) == 3:
                break
        def unseen(node):
            if node.depth > self.config.max_composition_depth or node.signature in seen:
                return False
            seen.add(node.signature)
            return True

        for op in self.config.candidate_unary_operators:
            for anchor in anchors:
                node = FeatureNode(op, (anchor,))
                if sum(costs.values()) >= limit:
                    return
                if unseen(node):
                    costs["unary_attempts"] += 1
                    yield node

        ops = [op for op in ("add", "sub", "mul", "div") if op in self._composition_operator_pool()]
        states = []
        for anchor in anchors:
            unused = [i for i in range(X.shape[1]) if i not in anchor.input_indices]
            if ops and unused and sum(costs.values()) + 3 <= limit:
                targets = self._partner_targets(anchor.evaluate(X), y)
                states.append((anchor, targets, unused, []))
                costs["anchor_fits"] += 1
        def screen(state):
            for i in state[2]:
                yield state, i
        screen_limit = (limit - sum(costs.values())) // 2
        for state, i in islice(_round_robin(screen(st) for st in states), screen_limit):
            score = float(np.max(np.abs(self._partner_correlations(X[:, i], state[1]))))
            state[3].append((score, i))
            costs["column_checks"] += 1
        def extend(state):
            for _, i in sorted(state[3], key=lambda row: -row[0])[:2]:
                for op in ops:
                    yield self._composition_node(op, state[0], FeatureNode.variable(i))
        for node in _round_robin(extend(st) for st in states):
            if sum(costs.values()) >= limit:
                break
            if unseen(node):
                costs["binary_attempts"] += 1
                yield node

    def _shallow_output(self, X, y, train, build, verify, names, seed, selected, *, pair_balance=None, closure_slots=0, sliced_slots=0, weighted_slots=0, kernel_seed=None):
        available = min(self.config.max_composition_candidates,
                        self.config.max_total_candidates - len(self.proposals_))
        weak = pair_balance is not None
        if weak:
            available = min(available, 128, max(0, pair_balance))
        transferred = min(closure_slots, available)
        sliced_slots = min(sliced_slots, available - transferred)
        weighted_slots = min(weighted_slots, available - transferred - sliced_slots)
        ordinary_budget = min(256, available - transferred - sliced_slots - weighted_slots)
        budget = ordinary_budget + transferred + sliced_slots + weighted_slots
        cached = self._singleton_output_scores
        raw_cost = 0 if cached is not None else X.shape[1]
        ordinary_cost = (2 if weak else 9) + raw_cost
        closure_slots = min(transferred, max(0, budget - ordinary_cost))
        limit = budget - ordinary_cost - closure_slots - sliced_slots - weighted_slots
        if (limit <= 0 and closure_slots < 2) or X.shape[1] < 2 or not self.config.enable_recursive_composition:
            return None
        partitions = (build, verify)
        sums = np.array([np.sum((y[ix] - y[ix].mean())**2) for ix in partitions])
        if not np.all(sums > 0):
            return None
        scores = partial(self._cubic_scores, y=y, train=train, partitions=partitions, sums=sums)
        raw = cached[0] if cached is not None else np.max([scores(col) for col in X.T], axis=0)
        prefix = ([] if weak else np.argsort(-np.asarray(self._training_moment_evidence(X[train], y[train])),
                                             kind="stable").tolist())
        seen = {p.node.signature for p in self.proposals_ if p.node is not None}
        report = {"budget": budget, "raw_readouts": raw_cost, "attempts": 0, "conditional_readouts": 0}
        if not weak:
            report.update(ordinary_budget=ordinary_budget, transferred_slots=transferred)
        self.report_["anchor_partner_output" if weak else "shallow_output"] = report
        def proposal_for(node, relation, readout=None):
            if not self._dimension_check(node)[0]:
                return None
            col, valid = self._node_support(node, X)
            if not valid.all():
                return None
            if readout is None:
                result = scores(col)
                gain = float(np.min(result - raw))
            else:
                result, gain = readout(col)
            if not (np.min(result) >= self.config.composition_min_score and gain >= self.config.composition_min_improvement):
                return None
            indices = node.input_indices
            i, j = indices[0], indices[1] if len(indices) > 1 else -1
            return FeatureProposal(
                node.operator, i, j, self._candidate_name(node), node.expression(names),
                invariance_score=0., relevance_score=float(np.min(result)), support_fraction=1., accepted=True,
                node=node, feature_kind="unary_composition" if len(node.children)==1 else "recursive_composition",
                depth=node.depth, complexity=self._node_complexity(node), construction_score=float(result[0]),
                validation_score=float(result[1]), improvement_score=gain, utility_gate=True,
                relation_kind=relation, selection_reason="conditional_archive",
            )

        counts = {"terms": 0, "background_fits": 0, "omp_fits": 0, "terminal_attempts": 0}
        report["quadratic"] = counts
        axes = []
        ratio_enabled = (not weak and self.config.enable_parameterized_symmetry
                         and {"add","mul","div"}.issubset(self._composition_operator_pool()))
        sliced_context = {} if sliced_slots or ratio_enabled else None
        weighted_supports = {} if weighted_slots else None
        quadratic = () if weak else self._quadratic_axes(X[train], y[train], prefix, limit, seen, counts,
                                                          sliced_context=sliced_context, weighted_supports=weighted_supports)
        for node in quadratic:
            proposal = proposal_for(node, "quadratic_axis")
            if proposal is not None:
                axes.append(proposal)
        shallow = []
        remaining = limit - sum(counts.values())
        partner_budget = remaining if weak else max(0, min(64, remaining - 24))
        if weak:
            partner_costs = dict(anchor_fits=0, word_checks=0, terminal_attempts=0)
            partner_nodes = self._anchor_partner_nodes(X[train], y[train], selected, partner_budget,
                                                      seen, partner_costs, paired_wrappers=True)
        else:
            partner_costs = dict(anchor_fits=0, pair_checks=0, product_fits=0, column_checks=0,
                                 terminal_attempts=0)
            partner_nodes = self._retained_pair_nodes(X[train], y[train], selected, partner_budget - 1,
                                                      seen, partner_costs)
        partners = []
        for node in partner_nodes:
            proposal = proposal_for(node, "anchor_partner")
            if proposal is not None:
                partners.append(proposal)
        cost_fields = ("anchor_fits", "word_checks", "terminal_attempts") if weak else (
            "anchor_fits", "pair_checks", "product_fits", "column_checks", "terminal_attempts"
        )
        partner_costs["spent"] = sum(partner_costs[k] for k in cost_fields)
        partner_costs["budget"] = partner_budget
        report["anchor_partner"] = partner_costs
        partner_costs["passed"] = len(partners)
        remaining = 0 if weak else remaining - partner_costs["spent"] - bool(partners)
        if weak:
            partner_costs["pair_balance"] = pair_balance
        for node in islice(self._shallow_nodes(X[train], prefix[:4], seen), remaining):
            report["attempts"] += 1
            proposal = proposal_for(node, "shallow_support")
            if proposal is not None:
                shallow.append(proposal)
        counts["passed"] = len(axes)
        closure = []
        if closure_slots >= 2:
            costs = dict(unary_attempts=0, anchor_fits=0, column_checks=0, binary_attempts=0, background_fits=0)
            backgrounds = {}
            def cubic_basis(col):
                z = (col - col[train].mean()) / (col[train].std() or 1.)
                return np.column_stack((z, z*z, z*z*z))
            def errors(design):
                beta = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
                return np.array([np.sum((y[ix] - design[ix] @ beta)**2) for ix in partitions])
            for node in self._closure_nodes(X[train], y[train], selected, closure_slots - 1, seen, costs):
                scope = set(node.input_indices)
                anchor = next((p for p in selected[:-1] if scope.isdisjoint(p.input_indices)), None)
                key = (anchor.node.signature if anchor.node is not None else anchor.name) if anchor else None
                if key not in backgrounds:
                    if sum(costs.values()) >= closure_slots - 1:
                        continue
                    design = np.column_stack((np.ones(len(y)), X))
                    if anchor is not None:
                        design = np.column_stack((design, cubic_basis(anchor.transform(X))))
                    backgrounds[key] = design, errors(design)
                    costs["background_fits"] += 1
                design, floor = backgrounds[key]
                if not np.all(floor > 0):
                    continue
                def readout(col):
                    loss = errors(np.column_stack((design, cubic_basis(col))))
                    return 1 - loss / sums, float(np.min(1 - loss / floor))
                proposal = proposal_for(node, "retained_closure", readout)
                if proposal is not None:
                    closure.append(proposal)
            report["retained_closure"] = dict(costs, spent=sum(costs.values()), reserved=closure_slots,
                                               passed=len(closure))
        sliced = []
        if sliced_context and sliced_slots >= 3:
            sliced, sliced_report = self._sliced_proposals(
                X, y, train, partitions, sums, names, seen, sliced_slots, sliced_context)
            report["sliced_index"] = sliced_report
        weighted = []
        if weighted_slots:
            costs = dict(projection_fits=0, terminal_attempts=0)
            for node in self._cheap_weighted_nodes(weighted_supports, y[train], weighted_slots, seen, costs):
                proposal = proposal_for(node, "weighted_index")
                if proposal is not None:
                    weighted.append(proposal)
            report["weighted_index"] = dict(costs, budget=weighted_slots, spent=sum(costs.values()),
                                            passed=len(weighted))
        pool = axes + shallow + partners + closure + sliced + weighted
        report["passed"] = len(pool)
        report["shallow_passed"] = len(shallow)
        def finish_nuisance_archive():
            if kernel_seed is not None:
                from ._kernel_archive import archive_nuisance_blocks
                archive_nuisance_blocks(self, X, y, train, partitions, names, seed,
                                        kernel_seed, (sliced_context or {}).get("beta"), report)

        if not pool:
            finish_nuisance_archive()
            return None
        # The original engine shortlist is frozen; retain new accepted nodes in the archive only.
        self._archive_output_proposals(pool, seed)
        def rank(p):
            return -p.improvement_score, -p.validation_score, p.depth, p.node.signature
        axes.sort(key=rank)
        shallow.sort(key=rank)
        shortlist = list(islice(_round_robin((axes, shallow)), 8))
        if partners:
            shortlist.append(min(partners, key=lambda p: (-p.improvement_score, -p.relevance_score, p.depth, p.node.signature)))
        if closure:
            shortlist.append(min(closure, key=rank))
        winner = self._conditional_challenger(X, y, train, partitions, sums, selected, shortlist, report)
        working = list(selected)
        if winner is not None:
            working[-1] = winner
        if closure:
            spent = (raw_cost + sum(counts[k] for k in ("terms", "background_fits", "omp_fits", "terminal_attempts"))
                     + partner_costs["spent"] + report["attempts"] + report["retained_closure"]["spent"]
                     + report["conditional_readouts"])
            extra = dict(budget=budget - sliced_slots - weighted_slots - spent, spent=0, training_factorizations=0, readouts=0)
            report["closure_slot"] = extra
            self._closure_replacement = self._compare_closure_slot(
                X, y, train, partitions, sums, working, sorted(closure, key=rank), winner is not None, extra,
            )
            if self._closure_replacement is not None:
                _, index, replacement = self._closure_replacement
                working[index] = replacement
        if ratio_enabled and sliced_context and "paid" in sliced_context:
            used = (raw_cost + report["attempts"] + report["conditional_readouts"]
                    + sum(counts[k] for k in ("terms","background_fits","omp_fits","terminal_attempts"))
                    + sum(report.get(k,{}).get("spent",0) for k in
                          ("anchor_partner","retained_closure","sliced_index","weighted_index","closure_slot")))
            allowance = min(128, max(0,budget-used))
            if allowance >= 10:
                known = {p.node.signature for p in self.proposals_ if p.node is not None}
                extra, receipt = self._sliced_proposals(X, y, train, partitions, sums, names, known,
                                                       allowance, sliced_context, ratio=True,
                                                       ratio_slot=(budget-used, {
                                                           p.node.signature if p.node is not None else p.name
                                                           for p in working}))
                receipt.update(previous_spent=used, paid_terms=len(sliced_context["paid"][0]))
                report["equal_response_ratio"] = receipt
                self._archive_output_proposals(extra, seed)
                remaining = budget - used - receipt["spent"]
                if extra and remaining >= 3:
                    slot = dict(budget=remaining, spent=0, training_factorizations=0, readouts=0, applied=False)
                    report["ratio_output_slot"] = slot
                    comparison = self._compare_closure_slot(X, y, train, partitions, sums, working,
                                                            sorted(extra, key=rank), False, slot)
                    if comparison is not None:
                        signature = comparison[2].node.signature
                        result = next(c["r2"] for c in slot["candidates"] if c["signature"] == signature)
                        baseline = np.array(slot["baseline_r2"])
                        gain = result - baseline
                        relative = gain / np.maximum(1-baseline, 1e-12)
                        slot.update(absolute=gain.tolist(), relative=relative.tolist())
                        if np.all(gain > 1e-6) and np.all(relative >= .15):
                            self._ratio_replacement = comparison
                            slot["applied"] = True
            remaining = budget - used - sum(report.get(k, {}).get("spent", 0)
                                            for k in ("equal_response_ratio", "ratio_output_slot"))
            if remaining >= 4 and self.config.enable_parameterized_symmetry:
                keys = ("affine_denominator", "equal_response_fit", "profile_step", "terminal_fit")
                costs = dict.fromkeys(keys, 0)
                refined = self._refine_ratio_constant(
                    X, y, train, partitions, sums, names, sliced_context["beta"], costs)
                report["ratio_constant_refinement"] = dict(
                    costs, available=remaining, budget=4, spent=sum(costs[k] for k in keys),
                    passed=int(refined is not None))
                if refined is not None:
                    self._archive_output_proposals([refined], seed)
        finish_nuisance_archive()
        return winner

    @staticmethod
    def _compare_closure_slot(X, y, train, partitions, sums, working, ranked, protect_last, report):
        limit = min(4, report["budget"] - 2)
        if limit < 1 or len(working) <= int(protect_last):
            return None
        signatures = tuple(p.node.signature if p.node is not None else p.name for p in working)
        groups = {}
        for p in ranked:
            if p.node.signature in signatures:
                continue
            roots = groups.setdefault(tuple(p.input_indices), {})
            if len(roots) < 2:
                roots.setdefault(p.node.operator, p)
        pool = list(islice(_round_robin([roots.values() for roots in groups.values()]), limit))
        if not pool:
            return None

        def bounded(col):
            sizing = col[train]
            scale = sizing.std(axis=0)
            return ((np.clip(col, sizing.min(axis=0), sizing.max(axis=0)) - sizing.mean(axis=0))
                    / np.where(scale > 0, scale, 1.))

        def basis(proposal):
            z = bounded(proposal.transform(X))
            return np.column_stack((z, z*z, z*z*z))

        full = np.column_stack([np.ones(len(y)), bounded(X), *(basis(p) for p in working)])
        design = full[train]
        identity = np.eye(design.shape[1])
        inverse = np.linalg.solve(design.T @ design + identity * (1e-6 * len(train)), identity)
        beta = inverse @ (design.T @ y[train])

        def block(i):
            start = 1 + X.shape[1] + 3*i
            return slice(start, start+3)

        def contribution(i):
            g = block(i)
            return float(beta[g] @ np.linalg.solve(inverse[g, g], beta[g])), -i

        index = min(range(len(working) - int(protect_last)), key=contribution)
        def scores():
            weights = np.linalg.lstsq(full[train], y[train], rcond=None)[0]
            return 1 - np.array([np.sum((y[ix] - full[ix] @ weights)**2) for ix in partitions]) / sums

        ref = scores()
        report.update(training_factorizations=1, readouts=1, spent=2, index=index,
                      incumbent=signatures[index], baseline_r2=ref.tolist(), candidates=[])
        best, gain = None, 0.
        for p in pool:
            full[:, block(index)] = basis(p)
            result = scores()
            delta = float(np.min(result - ref))
            report["readouts"] += 1
            report["spent"] += 1
            report["candidates"].append(dict(signature=p.node.signature, r2=result.tolist()))
            if delta > gain:
                best, gain = p, delta
        if best is not None:
            report["challenger"] = best.node.signature
            return signatures, index, best
        return None

    @staticmethod
    def _conditional_challenger(X, y, train, partitions, sums, selected, pool, report, *, append=False):
        def standardize(col):
            scale = col[train].std(axis=0)
            return (col - col[train].mean(axis=0)) / np.where(scale > 0, scale, 1.)
        def basis(p):
            z = standardize(p.transform(X))
            return np.column_stack((z, z**2, z**3))
        keep = selected if append else selected[:-1]
        background = np.column_stack([np.ones(len(y)), standardize(X), *(basis(p) for p in keep)])
        def readout(p):
            design = background if p is None else np.column_stack((background, basis(p)))
            weights = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
            report["conditional_readouts"] += 1
            return 1 - np.array([np.sum((y[ix] - design[ix] @ weights)**2) for ix in partitions]) / sums
        current = None if append else selected[-1]
        incumbent = readout(current)
        report.update(incumbent=current.name if current else None, incumbent_r2=incumbent.tolist())
        best, best_gain = None, 0.
        for p in pool:
            result = readout(p)
            gain = float(np.min(result - incumbent))
            if gain > best_gain:
                best, best_gain = p, gain
                report.update(challenger=p.name, challenger_r2=result.tolist())
        return best

    def _score_singleton_output(self, X, y, train, build, verify):
        """Compare accepted singletons on the original partitions before the global cap."""
        cap = getattr(self, "_singleton_output_cap", None)
        if cap is None or not self.accepted_proposals_:
            return
        archive = [p for p in self.proposals_ if p.accepted]
        if len(archive) <= min(cap, len(self.accepted_proposals_)):
            return
        partitions = (build, verify)
        sums = np.array([np.sum((y[ix] - np.mean(y[ix]))**2) for ix in partitions])
        if not np.all(sums > 0):
            return  # Held-out R² is undefined for a constant target partition.

        scores = partial(self._cubic_scores, y=y, train=train, partitions=partitions, sums=sums)
        raw = np.max([scores(column) for column in X.T], axis=0)
        fitted = {}
        eligible = []
        for proposal in archive:
            signature = proposal.node.signature if proposal.node is not None else proposal.name
            if signature in fitted:
                continue
            column = proposal.transform(X)
            if not np.all(np.isfinite(column)):
                continue
            result = scores(column)
            if (np.min(result) >= self.config.composition_min_score
                    and np.min(result - raw) >= self.config.composition_min_improvement):
                eligible.append(signature)
            elif not proposal.selected_for_injection:
                continue
            fitted[signature] = result
        self._singleton_archive_eligible = eligible
        self._singleton_output_scores = raw, fitted

    def _selection_score(self, proposal: FeatureProposal) -> float:
        if proposal.feature_kind == "pairwise_symmetry":
            evidence = (
                0.55 * proposal.construction_score
                + 0.25 * proposal.relevance_score
                + 0.20 * proposal.stability_fraction
            )
        elif proposal.feature_kind in {
            "structural_invariant",
            "structural_anti_invariant",
        }:
            # Structural evidence is deliberately independent of incremental
            # surrogate gain.  An intermediate such as r² may only become
            # useful after an outer exp/polynomial is fitted.
            evidence = (
                0.55 * proposal.structural_score
                + 0.25 * proposal.validation_score
                + 0.20 * proposal.support_fraction
            )
        else:
            evidence = 0.7 * proposal.construction_score + 0.3 * max(
                proposal.improvement_score, 0.0
            )
        # Preserve a useful outer composition when the structural archive is
        # large: utility-backed recursive candidates rank ahead of structural
        # coordinates that are retained mainly for future reduction.
        kind_priority = {
            "recursive_composition": 2.0,
            "unary_composition": 1.8,
            "pairwise_symmetry": 1.2,
            "structural_invariant": 0.6,
            "structural_anti_invariant": 0.6,
            "feat_evolved": 1.0,
        }.get(proposal.feature_kind, 0.0)
        if not proposal.utility_gate:
            kind_priority = 0.0
        utility_priority = 0.35 if proposal.utility_gate else 0.0
        return (
            kind_priority
            + utility_priority
            + evidence
            - self.config.complexity_penalty * proposal.complexity
        )

    @staticmethod
    def _nonlinear_background(X, y, train):
        """Choose one dominant cubic from out-of-fold training predictions."""
        start = perf_counter()
        report = dict(removed=False, screening_fits=0, full_training_fits=0)
        halves = train[::2], train[1::2]
        best_score = -np.inf
        residual = y

        def design(col, fit):
            z = (col - col[fit].mean()) / max(col[fit].std(), 1e-12)
            return np.column_stack((np.ones(len(z)), z, z*z, z*z*z))

        if len(halves[1]):
            for index, col in enumerate(X.T):
                pred = np.empty_like(y)
                scores, gains = [], []
                for test, fit in (halves, halves[::-1]):
                    D = design(col, fit)
                    linear = D[test, :2] @ np.linalg.lstsq(D[fit, :2], y[fit], rcond=None)[0]
                    pred[test] = D[test] @ np.linalg.lstsq(D[fit], y[fit], rcond=None)[0]
                    base = np.sum((y[test] - y[fit].mean())**2)
                    cubic_loss = np.sum((y[test] - pred[test])**2)
                    linear_loss = np.sum((y[test] - linear)**2)
                    scores.append(float(1 - cubic_loss / base) if base > 0 else 0.)
                    gains.append(float((linear_loss - cubic_loss) / base) if base > 0 else 0.)
                    report["screening_fits"] += 2
                if min(scores) > best_score:
                    best_score = min(scores)
                    best_pred = pred
                    report.update(column=index, oof_r2=scores, oof_nonlinear_gain=gains)
        linear_scores = [score - gain for score, gain in
                         zip(report.get("oof_r2", ()), report.get("oof_nonlinear_gain", ()))]
        relative_gains = [gain / (1 - score) if 1 - score > np.finfo(float).eps else 0.
                          for score, gain in zip(linear_scores, report.get("oof_nonlinear_gain", ()))]
        report.update(linear_oof=linear_scores, relative_gain=relative_gains)
        relative_gate = bool(linear_scores) and min(linear_scores) >= .95 and min(relative_gains) >= .35
        if relative_gate or (best_score >= .60 and min(report["oof_nonlinear_gain"]) >= .05):
            variation = np.sum((y[train] - y[train].mean())**2)
            if np.sum((y[train] - best_pred[train])**2) > np.finfo(float).eps * variation:
                D = design(X[:, report["column"]], train)
                prediction = D @ np.linalg.lstsq(D[train], y[train], rcond=None)[0]
                prediction[train] = best_pred[train]
                residual = y - prediction
                report.update(removed=True, full_training_fits=1)
        report["seconds"] = perf_counter() - start
        return residual, report

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        variable_names: Sequence[str] | None = None,
    ) -> SurrogateFeatureEngineer:
        """Fit the surrogate and discover structural candidates."""

        self._validate_config(self.config)
        # A fit is a fresh search. Do not expose diagnostics from a previous fit
        # when the new configuration disables or skips those search branches.
        self._shallow_replacement = None
        self._closure_replacement = None
        self._ratio_replacement = None
        self._singleton_archive_eligible = ()
        self._singleton_output_scores = None
        self.parameter_search_report_ = []
        self.composition_search_layers_ = []
        if not self.config.enabled:
            self.surrogate_convergence_retries_ = ()
            self.proposals_: list[FeatureProposal] = []
            self.accepted_proposals_: list[FeatureProposal] = []
            self.decomposition_proposals_: list[DecompositionProposal] = []
            self.reduction_plan_: list[dict[str, Any]] = []
            self.feature_graph_ = {"raw_nodes": [], "derived_nodes": []}
            self.report_ = {"status": "disabled", "candidates": []}
            return self
        values = self._as_float_matrix(X)
        target = self._as_target(y, values.shape[0])
        names = list(variable_names or [f"x{i}" for i in range(values.shape[1])])
        if len(names) != values.shape[1] or len(set(names)) != len(names):
            raise ValueError("variable_names must be unique and match X columns")
        self.n_features_in_ = values.shape[1]
        self.variable_names_in_ = tuple(names)
        self.complexity_spec_ = self.complexity_spec or FeatureComplexitySpec.from_user(
            values.shape[1]
        )
        if len(self.complexity_spec_.variable_complexities) != values.shape[1]:
            raise ValueError(
                "complexity specification must match the number of input features"
            )
        self.dimension_spec_ = self.dimension_spec

        seed_rng = check_random_state(self.random_state)
        seed = int(seed_rng.randint(0, 2**31 - 1))
        train, holdout = train_test_split(
            np.arange(values.shape[0]),
            test_size=(
                self.config.construction_fraction + self.config.validation_fraction
            ),
            random_state=seed,
        )
        validation_share = self.config.validation_fraction / (
            self.config.construction_fraction + self.config.validation_fraction
        )
        construction, validation = train_test_split(
            holdout, test_size=validation_share, random_state=seed + 1
        )
        background = {}
        original_target = target
        if hasattr(self, "_assembly_context"):
            target, receipt = self._nonlinear_background(values, target, train)
            background["nonlinear_background"] = receipt
        projected = None
        subspace_report = {"replaced": False}
        fitted_models: list[Pipeline | _ProjectedSurrogate] = []
        model_validation_predictions: list[NDArray[np.float64]] = []
        model_validation_r2: list[float] = []
        model_seeds: list[int] = []
        convergence_retries: list[int] = []
        for model_index in range(self.config.surrogate_ensemble_size):
            model_seed = seed + 7919 * model_index
            width = int(np.ceil(np.sqrt(values.shape[1])))
            if (model_index == 2 and self.config.surrogate_ensemble_size == 3 and width >= 4
                    and self.config.surrogate_stability_min_fraction > 1/3
                    and self.config.enable_pairwise_symmetry and self.config.max_candidate_pairs > 0
                    and (self.dimension_spec_ is None or self.dimension_spec_.policy == "ignore")
                    and all(score < self.config.surrogate_min_r2 for score in model_validation_r2)):
                evidence = self._training_moment_evidence(values[train], target[train])
                columns = tuple(sorted(np.argsort(-np.asarray(evidence), kind="stable")[:width].tolist()))
                projected = _ProjectedSurrogate(
                    self._fit_surrogate(values[train][:, columns], target[train], model_seed), columns,
                )
                model = projected
                subspace_report.update(replaced=True, slot=3, seed=model_seed, columns=list(columns))
            else:
                model = self._fit_surrogate(values[train], target[train], model_seed)
            convergence_retries.append(self._last_surrogate_retry_count)
            validation_prediction = np.asarray(
                model.predict(values[validation]), dtype=float
            )
            fitted_models.append(model)
            model_validation_predictions.append(validation_prediction)
            model_validation_r2.append(
                float(r2_score(target[validation], validation_prediction))
            )
            model_seeds.append(model_seed)
        good_model_indices = [
            index
            for index, score in enumerate(model_validation_r2)
            if fitted_models[index] is not projected and np.isfinite(score) and score >= self.config.surrogate_min_r2
        ]
        quality_fraction = len(good_model_indices) / len(fitted_models)
        baseline_r2 = float(np.mean(model_validation_r2))
        self.surrogates_ = fitted_models
        self.surrogate_ = fitted_models[0]
        self.surrogate_r2_ = baseline_r2
        self.surrogate_validation_scores_ = tuple(model_validation_r2)
        self.surrogate_convergence_retries_ = tuple(convergence_retries)
        candidate_budgets = self._candidate_budgets()
        if quality_fraction < self.config.surrogate_stability_min_fraction:
            cap = min(getattr(self, "_singleton_output_cap", 0), self.config.max_generated_features)
            split_context = {} if cap and self.config.enable_recursive_composition else None
            context = None
            if projected is not None:
                build_r2 = float(r2_score(target[construction], projected.predict(values[construction])))
                validation_r2 = model_validation_r2[-1]
                qualified = min(build_r2, validation_r2) >= self.config.surrogate_min_r2
                subspace_report.update(construction_r2=build_r2, validation_r2=validation_r2, qualified=qualified)
                context = {} if qualified else None
            extension_report = {}
            kernel_enabled = (hasattr(self, "_assembly_context") and self.config.enable_recursive_composition
                              and {"add", "mul"}.issubset(self._composition_operator_pool()))
            reduction = min(112, max(0, candidate_budgets["composition"] - 128)) if kernel_enabled else 0
            paid_words = None
            if (reduction and candidate_budgets["structural"] and values.shape[1] >= 6
                    and self.config.max_composition_depth >= 3
                    and {"add", "sub", "mul"}.issubset(self._composition_operator_pool())
                    and not background["nonlinear_background"].get("removed")
                    and (self.dimension_spec_ is None or self.dimension_spec_.policy == "ignore")):
                from ._variance_partner import PaidWords
                paid_words = PaidWords(values, train)
            observed, tested = self._observed_structural_candidates(
                values, target, train, construction, validation, names,
                candidate_budgets["structural"], candidate_budgets["composition"] - reduction,
                ordinary_handoff_slots=4 if reduction else 0, paid_words=paid_words,
                allow_residual_donor=context is None,
                extension_report=extension_report, subspace_context=(context if context is not None else split_context),
            )
            ratios, ratio_report = self._observed_shifted_ratio(
                values, target, train, construction, validation, names, observed,
                min(candidate_budgets["pairwise"], self.config.max_parameterized_candidates),
                min(candidate_budgets["pairwise"], candidate_budgets["composition"] // 8),
            )
            observed.extend(ratios)
            if context is not None:
                available = candidate_budgets["pairwise"] - ratio_report["readouts"]
                observed.extend(self._subspace_proposal(
                    projected, context, values, target, construction, validation, names,
                    model_seeds[-1], available, subspace_report,
                ))
                remaining = max(0, available - subspace_report["pair_probes"] - subspace_report["new_attempts"])
                compact_budget = min(128, remaining)
                if context and compact_budget >= 2:
                    compact = {"budget": compact_budget, "added": False}
                    structural = min(self.config.max_structural_candidates, compact_budget // 2)
                    composition = min(self.config.max_composition_candidates, compact_budget - compact_budget // 2)
                    if structural + composition == 128 and hasattr(self, "_assembly_context"):
                        candidate, receipt = self._residual_compact_split(
                            values, original_target, train, (construction, validation), names, observed, compact_budget)
                        spent = sum(receipt["costs"].values())
                        receipt["spent"] = spent
                        compact["residual_split"] = receipt
                        if candidate is not None:
                            self._assembly_context["residual_split"] = candidate, seed
                        # Preserve the original structural prefix before taking any extensions.
                        structural = min(structural, compact_budget-spent)
                        composition = min(composition, compact_budget-spent-structural)
                    context["seen"].update(p.node.signature for p in observed if p.node is not None)
                    pool, scored = self._observed_structural_candidates(
                        values, target, train, construction, validation, names,
                        structural, composition,
                        allowed_indices=projected.columns, reuse_context=context, extension_report=compact,
                        paid_words=paid_words,
                    )
                    compact.update(scored=scored, passed=len(pool))
                    if "residual_split" in compact:
                        compact["original_budget"] = structural + composition
                        compact["spent"] = (compact["residual_split"]["spent"]
                                            + compact.get("structure_attempts", 0)
                                            + compact.get("composition_attempts", 0))
                    if pool:
                        winner = max(pool, key=self._selection_score)
                        observed.append(winner)
                        compact.update(added=True, signature=winner.node.signature, name=winner.name)
                    subspace_report["compact"] = compact
            split_context = context if context is not None else split_context
            split_report = {"attempts": 0, "passed": 0}
            pair_remaining = (candidate_budgets["pairwise"] - ratio_report["readouts"]
                              - subspace_report.get("pair_probes", 0) - subspace_report.get("new_attempts", 0)
                              - subspace_report.get("compact", {}).get("budget", 0))
            sliced_enabled = (cap and not subspace_report.get("qualified", False)
                              and self.config.enable_recursive_composition
                              and self.config.enable_parameterized_symmetry
                              and {"add", "mul"}.issubset(self._composition_operator_pool()))
            if cap and self.config.enable_recursive_composition and split_context and len(observed) < cap:
                budget = min(256, pair_remaining, self.config.max_composition_candidates)
                if sliced_enabled and budget >= 224:
                    split_report["original_budget"] = budget
                    budget = max(128, budget - 128)
                if budget > 0:
                    split_report["budget"] = budget
                    winner = self._split_nominee(values, target, train, observed, split_context,
                                                 budget, split_report)
                    if winner is not None:
                        split_report["signature"] = winner.node.signature
                        observed.append(winner)
            self._store_candidates(observed, [], names, seed)
            compact = subspace_report.get("compact", {})
            if compact.get("added"):
                compact["engine_selected"] = any(p.node.signature == compact["signature"]
                                                 for p in self.accepted_proposals_)
            self.report_ = {
                **background,
                "status": "observed_structure" if observed else "surrogate_quality_insufficient",
                "observed_candidates_tested": tested,
                "support_split": split_report,
                "projected_surrogate": subspace_report,
                "observed_extension_counts": extension_report,
                "observed_shifted_ratio": ratio_report,
                "surrogate_r2": baseline_r2,
                "surrogate_validation_r2": model_validation_r2,
                "surrogate_quality_fraction": quality_fraction,
                "surrogate_convergence_retries": convergence_retries,
                "candidate_budget": self.config.max_total_candidates,
                "candidate_budgets": candidate_budgets,
                "structural_gate_count": 0,
                "utility_gate_count": len(observed),
                "selected_count": len(self.accepted_proposals_),
                "candidates": [p.to_record() for p in self.proposals_],
                "feature_graph": self.feature_graph_,
                "reduction_plan": self.reduction_plan_,
                "separability": [],
            }
            self._score_singleton_output(values, target, train, construction, validation)
            if hasattr(self, "_assembly_context"):
                balance = pair_remaining - split_report["attempts"]
                reserve = min(128, max(0, balance)) if len(self.accepted_proposals_) >= cap else 0
                allowance = min(128, balance-reserve, self.config.max_composition_candidates,
                                self.config.max_total_candidates-len(self.proposals_)-reserve)
                if sliced_enabled and allowance >= 64:
                    partitions = (construction, validation)
                    sums = np.array([np.sum((target[ix]-target[ix].mean())**2) for ix in partitions])
                    seen = {p.node.signature for p in self.proposals_ if p.node is not None}
                    if split_context:
                        seen.update(split_context["seen"])
                    sliced, receipt = self._sliced_proposals(values, target, train, partitions, sums, names,
                                                             seen, allowance, paid_words=paid_words)
                    receipt.update(pair_budget=candidate_budgets["pairwise"], pair_before_split=pair_remaining,
                                   ratio_readouts=ratio_report["readouts"],
                                   projected_pair_probes=subspace_report.get("pair_probes", 0),
                                   projected_attempts=subspace_report.get("new_attempts", 0),
                                   compact_budget=compact.get("budget", 0),
                                   split_attempts=split_report["attempts"], partner_reserved=reserve)
                    self.report_["weak_sliced_index"] = receipt
                    self._archive_output_proposals(sliced, seed)
                    balance -= receipt["spent"]
                if reduction:
                    if extension_report.get("ordinary", {}).get("residual_funded") and "residual_split" not in self._assembly_context:
                        self._assembly_context["late_residual_split"] = (partial(
                            self._residual_compact_split, values, original_target, train,
                            (construction, validation), names, assembled=True), seed)
                        self._assembly_context["compare_late_split"] = partial(
                            self._late_split_output_slot, values, original_target, train, (construction, validation))
                    from ._kernel_archive import archive_kernel_blocks
                    self._assembly_context["archive"] = partial(
                        archive_kernel_blocks, self, values, target, train, (construction, validation),
                        names, seed, self._assembly_context.get("kernel_seed", seed), reduction,
                        paid_words=paid_words, assembly_context=self._assembly_context)
                self._assembly_context["select"] = partial(
                    self._shallow_output, values, target, train, construction, validation, names, seed,
                    pair_balance=balance,
                )
            return self

        models = [fitted_models[index] for index in good_model_indices]
        construction_predictions = [
            np.asarray(model.predict(values[construction]), dtype=float)
            for model in models
        ]
        validation_predictions = [
            model_validation_predictions[index] for index in good_model_indices
        ]

        raw_importance = np.mean(
            [
                permutation_importance(
                    model,
                    values[construction],
                    target[construction],
                    n_repeats=3,
                    random_state=seed + model_index,
                ).importances_mean
                for model_index, model in enumerate(models)
            ],
            axis=0,
        )
        raw_importance = np.maximum(np.asarray(raw_importance, dtype=float), 0.0)
        relevance = raw_importance / max(float(np.max(raw_importance)), 1e-12)
        normalized_importance = raw_importance / max(float(np.sum(raw_importance)), 1e-12)
        lower, upper = self._support_bounds(values)
        gradient_evidence, gradient_relations = self._gradient_structure_evidence(
            models[0], values[construction], values[validation], lower, upper
        )
        pair_support = {} if hasattr(self, "_assembly_context") and self.config.enable_structural_basis else None
        overlap_report = {} if pair_support is not None else None
        pairwise = self._pairwise_candidates(
            models,
            values[construction],
            values[validation],
            values,
            construction_predictions,
            validation_predictions,
            relevance,
            names,
            seed,
            lower,
            upper,
            candidate_budget=candidate_budgets["pairwise"],
            pair_support=pair_support, structural_budget=candidate_budgets["structural"],
            overlap_report=overlap_report,
        )
        stored = len(pair_support) if pair_support is not None else 0
        structural = self._structural_basis_candidates(
            values[construction],
            values,
            target[construction],
            values[validation],
            target[validation],
            names,
            gradient_evidence,
            candidate_budget=candidate_budgets["structural"],
            relevance=relevance,
            pair_context=(pair_support, construction, validation) if pair_support is not None else None,
        )
        support_hits = stored - len(pair_support) if pair_support is not None else 0
        del pair_support
        # Structural reductions are generated before recursive composition so
        # accepted intermediates (e.g. r²) can become inputs to an outer
        # transform (e.g. sin(r²)).
        compositions = self._composition_candidates(
            values[construction],
            values,
            target[construction],
            values[validation],
            target[validation],
            names,
            [*pairwise, *structural],
            candidate_budget=candidate_budgets["composition"],
        )
        decompositions = self._separability_candidates(
            models[0], values[construction], normalized_importance, seed_rng
        )
        proposals = pairwise + compositions + structural
        slots = min(
            self.config.max_parameterized_candidates - sum(p.parameter is not None for p in pairwise),
            candidate_budgets["pairwise"] - len(pairwise),
            self.config.max_total_candidates - len(proposals) - getattr(self, "_assembly_context", {}).get("closure_slots", 0)
            - getattr(self, "_assembly_context", {}).get("sliced_slots", 0)
            - getattr(self, "_assembly_context", {}).get("weighted_slots", 0),
        )
        weighted, weighted_report = self._observed_weighted_pairs(
            values, target, train, construction, validation, names, structural, pairwise,
            slots, candidate_budgets["composition"] // 8,
        )
        proposals.extend(weighted)
        axis, axis_report = self._observed_weighted_axis(
            values, target, train, construction, validation, names, structural, proposals,
            slots - len(weighted), weighted_report,
        )
        proposals.extend(axis)
        ratios, ratio_report = self._observed_shifted_ratio(
            values, target, train, construction, validation, names, proposals,
            slots - len(weighted) - len(axis),
            weighted_report["readout_budget"] - weighted_report["readouts"] - axis_report["readouts"],
            weighted_report.get("raw_holdout_r2"),
        )
        proposals.extend(ratios)
        self._store_candidates(proposals, decompositions, names, seed)
        records = [proposal.to_record() for proposal in self.proposals_]
        self.report_ = {
            **background,
            "status": "ok",
            "observed_weighted_pairs": weighted_report,
            "observed_shifted_ratio": ratio_report,
            "observed_weighted_axis": axis_report,
            "algorithm": "ai_feynman_inspired_feature_construction_v6",
            "composition_operators": list(self._composition_operator_pool()),
            "power_exponents": [float(value) for value in self.config.power_exponents],
            "surrogate_r2": baseline_r2,
            "surrogate_validation_r2": model_validation_r2,
            "surrogate_convergence_retries": convergence_retries,
            "surrogate_quality_fraction": quality_fraction,
            "surrogate_ensemble_size": len(fitted_models),
            "accepted_surrogate_count": len(models),
            "model_seeds": model_seeds,
            "perturbation_scales": list(self.config.perturbation_scales),
            "split_sizes": {
                "train": len(train),
                "construction": len(construction),
                "validation": len(validation),
            },
            "candidate_count": len(self.proposals_),
            "accepted_count": len(self.accepted_proposals_),
            "structural_gate_count": sum(
                bool(proposal.structural_gate) for proposal in self.proposals_
            ),
            "utility_gate_count": sum(
                bool(proposal.utility_gate) for proposal in self.proposals_
            ),
            "selected_count": len(self.accepted_proposals_),
            "candidate_budget": self.config.max_total_candidates,
            "candidate_budgets": candidate_budgets,
            "accepted_archive_count": sum(
                bool(proposal.accepted) for proposal in self.proposals_
            ),
            "feature_graph": self.feature_graph_,
            "candidates": records,
            "pairwise_symmetries": [
                record for record in records if record["feature_kind"] == "pairwise_symmetry"
            ],
            "parameterized_symmetries": [
                record for record in records if record["parameter"] is not None
            ],
            "parameter_search": self.parameter_search_report_,
            "unary_compositions": [
                record for record in records if record["feature_kind"] == "unary_composition"
            ],
            "recursive_compositions": [
                record
                for record in records
                if record["feature_kind"] == "recursive_composition"
            ],
            "structural_candidates": [
                record
                for record in records
                if record["feature_kind"]
                in {"structural_invariant", "structural_anti_invariant"}
            ],
            "gradient_structure": gradient_relations,
            "gradient_probe_enabled": self.config.enable_gradient_probes,
            "composition_search": self.composition_search_layers_,
            "separability": [proposal.to_record() for proposal in decompositions],
            "accepted_decomposition_count": sum(
                proposal.accepted for proposal in decompositions
            ),
            "reduction_path": [
                {
                    "name": proposal.name,
                    "expression": proposal.expression,
                    "depth": proposal.depth,
                    "input_indices": proposal.input_indices,
                }
                for proposal in self.accepted_proposals_
            ],
            "reduction_plan": self.reduction_plan_,
            "limitations": [
                "separability_is_diagnostic_only",
                "no_recursive_mysrcore_invocation",
                "empirical_formula_mode_only_at_regressor_level",
                "non_integer_parameterized_powers_require_positive_base",
                "validation_split_is_internal_not_external_test_data",
            ],
        }
        self._score_singleton_output(values, target, train, construction, validation)
        if hasattr(self, "_assembly_context"):
            if overlap_report is not None:
                self.report_["pairwise_overlap_pruning"] = overlap_report
            self.report_["pair_structural_support_cache"] = {
                "stored": stored, "hits": support_hits,
                "support_requests_saved": 3 * support_hits,
            }
            self._assembly_context["select"] = partial(
                self._shallow_output, values, target, train, construction, validation, names, seed,
                closure_slots=self._assembly_context.get("closure_slots", 0),
                sliced_slots=self._assembly_context.get("sliced_slots", 0),
                weighted_slots=self._assembly_context.get("weighted_slots", 0),
                kernel_seed=self._assembly_context.get("kernel_seed"),
            )
        return self

    def _store_candidates(self, proposals, decompositions, names, seed):
        if len(proposals) > self.config.max_total_candidates:
            # Keep the bounded archive deterministic while preferring accepted
            # structural evidence and useful compositions over rejected noise.
            proposals = sorted(
                proposals,
                key=lambda proposal: (
                    bool(proposal.accepted),
                    self._selection_score(proposal),
                    -proposal.complexity,
                    proposal.name,
                ),
                reverse=True,
            )[: self.config.max_total_candidates]
        selected = sorted(
            (proposal for proposal in proposals if proposal.accepted),
            key=self._selection_score,
            reverse=True,
        )[: self.config.max_generated_features]
        selected_signatures = {
            proposal.node.signature if proposal.node is not None else proposal.name
            for proposal in selected
        }
        self.proposals_ = [
            replace(
                proposal,
                selected_for_injection=(
                    proposal.accepted
                    and (
                        proposal.node.signature
                        if proposal.node is not None
                        else proposal.name
                    )
                    in selected_signatures
                ),
                selection_reason=(
                    "selected"
                    if proposal.accepted
                    and (
                        proposal.node.signature
                        if proposal.node is not None
                        else proposal.name
                    ) in selected_signatures
                    else (
                        "generated_feature_budget"
                        if proposal.accepted
                        else proposal.rejection_reason
                    )
                ),
                rejection_reason=(
                    "generated_feature_budget"
                    if proposal.accepted
                    and (
                        proposal.node.signature
                        if proposal.node is not None
                        else proposal.name
                    )
                    not in selected_signatures
                    else proposal.rejection_reason
                ),
            )
            for proposal in proposals
        ]
        self.accepted_proposals_ = [
            proposal
            for proposal in self.proposals_
            if proposal.selected_for_injection
        ]
        self.decomposition_proposals_ = decompositions
        self.reduction_plan_ = [
            {
                "signature": proposal.node.signature if proposal.node else proposal.name,
                "name": proposal.name,
                "expression": proposal.expression,
                "relation_kind": proposal.relation_kind,
                "input_indices": proposal.input_indices,
                "depth": proposal.depth,
                "complexity": proposal.complexity,
            }
            for proposal in self.accepted_proposals_
        ]
        # Keep a serializable structural graph alongside the replayable column
        # list.  Downstream recursive planners can consume this without
        # re-running the surrogate, while older callers continue to use the
        # accepted proposal API unchanged.
        self.feature_graph_ = {
            "raw_nodes": [
                {"index": index, "name": names[index]}
                for index in range(len(names))
            ],
            "derived_nodes": [self._derived_record(proposal, seed) for proposal in self.proposals_],
        }

    @staticmethod
    def _derived_record(proposal, seed):
        return {
            "name": proposal.name,
            "expression": proposal.expression,
            "signature": proposal.node.signature if proposal.node else proposal.name,
            "relation_kind": proposal.relation_kind,
            "feature_kind": proposal.feature_kind,
            "input_indices": proposal.input_indices,
            "accepted": proposal.accepted,
            "gates": {
                "structural": proposal.structural_gate,
                "utility": proposal.utility_gate,
            },
            "selected_for_injection": proposal.selected_for_injection,
            "structural_score": proposal.structural_score,
            "evidence": {
                "construction": proposal.construction_score,
                "validation": proposal.validation_score,
                "improvement": proposal.improvement_score,
                "stability": proposal.stability_fraction,
            },
            "support_fraction": proposal.support_fraction,
            "complexity": proposal.complexity,
            "provenance": {
                "engine": "surrogate_engine",
                "seed": seed,
                "construction_score": proposal.construction_score,
                "validation_score": proposal.validation_score,
                "rejection_reason": proposal.rejection_reason,
            },
        }

    def transform(self, X: Any) -> NDArray[np.float64]:
        """Replay accepted candidates on new data."""

        if not hasattr(self, "n_features_in_"):
            raise RuntimeError("SurrogateFeatureEngineer must be fitted before transform")
        values = self._as_transform_matrix(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X does not match the fitted feature shape")
        if not self.accepted_proposals_:
            return values
        columns = [values]
        for proposal in self.accepted_proposals_:
            columns.append(proposal.transform(values).reshape(-1, 1))
        transformed = np.column_stack(columns)
        if not np.all(np.isfinite(transformed)):
            raise ValueError("accepted feature replay produced non-finite values")
        return transformed

    def get_feature_names_out(self) -> list[str]:
        if not hasattr(self, "variable_names_in_"):
            raise RuntimeError("SurrogateFeatureEngineer must be fitted first")
        return list(self.variable_names_in_) + [
            proposal.name for proposal in self.accepted_proposals_
        ]

    def get_feature_graph(self) -> dict[str, Any]:
        """Return the serializable raw/derived feature graph diagnostics."""

        if not hasattr(self, "feature_graph_"):
            raise RuntimeError("SurrogateFeatureEngineer must be fitted first")
        return {
            "raw_nodes": list(self.feature_graph_["raw_nodes"]),
            "derived_nodes": list(self.feature_graph_["derived_nodes"]),
        }

    def get_reduction_plan(self) -> list[dict[str, Any]]:
        """Return accepted AFE reductions in deterministic execution order."""

        if not hasattr(self, "reduction_plan_"):
            raise RuntimeError("SurrogateFeatureEngineer must be fitted first")
        return [dict(item) for item in self.reduction_plan_]
