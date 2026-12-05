"""Lightweight FEAT-like evolutionary representation learning for MySR.

This is an independent Apache-2.0 implementation informed by the published FEAT
method and its public documentation. It does not copy, import, or vendor source
code from the GNU GPLv3-licensed official FEAT implementation.

The defining unit of search is a bundle of replayable expression trees. A Ridge
regressor evaluates each bundle, epsilon-lexicase uses per-case errors for parent
selection, and non-dominated error-complexity sorting controls survival.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from itertools import chain, islice
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import Ridge  # type: ignore
from sklearn.model_selection import train_test_split  # type: ignore
from sklearn.pipeline import Pipeline  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore
from sklearn.utils import check_random_state  # type: ignore

from .exponent_policy import ExponentPolicy, allows_feature_node
from .feature_engineering import (
    FEATEngineConfig,
    FeatureComplexitySpec,
    FeatureDimensionSpec,
    FeatureEngineeringConfig,
    FeatureNode,
    FeatureProposal,
    SurrogateFeatureEngineer,
)


@dataclass(frozen=True)
class FeatureBundleProposal:
    """A jointly evaluated set of evolved feature expressions."""

    nodes: tuple[FeatureNode, ...] = field(repr=False, compare=False)
    names: tuple[str, ...]
    expressions: tuple[str, ...]
    downstream_columns: tuple[str, ...]
    construction_nmse: float
    validation_nmse: float
    baseline_validation_nmse: float
    improvement_score: float
    complexity: float
    generation: int
    coefficients: tuple[float, ...]
    accepted: bool
    rejection_reason: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "expressions": list(self.expressions),
            "downstream_columns": list(self.downstream_columns),
            "construction_nmse": self.construction_nmse,
            "validation_nmse": self.validation_nmse,
            "baseline_validation_nmse": self.baseline_validation_nmse,
            "improvement_score": self.improvement_score,
            "complexity": self.complexity,
            "generation": self.generation,
            "coefficients": list(self.coefficients),
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason,
        }


@dataclass
class _BundleIndividual:
    nodes: tuple[FeatureNode, ...]
    generation: int
    construction_nmse: float = float("inf")
    validation_nmse: float = float("inf")
    complexity: float = 0.0
    coefficients: tuple[float, ...] = ()
    per_case_errors: NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=float), repr=False
    )
    rejection_reason: str | None = None

    @property
    def signature(self) -> tuple[str, ...]:
        return tuple(sorted(node.signature for node in self.nodes))


def _raw_generated_duplicate(matrix, raw_count, threshold):
    """Reject raw/generated duplicates without computing unused raw/raw pairs."""

    def legacy():
        correlation = np.asarray(np.corrcoef(matrix, rowvar=False), dtype=float)
        cross = np.abs(correlation[:raw_count, raw_count:])
        return bool(np.any(np.isfinite(cross) & (cross >= threshold)))

    rows = matrix.shape[0]
    if raw_count <= 16 or rows < 4:
        return legacy()
    # Preserve the original operation at ill-conditioned inputs and at the
    # decision boundary. Ordinary small-input searches also use it unchanged.
    with np.errstate(all="ignore"):
        centered = matrix - np.mean(matrix, axis=0)
        norms = np.linalg.norm(centered, axis=0)
        scales = np.max(np.abs(matrix), axis=0)
        spread = norms / np.sqrt(rows)
        ratios = scales / spread
        stable = bool(
            np.isfinite(norms).all()
            and np.all(norms > 0)
            and np.isfinite(ratios).all()
            and np.max(ratios) <= 1.0e6
        )
        if stable:
            gamma = rows * np.finfo(float).eps
            radius = (
                128.0 * gamma / (1.0 - gamma) * max(1.0, float(np.max(ratios))) ** 2
            )
            stable = bool(np.isfinite(radius) and radius < 1.0e-3)
        if stable:
            cross = centered[:, :raw_count].T @ centered[:, raw_count:]
            cross /= norms[:raw_count, None]
            cross /= norms[None, raw_count:]
            np.clip(cross, -1.0, 1.0, out=cross)
            magnitudes = np.abs(cross)
            stable = bool(
                np.isfinite(cross).all()
                and np.all(np.abs(magnitudes - threshold) > radius)
            )
    if not stable:
        return legacy()
    return bool(np.any(magnitudes >= threshold))



class FEATLikeFeatureEngineer:
    """Evolve compact bundles of interpretable features for a downstream Ridge."""

    def __init__(
        self,
        config: FEATEngineConfig | None = None,
        *,
        random_state: int | np.random.RandomState | None = None,
        complexity_spec: FeatureComplexitySpec | None = None,
        dimension_spec: FeatureDimensionSpec | None = None,
        exponent_policy: ExponentPolicy | None = None,
    ) -> None:
        self.config = config or FEATEngineConfig()
        self.random_state = random_state
        self.complexity_spec = complexity_spec
        self.dimension_spec = dimension_spec
        self.exponent_policy = exponent_policy
        self.report_: dict[str, Any]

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

    @staticmethod
    def _validate_config(config: FEATEngineConfig) -> None:
        binary_allowed = {"add", "sub", "mul", "div", "normalized_sub"}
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
        if not set(config.binary_operators).issubset(binary_allowed):
            raise ValueError(
                "FEAT-like binary_operators contains an unsupported operator"
            )
        if not set(config.unary_operators).issubset(unary_allowed):
            raise ValueError(
                "FEAT-like unary_operators contains an unsupported operator"
            )
        positive_integer_fields = {
            "population_size": config.population_size,
            "generations": config.generations,
            "max_evaluations": config.max_evaluations,
            "max_depth": config.max_depth,
            "max_bundle_size": config.max_bundle_size,
            "max_generated_features": config.max_generated_features,
            "max_seed_nodes": config.max_seed_nodes,
            "seed_max_terms": getattr(config, "seed_max_terms", 3),
            "seed_screen_budget": getattr(config, "seed_screen_budget", 256),
            "proxy_max_terms": getattr(config, "proxy_max_terms", 3),
            "proxy_max_complexity": getattr(config, "proxy_max_complexity", 18),
        }
        proxy_model = getattr(config, "proxy_model", "ridge")
        if not isinstance(proxy_model, str):
            raise TypeError("proxy_model must be a string")
        if proxy_model not in {"ridge", "sparse_affine"}:
            raise ValueError("proxy_model must be 'ridge' or 'sparse_affine'")
        trig_budget = getattr(config, "parameterized_trig_budget", 0)
        if not isinstance(trig_budget, int) or isinstance(trig_budget, bool):
            raise TypeError("parameterized_trig_budget must be an integer")
        if trig_budget < 0:
            raise ValueError("parameterized_trig_budget must be non-negative")
        pair_budget = getattr(config, "parameterized_trig_pair_budget", 0)
        if not isinstance(pair_budget, int) or isinstance(pair_budget, bool):
            raise TypeError("parameterized_trig_pair_budget must be an integer")
        if pair_budget < 0:
            raise ValueError("parameterized_trig_pair_budget must be non-negative")
        curve_budget = getattr(config, "parameterized_curve_budget", 0)
        if not isinstance(getattr(config, "parameterized_curve_interactions", False), bool):
            raise TypeError("parameterized_curve_interactions must be a boolean")
        if not isinstance(curve_budget, int) or isinstance(curve_budget, bool):
            raise TypeError("parameterized_curve_budget must be an integer")
        if curve_budget < 0:
            raise ValueError("parameterized_curve_budget must be non-negative")
        curve_families = getattr(config, "parameterized_curve_families", None)
        if curve_families is not None:
            if not isinstance(curve_families, (tuple, list)):
                raise TypeError("parameterized_curve_families must be a tuple, list, or None")
            if any(not isinstance(family, str) for family in curve_families):
                raise TypeError("parameterized_curve_families must contain strings")
            if any(family not in {"exp", "reciprocal", "log_abs"} for family in curve_families):
                raise ValueError("parameterized_curve_families supports exp, reciprocal, or log_abs")
            if len(set(curve_families)) != len(curve_families):
                raise ValueError("parameterized_curve_families must not contain duplicates")
        if not isinstance(getattr(config, "seed_search", False), bool):
            raise TypeError("seed_search must be a boolean")
        seed_layout = getattr(config, "seed_layout", "legacy")
        if not isinstance(seed_layout, str):
            raise TypeError("seed_layout must be a string")
        if seed_layout not in {
            "legacy",
            "balanced",
            "round_robin",
            "screened",
            "screened_interleaved",
            "screened_global",
        }:
            raise ValueError(
                "seed_layout must be 'legacy', 'balanced', 'round_robin', "
                "'screened', 'screened_interleaved' or 'screened_global'"
            )
        if seed_layout == "screened_global" and proxy_model != "sparse_affine":
            raise ValueError("screened_global requires proxy_model='sparse_affine'")
        for name, value in positive_integer_fields.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be positive")
        if config.population_size < 4:
            raise ValueError("population_size must be at least 4")
        if config.max_evaluations < config.population_size:
            raise ValueError("max_evaluations must be at least population_size")
        evolution_reserve = getattr(config, "evolution_reserve", 0)
        if not isinstance(evolution_reserve, int) or isinstance(
            evolution_reserve, bool
        ):
            raise TypeError("evolution_reserve must be an integer")
        if (
            not 0
            <= evolution_reserve
            <= config.max_evaluations - config.population_size
        ):
            raise ValueError(
                "evolution_reserve must be non-negative and leave population_size initial evaluations"
            )
        if not 0.0 < config.construction_fraction < 0.5:
            raise ValueError("construction_fraction must be in (0, 0.5)")
        if not 0.0 < config.validation_fraction < 0.5:
            raise ValueError("validation_fraction must be in (0, 0.5)")
        if config.construction_fraction + config.validation_fraction >= 0.8:
            raise ValueError(
                "construction and validation fractions leave too little training data"
            )
        rates: dict[str, float] = {
            "crossover_rate": config.crossover_rate,
            "mutation_rate": config.mutation_rate,
        }
        for rate_name, rate_value in rates.items():
            if not 0.0 <= rate_value <= 1.0:
                raise ValueError(f"{rate_name} must be in [0, 1]")
        if config.ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be non-negative")
        if config.min_validation_improvement < 0.0:
            raise ValueError("min_validation_improvement must be non-negative")
        if config.max_abs_value <= 0.0 or not np.isfinite(config.max_abs_value):
            raise ValueError("max_abs_value must be a positive finite number")
        if config.min_feature_std < 0.0 or not np.isfinite(config.min_feature_std):
            raise ValueError("min_feature_std must be a finite non-negative number")
        if config.complexity_tiebreak < 0.0 or not np.isfinite(
            config.complexity_tiebreak
        ):
            raise ValueError("complexity_tiebreak must be a finite non-negative number")
        if not 0.0 < config.duplicate_correlation <= 1.0:
            raise ValueError("duplicate_correlation must be in (0, 1]")

    @staticmethod
    def _as_float_matrix(X: Any) -> NDArray[np.float64]:
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional numeric matrix")
        if values.shape[0] < 40:
            raise ValueError("at least 40 samples are required for FEAT-like search")
        if values.shape[1] < 1:
            raise ValueError("X must contain at least one feature")
        if not np.all(np.isfinite(values)):
            raise ValueError("X must contain only finite values")
        return values

    @staticmethod
    def _as_target(y: Any, n_samples: int) -> NDArray[np.float64]:
        target = np.asarray(y, dtype=float)
        if target.ndim != 1 or target.shape[0] != n_samples:
            raise ValueError("FEAT-like search currently requires one target per row")
        if not np.all(np.isfinite(target)):
            raise ValueError("y must contain only finite values")
        if float(np.std(target)) <= 1.0e-12:
            raise ValueError("y must not be constant")
        return target

    # Numeric arrays only; dictionary entries and retained node references add
    # a small amount of Python bookkeeping beyond this payload limit.
    _NODE_SUPPORT_CACHE_MAX_BYTES = 8 * 1024**2

    def _node_support(
        self, node: FeatureNode, X: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        cache = getattr(self, "_node_support_cache_", None)
        eligible = (
            cache is not None
            and node.operator != "variable"
            and any(
                X is getattr(self, name, None)
                for name in (
                    "_values_train",
                    "_values_construction",
                    "_values_validation",
                )
            )
        )
        key = (id(X), id(node)) if eligible else None
        if key is not None and key in cache:
            return cache[key][2]
        result = self._compute_node_support(node, X)
        if key is not None:
            size = result[0].nbytes + result[1].nbytes
            if (
                self._node_support_cache_bytes_ + size
                <= self._NODE_SUPPORT_CACHE_MAX_BYTES
            ):
                # Retaining both objects prevents their IDs from being reused.
                # Rounded signatures and float equality can lose exact values.
                cache[key] = (node, X, result)
                self._node_support_cache_bytes_ += size
        return result

    def _compute_node_support(
        self, node: FeatureNode, X: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Evaluate a node while retaining validity of every intermediate subtree."""

        child_values: list[NDArray[np.float64]] = []
        valid = np.ones(X.shape[0], dtype=bool)
        for child in node.children:
            child_value, child_valid = self._node_support(child, X)
            child_values.append(child_value)
            valid &= child_valid

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            values = node.evaluate(X)
            valid &= np.isfinite(values)
            if node.operator in {"reciprocal", "log_abs"}:
                valid &= np.abs(child_values[0]) > 1.0e-12
            if node.operator == "div":
                valid &= np.abs(child_values[1]) > 1.0e-12
            if node.operator == "normalized_sub":
                valid &= np.abs(child_values[0] + child_values[1]) > 1.0e-12
            if node.operator in {"log_ratio", "exp_ratio", "sin_ratio", "cos_ratio"}:
                numerator = child_values[0]
                denominator = child_values[1]
                valid &= np.abs(denominator) > 1.0e-12
                if node.operator == "log_ratio":
                    valid &= np.abs(numerator) > 1.0e-12
                if node.operator == "exp_ratio":
                    valid &= np.abs(numerator / denominator) <= 700.0
            if node.operator == "power" and node.value is not None:
                base = child_values[0]
                exponent = float(node.value)
                if abs(exponent - round(exponent)) > 1.0e-10:
                    valid &= base >= 0.0
                if exponent < 0.0:
                    valid &= np.abs(base) > 1.0e-12
            if node.operator == "exp":
                valid &= np.abs(child_values[0]) <= 700.0
        return np.asarray(values, dtype=float), valid

    @staticmethod
    def _nmse(y: NDArray[np.float64], prediction: NDArray[np.float64]) -> float:
        denominator = max(float(np.var(y)), 1.0e-12)
        return float(np.mean((prediction - y) ** 2) / denominator)

    def _feature_matrix(
        self,
        nodes: tuple[FeatureNode, ...],
        X: NDArray[np.float64],
        *,
        include_raw: bool = False,
    ) -> NDArray[np.float64] | None:
        raw_columns: list[NDArray[np.float64]] = (
            [np.asarray(X[:, index], dtype=float) for index in range(X.shape[1])]
            if include_raw
            else []
        )
        generated_columns: list[NDArray[np.float64]] = []
        for node in nodes:
            values, support = self._node_support(node, X)
            if not np.all(support):
                return None
            if not np.all(np.isfinite(values)):
                return None
            if float(np.max(np.abs(values))) > self.config.max_abs_value:
                return None
            if float(np.std(values)) < self.config.min_feature_std:
                return None
            generated_columns.append(values)
        columns = raw_columns + generated_columns
        if not columns:
            return None
        matrix = np.column_stack(columns)
        # Only generated columns are candidates for duplicate rejection. Raw
        # input columns may legitimately be correlated (or even identical);
        # rejecting a bundle because of raw/raw correlation makes FEAT-like
        # search unusable on redundant user data. Keep the historical guard for
        # generated/generated and generated/raw near-duplicates.
        if generated_columns:
            generated_matrix = np.column_stack(generated_columns)
            correlations: list[NDArray[np.float64]] = []
            if len(generated_columns) > 1:
                correlations.append(
                    np.asarray(
                        np.corrcoef(generated_matrix, rowvar=False), dtype=float
                    )[np.triu_indices(len(generated_columns), k=1)]
                )
            if raw_columns and _raw_generated_duplicate(
                matrix, len(raw_columns), self.config.duplicate_correlation
            ):
                return None
            upper = (
                np.abs(np.concatenate(correlations)) if correlations else np.empty(0)
            )
            if np.any(
                np.isfinite(upper) & (upper >= self.config.duplicate_correlation)
            ):
                return None
        return np.asarray(matrix, dtype=float)

    def _score_matrices(
        self,
        train_matrix: NDArray[np.float64],
        construction_matrix: NDArray[np.float64],
        validation_matrix: NDArray[np.float64],
        *,
        capture_training_residual: bool = False,
    ) -> tuple[float, float, tuple[float, ...], NDArray[np.float64]]:
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("ridge", Ridge(alpha=self.config.ridge_alpha)),
            ]
        )
        model.fit(train_matrix, self._target_train)
        if capture_training_residual:
            self._screen_training_residual_ = self._target_train - np.asarray(
                model.predict(train_matrix), dtype=float
            )
            self._screen_training_predictions_ = 1
        construction_prediction = np.asarray(
            model.predict(construction_matrix), dtype=float
        )
        validation_prediction = np.asarray(
            model.predict(validation_matrix), dtype=float
        )
        construction_nmse = self._nmse(
            self._target_construction, construction_prediction
        )
        validation_nmse = self._nmse(self._target_validation, validation_prediction)
        variance = max(float(np.var(self._target_construction)), 1.0e-12)
        per_case = (construction_prediction - self._target_construction) ** 2 / variance
        coefficients = tuple(
            float(value) for value in np.ravel(model.named_steps["ridge"].coef_)
        )
        return construction_nmse, validation_nmse, coefficients, per_case

    def _residual_candidate_order(
        self,
        base: _BundleIndividual,
        candidates: list[FeatureNode],
    ) -> list[FeatureNode]:
        """Order candidates by correlation with the current construction residual."""

        base_matrix = self._feature_matrix(
            base.nodes, self._values_construction, include_raw=True
        )
        if base_matrix is None:
            return candidates
        if getattr(self.config, "proxy_model", "ridge") == "sparse_affine":
            from ._feat_sparse_proxy import construction_residual

            residual = construction_residual(self, base.signature, base_matrix)
            if residual is None:
                return candidates
        else:
            model = Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("ridge", Ridge(alpha=self.config.ridge_alpha)),
                ]
            )
            try:
                model.fit(base_matrix, self._target_construction)
                residual = self._target_construction - np.asarray(
                    model.predict(base_matrix), dtype=float
                )
            except (FloatingPointError, ValueError):
                return candidates
        residual_std = float(np.std(residual))
        if residual_std <= 1.0e-12:
            return candidates
        ranked: list[tuple[float, FeatureNode]] = []
        for candidate in candidates:
            if candidate.signature in base.signature:
                continue
            values, support = self._node_support(candidate, self._values_construction)
            candidate_std = float(np.std(values))
            if (
                not np.all(support)
                or not np.all(np.isfinite(values))
                or candidate_std <= self.config.min_feature_std
            ):
                continue
            correlation = float(np.corrcoef(values, residual)[0, 1])
            if np.isfinite(correlation):
                ranked.append((abs(correlation), candidate))
        ranked.sort(
            key=lambda item: (item[0], -self._node_complexity(item[1])),
            reverse=True,
        )
        return [candidate for _, candidate in ranked]

    def _evaluate_nodes(
        self, nodes: tuple[FeatureNode, ...], generation: int
    ) -> _BundleIndividual:
        nodes = self._normalize_nodes(nodes)
        signature = tuple(node.signature for node in nodes)
        cached = self._evaluation_cache.get(signature)
        if cached is not None:
            return cached
        individual = _BundleIndividual(nodes=nodes, generation=generation)
        self._evaluations += 1
        invalid_nodes = [
            node
            for node in nodes
            if node.operator != "variable" and not self._dimension_check(node)[0]
        ]
        if invalid_nodes:
            individual.rejection_reason = "dimension_constraint"
            self._evaluation_cache[signature] = individual
            return individual
        train_matrix = self._feature_matrix(nodes, self._values_train, include_raw=True)
        construction_matrix = self._feature_matrix(
            nodes, self._values_construction, include_raw=True
        )
        validation_matrix = self._feature_matrix(
            nodes, self._values_validation, include_raw=True
        )
        if (
            train_matrix is None
            or construction_matrix is None
            or validation_matrix is None
        ):
            individual.rejection_reason = "invalid_or_redundant_feature_matrix"
        else:
            try:
                if getattr(self.config, "proxy_model", "ridge") == "sparse_affine":
                    from ._feat_sparse_proxy import score

                    (
                        individual.construction_nmse,
                        individual.validation_nmse,
                        individual.coefficients,
                        individual.per_case_errors,
                    ) = score(
                        self, nodes, train_matrix, construction_matrix, validation_matrix
                    )
                else:
                    (
                        individual.construction_nmse,
                        individual.validation_nmse,
                        individual.coefficients,
                        individual.per_case_errors,
                    ) = self._score_matrices(
                        train_matrix, construction_matrix, validation_matrix
                    )
                individual.complexity = sum(
                    self._node_complexity(node) for node in nodes
                )
            except (FloatingPointError, ValueError):
                individual.rejection_reason = (
                    "downstream_sparse_affine_failed"
                    if getattr(self.config, "proxy_model", "ridge") == "sparse_affine"
                    else "downstream_ridge_failed"
                )
        self._evaluation_cache[signature] = individual
        return individual

    @staticmethod
    def _normalize_nodes(nodes: tuple[FeatureNode, ...]) -> tuple[FeatureNode, ...]:
        unique = {node.signature: node for node in nodes}
        return tuple(unique[key] for key in sorted(unique))

    def _random_node(self, rng: np.random.RandomState, depth: int) -> FeatureNode:
        if depth <= 0 or rng.rand() < 0.32:
            return FeatureNode.variable(int(rng.randint(self.n_features_in_)))
        can_unary = bool(self.config.unary_operators)
        can_binary = bool(self.config.binary_operators)
        if can_unary and (not can_binary or rng.rand() < 0.48):
            operator = self.config.unary_operators[
                int(rng.randint(len(self.config.unary_operators)))
            ]
            return FeatureNode(operator, (self._random_node(rng, depth - 1),))
        if can_binary:
            binary_operator = self.config.binary_operators[
                int(rng.randint(len(self.config.binary_operators)))
            ]
            return FeatureNode(
                binary_operator,
                (
                    self._random_node(rng, depth - 1),
                    self._random_node(rng, depth - 1),
                ),
            )
        return FeatureNode.variable(int(rng.randint(self.n_features_in_)))

    def _make_seed_nodes(
        self, values: NDArray[np.float64], rng: np.random.RandomState
    ) -> list[FeatureNode]:
        base = self._make_seed_nodes_base(values, rng)
        budget = getattr(self.config, "parameterized_trig_budget", 0)
        pair_budget = getattr(self.config, "parameterized_trig_pair_budget", 0)
        if pair_budget:
            from ._feat_periodic_pairs import augment_pair_seed_nodes

            base = augment_pair_seed_nodes(self, values, base, pair_budget, budget)
        elif budget:
            from ._feat_periodic_parameters import augment_seed_nodes

            base = augment_seed_nodes(self, values, base, budget)
        curve_budget = getattr(self.config, "parameterized_curve_budget", 0)
        if curve_budget:
            from ._feat_curve_parameters import augment_seed_nodes

            return augment_seed_nodes(self, values, base, curve_budget)
        return base

    def _make_seed_nodes_base(
        self, values: NDArray[np.float64], rng: np.random.RandomState
    ) -> list[FeatureNode]:
        base = self._make_legacy_seed_nodes(values, rng)
        if getattr(self.config, "seed_layout", "legacy") == "screened_global":
            from ._feat_global_seeds import screen_global_seeds

            return screen_global_seeds(self, base, values)
        if getattr(self.config, "seed_layout", "legacy") in (
            "screened",
            "screened_interleaved",
        ):
            return self._screen_seed_nodes(base, values)
        if getattr(self.config, "seed_layout", "legacy") == "legacy":
            return base
        return self._balance_seed_nodes(base, values)

    def _screen_seed_nodes(
        self, base: list[FeatureNode], values: NDArray[np.float64]
    ) -> list[FeatureNode]:
        interleaved = (
            getattr(self.config, "seed_layout", "legacy") == "screened_interleaved"
        )
        layout = "screened_interleaved" if interleaved else "screened"
        info = dict(
            requested=layout,
            effective="legacy",
            base_seed_count=len(base),
            mixed_candidates_examined=0,
            mixed_seed_count=0,
            screening=dict(
                budget=getattr(self.config, "seed_screen_budget", 256),
                considered=0,
                supported=0,
                proxy_scores=0,
                additional_training_predictions=getattr(
                    self, "_screen_training_predictions_", 0
                ),
                additional_regression_fits=0,
                target_source="private_training_residual",
                physical_work_complete=False,
            ),
        )
        self._seed_layout_info_ = info
        if getattr(self.config, "proxy_model", "ridge") == "sparse_affine":
            info["screening"]["target_source"] = (
                "private_training_residual_from_construction_selected_sparse_head"
            )
        if not base:
            info["reason"] = "empty_library"
            return base
        if "mul" not in self.config.binary_operators or self.config.max_depth < 2:
            info["reason"] = "mixing_grammar_unavailable"
            return base
        atomic = [n for n in base if n.depth <= 1]
        if not interleaved and len(atomic) >= self.config.max_seed_nodes:
            info["reason"] = "atomic_budget_fills_library"
            return base
        residual = getattr(self, "_screen_training_residual_", None)
        if residual is None:
            info["reason"] = "training_residual_unavailable"
            return base
        residual = np.asarray(residual, dtype=float)
        if not np.isfinite(residual).all():
            info["reason"] = "nonfinite_training_residual"
            return base
        scale = float(np.max(np.abs(residual)))
        if scale == 0:
            info["reason"] = "inactive_training_residual"
            return base
        residual = residual / scale
        residual = residual - float(np.mean(residual))
        residual_norm = float(np.linalg.norm(residual))
        if residual_norm == 0:
            info["reason"] = "inactive_training_residual"
            return base
        unary = [
            n
            for n in base
            if n.operator in self.config.unary_operators
            and n.depth < self.config.max_depth
            and n.input_indices
        ]
        info["screening"]["possible_products"] = len(unary) * self.n_features_in_
        candidates = []
        seen = set()
        for distance in range(self.n_features_in_):
            for node in unary:
                if info["screening"]["considered"] >= getattr(
                    self.config, "seed_screen_budget", 256
                ):
                    break
                index = (min(node.input_indices) + distance) % self.n_features_in_
                product = FeatureNode("mul", (node, FeatureNode.variable(index)))
                info["screening"]["considered"] += 1
                if product.signature in seen:
                    continue
                seen.add(product.signature)
                if not self._dimension_check(product)[0]:
                    continue
                matrix = self._feature_matrix((product,), self._values_train)
                if matrix is None:
                    continue
                info["screening"]["supported"] += 1
                column = matrix[:, 0]
                column_scale = float(np.max(np.abs(column)))
                if column_scale == 0:
                    continue
                column = column / column_scale
                column = column - float(np.mean(column))
                norm = float(np.linalg.norm(column))
                if norm == 0:
                    continue
                score = abs(float(np.dot(column, residual))) / (norm * residual_norm)
                if not np.isfinite(score):
                    continue
                info["screening"]["proxy_scores"] += 1
                candidates.append((score, product))
            if info["screening"]["considered"] >= getattr(
                self.config, "seed_screen_budget", 256
            ):
                break
        candidates.sort(
            key=lambda item: (
                -item[0],
                self._node_complexity(item[1]),
                item[1].signature,
            )
        )
        mixed = iter(node for _, node in candidates)
        compound = iter(n for n in base if n.depth > 1)

        def sequence():
            if interleaved:
                atoms = iter(atomic)
                while True:
                    block = [(n, False) for n in islice(atoms, 1)]
                    block.extend((n, True) for n in islice(mixed, 1))
                    block.extend((n, False) for n in islice(compound, 1))
                    if not block:
                        break
                    yield from block
                return
            for n in atomic:
                yield n, False
            while True:
                block = [(n, True) for n in islice(mixed, 2)]
                block.extend((n, False) for n in islice(compound, 1))
                if not block:
                    break
                yield from block

        selected = []
        signatures = set()
        for node, is_mixed in sequence():
            if is_mixed:
                info["mixed_candidates_examined"] += 1
            if node.signature in signatures or node.depth > self.config.max_depth:
                continue
            if self._feature_matrix((node,), values) is None:
                continue
            signatures.add(node.signature)
            selected.append(node)
            info["mixed_seed_count"] += int(is_mixed)
            if len(selected) >= self.config.max_seed_nodes:
                break
        if not info["mixed_seed_count"]:
            info["reason"] = "no_supported_mixed_seeds"
            return base
        info.update(effective=layout, reason=None)
        return selected

    def _balance_seed_nodes(
        self, base: list[FeatureNode], values: NDArray[np.float64]
    ) -> list[FeatureNode]:
        """Mix bounded raw/unary products into the existing seed library.

        This policy uses only inputs and the configured grammar. Extra products
        are constructed lazily, without enumerating a second quadratic pool.
        The base library preserves legacy ordering and random padding.
        Normal evaluation still enforces dimensions, complexity and domains.
        """
        layout = (
            "round_robin"
            if getattr(self.config, "seed_layout", "legacy") == "round_robin"
            else "balanced"
        )
        info: dict[str, Any] = {
            "requested": layout,
            "effective": "legacy",
            "base_seed_count": len(base),
            "mixed_candidates_examined": 0,
            "mixed_seed_count": 0,
        }
        self._seed_layout_info_ = info
        if not base:
            info["reason"] = "empty_library"
            return base
        if "mul" not in self.config.binary_operators:
            info["reason"] = "multiplication_unavailable"
            return base
        if self.config.max_depth < 2 or self.n_features_in_ < 2:
            info["reason"] = "no_mixed_depth_or_inputs"
            return base
        unary_operators = tuple(dict.fromkeys(self.config.unary_operators))
        atomic = [node for node in base if node.depth <= 1]
        unary = [
            node
            for node in atomic
            if node.operator in unary_operators
            and node.depth == 1
            and node.children[0].operator == "variable"
        ]
        if not unary:
            info["reason"] = "no_atomic_unary_seeds"
            return base
        if len(atomic) >= self.config.max_seed_nodes:
            info["reason"] = "atomic_budget_fills_library"
            return base

        def mixed_candidates():
            if layout == "round_robin":
                # Visit each eligible unary input before returning to its next
                # raw partner. Offsets exclude self-products in both layouts.
                for distance in range(1, self.n_features_in_):
                    for operator in unary_operators:
                        for node in unary:
                            if node.operator != operator:
                                continue
                            index = (
                                node.children[0].index + distance
                            ) % self.n_features_in_
                            yield FeatureNode(
                                "mul", (node, FeatureNode.variable(index))
                            )
                return
            for operator in unary_operators:
                for node in unary:
                    if node.operator != operator:
                        continue
                    for index in range(self.n_features_in_):
                        if index != node.children[0].index:
                            yield FeatureNode(
                                "mul", (node, FeatureNode.variable(index))
                            )

        mixed = iter(mixed_candidates())
        compound = iter(node for node in base if node.depth > 1)

        def candidates():
            for node in atomic:
                yield node, False
            while True:
                block = [(node, True) for node in islice(mixed, 2)]
                block.extend((node, False) for node in islice(compound, 1))
                if not block:
                    break
                yield from block

        selected: list[FeatureNode] = []
        seen: set[str] = set()
        for node, is_mixed in candidates():
            if is_mixed:
                info["mixed_candidates_examined"] += 1
            if node.signature in seen or node.depth > self.config.max_depth:
                continue
            if self._feature_matrix((node,), values) is None:
                continue
            selected.append(node)
            seen.add(node.signature)
            info["mixed_seed_count"] += int(is_mixed)
            if len(selected) >= self.config.max_seed_nodes:
                break
        if not info["mixed_seed_count"]:
            info["reason"] = "no_supported_mixed_seeds"
            return base
        info["effective"] = layout
        info["reason"] = None
        return selected

    def _iter_deterministic_seeds(self) -> Iterator[FeatureNode]:
        """Yield the legacy generated-node order with linear live storage."""
        cfg = self.config
        variables = {}

        def variable(index):
            if index not in variables:
                variables[index] = FeatureNode.variable(index)
            return variables[index]

        # Bare variables are filtered by the legacy builder and need not be
        # materialized. Their count is still included in the padding decision.
        for index in range(self.n_features_in_):
            for operator in cfg.unary_operators:
                yield FeatureNode(operator, (variable(index),))

        if cfg.max_depth >= 2:
            # normalized_sub is already depth two before any unary wrapping;
            # it precedes all other compound nodes in the old partition.
            normalized_count = cfg.binary_operators.count("normalized_sub")
            if normalized_count:
                for left in range(self.n_features_in_):
                    for right in range(left + 1, self.n_features_in_):
                        for _ in range(normalized_count):
                            yield FeatureNode(
                                "normalized_sub", (variable(left), variable(right))
                            )

            unary_priority = {
                "square": 0,
                "sin": 1,
                "cos": 2,
                "cube": 3,
                "abs": 4,
                "sqrt_abs": 5,
                "log_abs": 6,
                "reciprocal": 7,
                "exp": 8,
            }
            unary_order = sorted(
                cfg.unary_operators, key=lambda op: unary_priority.get(op, 99)
            )
            binary_priority = {"sub": 0, "add": 2, "mul": 3, "div": 4}
            binary_counts = Counter(
                op for op in cfg.binary_operators if op != "normalized_sub"
            )
            if unary_order and binary_counts:
                indices = sorted(range(self.n_features_in_), key=lambda i: f"x{i}")
                # Sorting variable signatures supplies the exact pair-signature
                # order, including x10 before x2. Commutative nodes retain the
                # original numeric child order in their actual tree.
                for operator in sorted(
                    binary_counts, key=lambda op: binary_priority[op]
                ):
                    for pos, left in enumerate(indices):
                        for right_pos in range(len(indices)):
                            right = indices[right_pos]
                            if operator in {"add", "mul"}:
                                if right_pos <= pos:
                                    continue
                                a, b = sorted((left, right))
                            else:
                                if right == left:
                                    continue
                                a, b = left, right
                            for _ in range(binary_counts[operator]):
                                pair = FeatureNode(operator, (variable(a), variable(b)))
                                for unary in unary_order:
                                    yield FeatureNode(unary, (pair,))

            # The original nested unary loops compare signatures without sorting
            # the loops themselves. Only this linear unary pool is retained.
            unary_nodes = (
                [
                    FeatureNode(op, (variable(index),))
                    for index in range(self.n_features_in_)
                    for op in cfg.unary_operators
                ]
                if cfg.binary_operators
                else []
            )
            for left in unary_nodes:
                for right in unary_nodes:
                    if left.signature >= right.signature:
                        continue
                    for operator in cfg.binary_operators:
                        if operator == "normalized_sub" and cfg.max_depth < 3:
                            continue
                        yield FeatureNode(operator, (left, right))

        raw_binary_operators = tuple(
            op for op in cfg.binary_operators if op != "normalized_sub"
        )
        if not raw_binary_operators:
            return
        for left in range(self.n_features_in_):
            for right in range(left + 1, self.n_features_in_):
                for operator in raw_binary_operators:
                    yield FeatureNode(operator, (variable(left), variable(right)))
                    if operator in {"sub", "div"}:
                        yield FeatureNode(operator, (variable(right), variable(left)))

    def _deterministic_seed_count(self) -> int:
        """Count the original unfiltered pool, including duplicate/deep nodes."""
        cfg = self.config
        n = self.n_features_in_
        raw_pairs = n * (n - 1) // 2
        raw_binary = sum(
            2 if op in {"sub", "div"} else 1 for op in cfg.binary_operators
        )
        wrapped_binary = sum(
            2 if op in {"sub", "div"} else 1
            for op in cfg.binary_operators
            if op != "normalized_sub"
        )
        unary_count = n * len(cfg.unary_operators)
        same_signature_pairs = n * sum(
            count * count for count in Counter(cfg.unary_operators).values()
        )
        distinct_unary_pairs = (unary_count * unary_count - same_signature_pairs) // 2
        return (
            n
            + unary_count
            + raw_pairs * raw_binary
            + raw_pairs * wrapped_binary * len(cfg.unary_operators)
            + distinct_unary_pairs * len(cfg.binary_operators)
        )

    def _make_legacy_seed_nodes(
        self, values: NDArray[np.float64], rng: np.random.RandomState
    ) -> list[FeatureNode]:
        # The eager builder draws all padding before filtering even if an early
        # deterministic prefix fills the cap. Preserve those RNG transitions.
        padding_count = min(
            max(2 * self.config.max_seed_nodes - self._deterministic_seed_count(), 0),
            500,
        )
        padding = [
            self._random_node(rng, self.config.max_depth) for _ in range(padding_count)
        ]
        valid = []
        seen = set()
        for node in chain(self._iter_deterministic_seeds(), padding):
            if node.operator == "variable":
                continue
            if node.signature in seen or node.depth > self.config.max_depth:
                continue
            if self._feature_matrix((node,), values) is None:
                continue
            seen.add(node.signature)
            valid.append(node)
            if len(valid) >= self.config.max_seed_nodes:
                break
        return valid

    def _lexicase_parent(
        self,
        population: list[_BundleIndividual],
        rng: np.random.RandomState,
    ) -> _BundleIndividual:
        pool = [
            individual
            for individual in population
            if np.isfinite(individual.construction_nmse)
            and individual.per_case_errors.size > 0
        ]
        if not pool:
            return population[int(rng.randint(len(population)))]
        errors = np.vstack([individual.per_case_errors for individual in pool])
        case_order = rng.permutation(errors.shape[1])
        active = np.arange(len(pool))
        for case in case_order:
            case_errors = errors[active, case]
            best = float(np.min(case_errors))
            epsilon = float(np.median(np.abs(case_errors - np.median(case_errors))))
            active = active[case_errors <= best + epsilon + 1.0e-15]
            if len(active) <= 1:
                break
        return pool[int(active[int(rng.randint(len(active)))])]

    def _mutate_nodes(
        self,
        nodes: tuple[FeatureNode, ...],
        node_library: list[FeatureNode],
        rng: np.random.RandomState,
    ) -> tuple[FeatureNode, ...]:
        result = list(nodes)
        actions = ["replace", "add", "wrap", "combine"]
        if len(result) > 1:
            actions.append("delete")
        action = actions[int(rng.randint(len(actions)))]
        if action == "delete":
            result.pop(int(rng.randint(len(result))))
        elif action == "add" and len(result) < self.config.max_bundle_size:
            result.append(node_library[int(rng.randint(len(node_library)))])
        elif action == "wrap" and self.config.unary_operators:
            location = int(rng.randint(len(result)))
            operator = self.config.unary_operators[
                int(rng.randint(len(self.config.unary_operators)))
            ]
            wrapped = FeatureNode(operator, (result[location],))
            if wrapped.depth <= self.config.max_depth:
                result[location] = wrapped
        elif action == "combine" and self.config.binary_operators:
            location = int(rng.randint(len(result)))
            binary_operator = self.config.binary_operators[
                int(rng.randint(len(self.config.binary_operators)))
            ]
            # Raw inputs are mandatory downstream columns, so they must not
            # consume generated singleton evaluations. They are still valid
            # subtree operands, constructed on demand rather than materialized
            # in the generated-feature library.
            choice = int(rng.randint(len(node_library) + self.n_features_in_))
            raw_operand = choice >= len(node_library)
            other = (
                FeatureNode.variable(choice - len(node_library))
                if raw_operand
                else node_library[choice]
            )
            left, right = result[location], other
            if raw_operand and binary_operator in {"sub", "div", "normalized_sub"}:
                if rng.randint(2):
                    left, right = right, left
            combined = FeatureNode(binary_operator, (left, right))
            if combined.depth <= self.config.max_depth:
                result[location] = combined
        else:
            result[int(rng.randint(len(result)))] = node_library[
                int(rng.randint(len(node_library)))
            ]
        return self._normalize_nodes(tuple(result[: self.config.max_bundle_size]))

    def _crossover_nodes(
        self,
        left: tuple[FeatureNode, ...],
        right: tuple[FeatureNode, ...],
        rng: np.random.RandomState,
    ) -> tuple[FeatureNode, ...]:
        union = list(self._normalize_nodes(left + right))
        union = [union[int(index)] for index in rng.permutation(len(union))]
        size = int(rng.randint(1, min(len(union), self.config.max_bundle_size) + 1))
        return self._normalize_nodes(tuple(union[:size]))

    @staticmethod
    def _dominates(left: _BundleIndividual, right: _BundleIndividual) -> bool:
        no_worse = (
            left.construction_nmse <= right.construction_nmse
            and left.complexity <= right.complexity
        )
        strictly_better = (
            left.construction_nmse < right.construction_nmse
            or left.complexity < right.complexity
        )
        return no_worse and strictly_better

    def _pareto_fronts(
        self, population: list[_BundleIndividual]
    ) -> list[list[_BundleIndividual]]:
        remaining = [
            individual
            for individual in population
            if np.isfinite(individual.construction_nmse)
        ]
        fronts: list[list[_BundleIndividual]] = []
        while remaining:
            front = [
                candidate
                for candidate in remaining
                if not any(
                    self._dominates(other, candidate)
                    for other in remaining
                    if other is not candidate
                )
            ]
            if not front:
                break
            fronts.append(front)
            front_ids = {id(individual) for individual in front}
            remaining = [
                individual
                for individual in remaining
                if id(individual) not in front_ids
            ]
        return fronts

    @staticmethod
    def _crowding(front: list[_BundleIndividual]) -> dict[int, float]:
        distance = {id(individual): 0.0 for individual in front}
        if len(front) <= 2:
            return {id(individual): float("inf") for individual in front}
        objectives = (
            lambda individual: individual.construction_nmse,
            lambda individual: float(individual.complexity),
        )
        for objective in objectives:
            ordered = sorted(front, key=objective)
            distance[id(ordered[0])] = float("inf")
            distance[id(ordered[-1])] = float("inf")
            span = objective(ordered[-1]) - objective(ordered[0])
            if span <= 0.0:
                continue
            for index in range(1, len(ordered) - 1):
                distance[id(ordered[index])] += (
                    objective(ordered[index + 1]) - objective(ordered[index - 1])
                ) / span
        return distance

    def _survive(self, population: list[_BundleIndividual]) -> list[_BundleIndividual]:
        unique = {individual.signature: individual for individual in population}
        candidates = list(unique.values())
        survivors: list[_BundleIndividual] = []
        for front in self._pareto_fronts(candidates):
            remaining = self.config.population_size - len(survivors)
            if remaining <= 0:
                break
            if len(front) <= remaining:
                survivors.extend(front)
            else:
                crowding = self._crowding(front)
                survivors.extend(
                    sorted(
                        front,
                        key=lambda individual: crowding[id(individual)],
                        reverse=True,
                    )[:remaining]
                )
        if len(survivors) < self.config.population_size:
            survivor_signatures = {individual.signature for individual in survivors}
            extras = sorted(
                (
                    candidate
                    for candidate in candidates
                    if candidate.signature not in survivor_signatures
                ),
                key=lambda individual: (
                    individual.construction_nmse,
                    individual.complexity,
                ),
            )
            survivors.extend(extras[: self.config.population_size - len(survivors)])
        return survivors

    def _raw_baseline(self) -> tuple[float, float]:
        if getattr(self.config, "proxy_model", "ridge") == "sparse_affine":
            from ._feat_sparse_proxy import score

            construction_nmse, validation_nmse, _, _ = score(
                self,
                (),
                self._values_train,
                self._values_construction,
                self._values_validation,
                capture_training_residual=getattr(self.config, "seed_layout", "legacy")
                in ("screened", "screened_interleaved", "screened_global"),
            )
            return construction_nmse, validation_nmse
        if getattr(self.config, "seed_layout", "legacy") in (
            "screened",
            "screened_interleaved",
        ):
            construction_nmse, validation_nmse, _, _ = self._score_matrices(
                self._values_train,
                self._values_construction,
                self._values_validation,
                capture_training_residual=True,
            )
        else:
            construction_nmse, validation_nmse, _, _ = self._score_matrices(
                self._values_train,
                self._values_construction,
                self._values_validation,
            )
        return construction_nmse, validation_nmse

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        variable_names: list[str] | tuple[str, ...] | None = None,
    ) -> FEATLikeFeatureEngineer:
        """Run a bounded evolutionary search for a useful feature bundle."""

        self.__dict__.pop("_seed_layout_info_", None)
        self.__dict__.pop("_initialization_evaluations_", None)
        self.__dict__.pop("_screen_training_residual_", None)
        self.__dict__.pop("_screen_training_predictions_", None)
        self.__dict__.pop("_sparse_proxy_models_", None)
        self.__dict__.pop("_sparse_proxy_work_", None)
        self.__dict__.pop("_periodic_parameter_report_", None)
        self.__dict__.pop("_periodic_pair_parameter_report_", None)
        self.__dict__.pop("_curve_parameter_report_", None)
        self.__dict__.pop("_curve_seed_bundle_", None)
        if getattr(self.config, "proxy_model", "ridge") == "sparse_affine":
            from ._feat_sparse_proxy import initialize

            initialize(self)
        self._node_support_cache_ = {}
        self._node_support_cache_bytes_ = 0
        try:
            self._fit_impl(X, y, variable_names=variable_names)
        finally:
            self.__dict__.pop("_node_support_cache_", None)
            self.__dict__.pop("_node_support_cache_bytes_", None)
            self.__dict__.pop("_curve_seed_bundle_", None)
        if hasattr(self, "_periodic_parameter_report_"):
            self.report_["periodic_parameter_search"] = self._periodic_parameter_report_
            if self._periodic_parameter_report_["small_projection_solves"]:
                self.report_["limitations"] = [
                    text for text in self.report_.get("limitations", [])
                    if text != "no_constant_optimization"
                ] + ["bounded_univariate_periodic_parameters_only"]
        if hasattr(self, "_periodic_pair_parameter_report_"):
            self.report_["periodic_pair_parameter_search"] = self._periodic_pair_parameter_report_
            if self._periodic_pair_parameter_report_["small_projection_solves"]:
                self.report_["limitations"] = [
                    text for text in self.report_.get("limitations", [])
                    if text not in {"no_constant_optimization", "bounded_univariate_periodic_parameters_only"}
                ] + ["bounded_univariate_and_two_input_periodic_parameters_only"]
        if hasattr(self, "_curve_parameter_report_"):
            self.report_["curve_parameter_search"] = self._curve_parameter_report_
            if self._curve_parameter_report_.get("optimizer_calls", 0):
                self.report_["limitations"] = [
                    text for text in self.report_.get("limitations", [])
                    if text != "no_constant_optimization"
                ] + ["bounded_single_curve_raw_modulator_parameters_only"
                     if getattr(self.config, "parameterized_curve_interactions", False)
                     else "bounded_univariate_curve_parameters_only"]
        layout = getattr(self.config, "seed_layout", "legacy")
        if layout in {
            "balanced",
            "round_robin",
            "screened",
            "screened_interleaved",
            "screened_global",
        }:
            self.report_["seed_layout"] = getattr(
                self,
                "_seed_layout_info_",
                {"requested": layout, "effective": "not_run"},
            )
        reserve = getattr(self.config, "evolution_reserve", 0)
        if reserve:
            disabled = self.report_["status"] == "disabled"
            total = 0 if disabled else self._evaluations
            initial = getattr(self, "_initialization_evaluations_", total)
            evolved = total - initial
            self.report_["evaluation_allocation"] = {
                "requested_evolution_reserve": reserve,
                "initialization_limit": self.config.max_evaluations - reserve,
                "initialization_evaluations": initial,
                "evolution_evaluations": evolved,
                "remaining_evaluations": self.config.max_evaluations - total,
                "unused_evolution_reserve": max(0, reserve - evolved),
                "generation_loop_reached": hasattr(
                    self, "_initialization_evaluations_"
                ),
                "accounting": "unique_FEAT_candidate_evaluations",
                "physical_work_complete": False,
            }
        if getattr(self.config, "proxy_model", "ridge") == "sparse_affine":
            self.report_["downstream_model"] = "construction_selected_sparse_affine"
            self.report_["proxy_work"] = dict(
                self._sparse_proxy_work_,
                max_terms=getattr(self.config, "proxy_max_terms", 3),
                max_complexity=getattr(self.config, "proxy_max_complexity", 18),
            )
        return self

    def _fit_impl(
        self,
        X: Any,
        y: Any,
        *,
        variable_names: list[str] | tuple[str, ...] | None = None,
    ) -> FEATLikeFeatureEngineer:

        self._validate_config(self.config)
        if not self.config.enabled:
            self.proposals_: list[FeatureProposal] = []
            self.accepted_proposals_: list[FeatureProposal] = []
            self.bundle_proposals_: list[FeatureBundleProposal] = []
            self.accepted_bundles_: list[FeatureBundleProposal] = []
            self.report_ = {"status": "disabled", "algorithm": "feat_like_v1"}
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
        rng = check_random_state(self.random_state)
        seed = int(rng.randint(0, 2**31 - 1))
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
        self._values_train = values[train]
        self._values_construction = values[construction]
        self._values_validation = values[validation]
        self._target_train = target[train]
        self._target_construction = target[construction]
        self._target_validation = target[validation]
        baseline_construction_nmse, baseline_validation_nmse = self._raw_baseline()

        self._evaluation_cache: dict[tuple[str, ...], _BundleIndividual] = {}
        self._evaluations = 0
        node_library = self._make_seed_nodes(values, rng)
        evolution_reserve = getattr(self.config, "evolution_reserve", 0)
        pre_evolution_budget = max(
            self.config.population_size,
            self.config.max_evaluations - evolution_reserve,
        )
        beam_reserve = (
            min(self.config.max_evaluations // 3, self.config.population_size * 3)
            if self.config.max_bundle_size >= 3
            else 0
        )
        initial_population_budget = max(
            self.config.population_size,
            pre_evolution_budget - beam_reserve,
        )
        initial_joint: list[_BundleIndividual] = []
        joint_nodes = self.__dict__.pop("_curve_seed_bundle_", ())
        if joint_nodes and self._evaluations < min(
            self.config.max_evaluations,
            pre_evolution_budget,
            initial_population_budget,
        ):
            # Use an existing initialization slot, before singleton anchors
            # consume it. The ordinary evaluator still enforces support,
            # complexity, dimensions and the construction-selected head.
            before = self._evaluations
            joint = self._evaluate_nodes(joint_nodes, generation=0)
            finite = bool(np.isfinite(joint.construction_nmse))
            self._curve_parameter_report_["joint_seed_evaluation"] = {
                "evaluations": self._evaluations - before,
                "status": "scored" if finite else "rejected",
                "expressions": [
                    node.expression(names) for node in joint.nodes
                ],
            }
            if finite:
                initial_joint.append(joint)
        singleton_evaluations: list[_BundleIndividual] = []
        singleton_budget = min(
            len(node_library),
            max(self.config.population_size, initial_population_budget // 2),
        )
        for node in node_library[:singleton_budget]:
            if self._evaluations >= pre_evolution_budget:
                break
            singleton_evaluations.append(self._evaluate_nodes((node,), generation=0))
        ranked_nodes = [
            individual.nodes[0]
            for individual in sorted(
                (
                    individual
                    for individual in singleton_evaluations
                    if np.isfinite(individual.construction_nmse)
                ),
                key=lambda individual: (
                    individual.construction_nmse,
                    individual.complexity,
                ),
            )
        ]
        if not ranked_nodes and initial_joint:
            # A tiny budget can be entirely spent on the valid joint seed.
            ranked_nodes = list(initial_joint[0].nodes)
        if not ranked_nodes:
            self.proposals_ = []
            self.accepted_proposals_ = []
            self.bundle_proposals_ = []
            self.accepted_bundles_ = []
            self.report_ = {
                "status": "no_valid_seed_nodes",
                "algorithm": "feat_like_evolutionary_representation_v1",
                "evaluations": self._evaluations,
            }
            return self

        initial_population = [
            individual
            for individual in singleton_evaluations
            if np.isfinite(individual.construction_nmse)
        ]
        initial_population.extend(initial_joint)
        pair_anchor_count = min(
            len(ranked_nodes),
            max(2, min(6, max(1, self.config.population_size // 4))),
        )
        pair_candidate_count = min(
            len(ranked_nodes),
            max(24, min(64, max(1, self.config.population_size * 2))),
        )
        if self.config.max_bundle_size >= 2:
            seeded_pairs: set[tuple[str, ...]] = set()
            for anchor in ranked_nodes[:pair_anchor_count]:
                for complement in ranked_nodes[:pair_candidate_count]:
                    pair = self._normalize_nodes((anchor, complement))
                    signature = tuple(node.signature for node in pair)
                    if len(pair) != 2 or signature in seeded_pairs:
                        continue
                    if self._evaluations >= initial_population_budget:
                        break
                    seeded_pairs.add(signature)
                    individual = self._evaluate_nodes(pair, generation=0)
                    if np.isfinite(individual.construction_nmse):
                        initial_population.append(individual)
                if self._evaluations >= initial_population_budget:
                    break

        # Grow a small deterministic beam by adding residual-complementary
        # candidates to the strongest bundles found so far. This gives bundles
        # of size 3+ a direct path to the archive before stochastic mutation.
        if self.config.max_bundle_size >= 3 and initial_population:
            beam_width = max(3, min(8, self.config.population_size // 3))
            candidate_pool = ranked_nodes
            beam = sorted(
                initial_population,
                key=lambda item: (item.construction_nmse, item.complexity),
            )[:beam_width]
            for _ in range(2, self.config.max_bundle_size):
                if self._evaluations >= pre_evolution_budget or not beam:
                    break
                expanded: list[_BundleIndividual] = []
                for base in beam:
                    ordered_candidates = self._residual_candidate_order(
                        base, candidate_pool
                    )[: min(len(candidate_pool), self.config.population_size)]
                    for candidate in ordered_candidates:
                        if self._evaluations >= pre_evolution_budget:
                            break
                        nodes = self._normalize_nodes(base.nodes + (candidate,))
                        if len(nodes) <= len(base.nodes):
                            continue
                        before = self._evaluations
                        individual = self._evaluate_nodes(nodes, generation=0)
                        if self._evaluations > before and np.isfinite(
                            individual.construction_nmse
                        ):
                            expanded.append(individual)
                    if self._evaluations >= pre_evolution_budget:
                        break
                if not expanded:
                    break
                initial_population.extend(expanded)
                beam = sorted(
                    expanded,
                    key=lambda item: (item.construction_nmse, item.complexity),
                )[:beam_width]

        attempts = 0
        while (
            len(initial_population) < self.config.population_size * 3
            and self._evaluations < initial_population_budget
            and attempts < self.config.population_size * 20
        ):
            size = int(
                rng.randint(
                    1,
                    min(self.config.max_bundle_size, len(ranked_nodes)) + 1,
                )
            )
            indices = rng.choice(len(ranked_nodes), size=size, replace=False)
            nodes = tuple(ranked_nodes[int(index)] for index in indices)
            before = self._evaluations
            individual = self._evaluate_nodes(nodes, generation=0)
            if self._evaluations > before and np.isfinite(individual.construction_nmse):
                initial_population.append(individual)
            attempts += 1

        population = self._survive(initial_population)
        if not population:
            self.proposals_ = []
            self.accepted_proposals_ = []
            self.bundle_proposals_ = []
            self.accepted_bundles_ = []
            self.report_ = {
                "status": "no_valid_initial_population",
                "algorithm": "feat_like_evolutionary_representation_v1",
                "evaluations": self._evaluations,
            }
            return self

        population = self._survive(population)
        generation_history: list[dict[str, Any]] = []
        if evolution_reserve:
            self._initialization_evaluations_ = self._evaluations
        for generation in range(1, self.config.generations + 1):
            if self._evaluations >= self.config.max_evaluations:
                break
            offspring: list[_BundleIndividual] = []
            attempts = 0
            while (
                len(offspring) < self.config.population_size
                and self._evaluations < self.config.max_evaluations
                and attempts < self.config.population_size * 10
            ):
                parent = self._lexicase_parent(population, rng)
                child_nodes = parent.nodes
                if rng.rand() < self.config.crossover_rate and len(population) > 1:
                    other = self._lexicase_parent(population, rng)
                    child_nodes = self._crossover_nodes(parent.nodes, other.nodes, rng)
                if rng.rand() < self.config.mutation_rate:
                    child_nodes = self._mutate_nodes(child_nodes, node_library, rng)
                before = self._evaluations
                child = self._evaluate_nodes(child_nodes, generation=generation)
                if self._evaluations > before and np.isfinite(child.construction_nmse):
                    offspring.append(child)
                attempts += 1
            population = self._survive(population + offspring)
            finite_population = [
                individual
                for individual in population
                if np.isfinite(individual.construction_nmse)
            ]
            if finite_population:
                best = min(
                    finite_population,
                    key=lambda individual: (
                        individual.construction_nmse,
                        individual.complexity,
                    ),
                )
                generation_history.append(
                    {
                        "generation": generation,
                        "evaluations": self._evaluations,
                        "population_size": len(population),
                        "best_construction_nmse": best.construction_nmse,
                        "best_complexity": best.complexity,
                    }
                )

        evaluated = [
            individual
            for individual in self._evaluation_cache.values()
            if np.isfinite(individual.construction_nmse)
        ]
        pareto = self._pareto_fronts(evaluated)
        archive = pareto[0] if pareto else []
        nontrivial_archive = [
            individual
            for individual in archive
            if any(node.operator != "variable" for node in individual.nodes)
            and sum(node.operator != "variable" for node in individual.nodes)
            <= self.config.max_generated_features
        ]
        best_bundle = min(
            nontrivial_archive,
            key=lambda individual: (
                individual.validation_nmse
                + self.config.complexity_tiebreak * individual.complexity,
                individual.complexity,
            ),
            default=None,
        )
        improvement = (
            baseline_validation_nmse - best_bundle.validation_nmse
            if best_bundle is not None
            else float("-inf")
        )
        accepted = bool(
            best_bundle is not None
            and np.isfinite(best_bundle.validation_nmse)
            and improvement >= self.config.min_validation_improvement
        )
        selected_nodes = (
            tuple(node for node in best_bundle.nodes if node.operator != "variable")
            if accepted and best_bundle is not None
            else ()
        )
        if accepted and not selected_nodes:
            accepted = False
        selected_validation_nmse = (
            best_bundle.validation_nmse if best_bundle is not None else float("inf")
        )
        selected_construction_nmse = (
            best_bundle.construction_nmse if best_bundle is not None else float("inf")
        )
        generated_names = tuple(
            f"feat_v1_{index}" for index in range(len(selected_nodes))
        )
        expressions = tuple(node.expression(names) for node in selected_nodes)
        bundle_record = FeatureBundleProposal(
            nodes=selected_nodes,
            names=generated_names,
            expressions=expressions,
            downstream_columns=tuple(names) + generated_names,
            construction_nmse=(
                best_bundle.construction_nmse
                if best_bundle is not None
                else float("inf")
            ),
            validation_nmse=(
                best_bundle.validation_nmse if best_bundle is not None else float("inf")
            ),
            baseline_validation_nmse=baseline_validation_nmse,
            improvement_score=(improvement if np.isfinite(improvement) else 0.0),
            complexity=(best_bundle.complexity if best_bundle is not None else 0),
            generation=(best_bundle.generation if best_bundle is not None else 0),
            coefficients=(best_bundle.coefficients if best_bundle is not None else ()),
            accepted=accepted,
            rejection_reason=(
                None if accepted else "insufficient_independent_validation_improvement"
            ),
        )
        self.bundle_proposals_ = [bundle_record] if best_bundle is not None else []
        self.accepted_bundles_ = [bundle_record] if accepted else []
        self.accepted_proposals_ = [
            FeatureProposal(
                operator="feat_evolved",
                left_index=(node.input_indices[0] if node.input_indices else 0),
                right_index=(node.input_indices[-1] if node.input_indices else 0),
                name=name,
                expression=expression,
                invariance_score=0.0,
                relevance_score=max(improvement, 0.0),
                support_fraction=1.0,
                accepted=True,
                feature_kind="feat_evolved",
                depth=node.depth,
                complexity=self._node_complexity(node),
                validation_score=max(0.0, 1.0 - selected_validation_nmse),
                improvement_score=max(improvement, 0.0),
                construction_score=max(0.0, 1.0 - selected_construction_nmse),
                node=node,
            )
            for node, name, expression in zip(
                selected_nodes, generated_names, expressions, strict=True
            )
        ]
        self.proposals_ = list(self.accepted_proposals_)
        archive_records = [
            {
                "expressions": [node.expression(names) for node in individual.nodes],
                "construction_nmse": individual.construction_nmse,
                "validation_nmse": individual.validation_nmse,
                "complexity": individual.complexity,
                "generation": individual.generation,
            }
            for individual in sorted(
                archive,
                key=lambda individual: (
                    individual.construction_nmse,
                    individual.complexity,
                ),
            )[:12]
        ]
        self.report_ = {
            "status": "ok" if accepted else "no_validated_improvement",
            "algorithm": "feat_like_evolutionary_representation_v1",
            "official_feat_source_copied": False,
            "split_sizes": {
                "train": len(train),
                "construction": len(construction),
                "validation": len(validation),
            },
            "population_size": self.config.population_size,
            "generations_requested": self.config.generations,
            "generations_completed": len(generation_history),
            "evaluations": self._evaluations,
            "evaluation_budget": self.config.max_evaluations,
            "seed_node_count": len(node_library),
            "baseline_construction_nmse": baseline_construction_nmse,
            "baseline_validation_nmse": baseline_validation_nmse,
            "accepted_count": len(self.accepted_proposals_),
            "accepted_bundle_count": len(self.accepted_bundles_),
            "bundles": [proposal.to_record() for proposal in self.bundle_proposals_],
            "pareto_archive": archive_records,
            "generation_history": generation_history,
            "selection": "epsilon_lexicase",
            "survival": "error_complexity_nondominated_sorting",
            "downstream_model": "standardized_ridge",
            "limitations": [
                "regression_only",
                "constrained_feature_dimensions_are_screened_by_mysrcore_runtime",
                "no_constant_optimization",
                "no_backpropagation",
                "python_lightweight_search_not_official_feat",
                "validation_split_is_internal_not_external_test_data",
            ],
        }
        return self

    def transform(self, X: Any) -> NDArray[np.float64]:
        """Replay the selected bundle on new rows."""

        if not hasattr(self, "n_features_in_"):
            raise RuntimeError(
                "FEATLikeFeatureEngineer must be fitted before transform"
            )
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError("X does not match the fitted feature shape")
        if not np.all(np.isfinite(values)):
            raise ValueError("X must contain only finite values")
        if not self.accepted_proposals_:
            return values
        columns = [values]
        columns.extend(
            proposal.transform(values).reshape(-1, 1)
            for proposal in self.accepted_proposals_
        )
        transformed = np.column_stack(columns)
        if not np.all(np.isfinite(transformed)):
            raise ValueError(
                "accepted FEAT-like feature replay produced non-finite values"
            )
        return transformed

    def get_feature_names_out(self) -> list[str]:
        if not hasattr(self, "variable_names_in_"):
            raise RuntimeError("FEATLikeFeatureEngineer must be fitted first")
        return list(self.variable_names_in_) + [
            proposal.name for proposal in self.accepted_proposals_
        ]


class FeatureEngineeringEnsemble:
    """Merge independently fitted feature engines under one output budget."""

    def __init__(
        self,
        engines: list[tuple[str, Any]],
        variable_names: list[str],
        *,
        max_generated_features: int,
    ) -> None:
        if (
            not isinstance(max_generated_features, int)
            or isinstance(max_generated_features, bool)
            or max_generated_features < 1
        ):
            raise ValueError("max_generated_features must be a positive integer")
        self.engines_ = tuple(engines)
        self.variable_names_in_ = tuple(variable_names)
        self.n_features_in_ = len(variable_names)
        by_signature: dict[str, tuple[FeatureProposal, set[str]]] = {}
        proposal_groups: list[
            tuple[tuple[str, ...], tuple[float, float, float, float]]
        ] = []
        append_signature = None
        if len(engines) == 1 and engines[0][0] == "surrogate":
            append_signature = engines[0][1].report_.get("support_split", {}).get("signature")
        for engine_name, engine in engines:
            engine_signatures: set[str] = set()
            for proposal in engine.accepted_proposals_:
                signature = (
                    proposal.node.signature
                    if proposal.node is not None
                    else proposal.name
                )
                if signature != append_signature:
                    engine_signatures.add(signature)
                if signature not in by_signature:
                    by_signature[signature] = (proposal, {engine_name})
                else:
                    previous, sources = by_signature[signature]
                    sources.add(engine_name)
                    if self._rank(proposal) > self._rank(previous):
                        by_signature[signature] = (proposal, sources)
            bundled_signatures: set[str] = set()
            for bundle in getattr(engine, "accepted_bundles_", []):
                signatures = tuple(node.signature for node in bundle.nodes)
                if not signatures:
                    continue
                known_signatures = tuple(
                    signature for signature in signatures if signature in by_signature
                )
                if not known_signatures:
                    continue
                bundled_signatures.update(known_signatures)
                proposal_groups.append(
                    (
                        known_signatures,
                        self._bundle_rank(bundle),
                    )
                )
            proposal_groups.extend(
                ((signature,), self._rank(by_signature[signature][0]))
                for signature in engine_signatures - bundled_signatures
            )

        unique_groups: dict[tuple[str, ...], tuple[float, float, float, float]] = {}
        for signatures, rank in proposal_groups:
            normalized = tuple(sorted(set(signatures)))
            unique_groups[normalized] = max(unique_groups.get(normalized, rank), rank)
        selected_signatures: list[str] = []
        selected_signature_set: set[str] = set()
        for signatures, _ in sorted(
            unique_groups.items(),
            key=lambda item: (item[1], -len(item[0])),
            reverse=True,
        ):
            unseen = [
                signature
                for signature in signatures
                if signature not in selected_signature_set
            ]
            if len(selected_signatures) + len(unseen) > max_generated_features:
                continue
            selected_signatures.extend(unseen)
            selected_signature_set.update(unseen)

        output_comparisons = {}
        if len(engines) == 1 and engines[0][0] == "surrogate":
            engine = engines[0][1]
            scored = getattr(engine, "_singleton_output_scores", None)
            if scored is not None and not getattr(engine, "accepted_bundles_", ()):
                raw, scores = scored

                def compare_last(pool, report_key):
                    outside = [sig for sig in pool
                               if sig not in selected_signature_set and sig in scores]
                    if not selected_signatures or selected_signatures[-1] not in scores or not outside:
                        return
                    incumbent = selected_signatures[-1]
                    challenger = max(outside, key=lambda sig: (
                        float(np.min(scores[sig] - raw)), self._rank(by_signature[sig][0]),
                    ))
                    swap = bool(np.all(scores[challenger] > scores[incumbent]))
                    output_comparisons[report_key] = {
                        "swapped": swap, "eligible": len(outside), "raw_r2": raw.tolist(),
                        "incumbent": by_signature[incumbent][0].name,
                        "incumbent_r2": scores[incumbent].tolist(),
                        "challenger": by_signature[challenger][0].name,
                        "challenger_r2": scores[challenger].tolist(),
                        "incumbent_signature": incumbent, "challenger_signature": challenger,
                    }
                    if swap:
                        selected_signatures[-1] = challenger
                        selected_signature_set.remove(incumbent)
                        selected_signature_set.add(challenger)

                compare_last(by_signature, "singleton_output_comparison")
                eligible = getattr(engine, "_singleton_archive_eligible", ())
                if eligible:
                    eligible_set = set(eligible)
                    for proposal in engine.proposals_:
                        signature = proposal.node.signature if proposal.node is not None else proposal.name
                        if proposal.accepted and signature in eligible_set and signature not in by_signature:
                            by_signature[signature] = (proposal, {"surrogate"})
                    compare_last(eligible, "singleton_archive_comparison")

        if append_signature in by_signature and len(selected_signatures) < max_generated_features:
            selected_signatures.append(append_signature)
            selected_signature_set.add(append_signature)

        if len(engines) == 1 and engines[0][0] == "surrogate":
            engine = engines[0][1]
            context = vars(engine).pop("_assembly_context", {})
            if len(selected_signatures) == max_generated_features and not getattr(engine, "accepted_bundles_", ()):
                selector = context.get("select")
                if selector is not None:
                    winner = selector([by_signature[sig][0] for sig in selected_signatures])
                    if winner is not None:
                        engine._shallow_replacement = (tuple(selected_signatures), winner)
                replacement = getattr(engine, "_shallow_replacement", None)
                if replacement is not None and replacement[0] == tuple(selected_signatures):
                    winner = replacement[1]
                    signature = winner.node.signature
                    by_signature[signature] = (winner, {"surrogate"})
                    selected_signature_set.remove(selected_signatures[-1])
                    selected_signature_set.add(signature)
                    selected_signatures[-1] = signature
                for field in ("_closure_replacement", "_ratio_replacement"):
                    replacement = getattr(engine, field, None)
                    if replacement is None or replacement[0] != tuple(selected_signatures):
                        continue
                    _, index, proposal = replacement
                    signature = proposal.node.signature
                    by_signature[signature] = (proposal, {"surrogate"})
                    selected_signature_set.remove(selected_signatures[index])
                    selected_signature_set.add(signature)
                    selected_signatures[index] = signature

            if (len(selected_signatures) < max_generated_features
                    and not getattr(engine, "accepted_bundles_", ())
                    and "weak_sliced_index" in engine.report_):
                candidates = (p for p in engine.proposals_
                              if p.accepted and p.relation_kind == "sliced_index" and p.node is not None
                              and p.node.signature not in selected_signature_set)
                extra = max(candidates, key=lambda p: (p.improvement_score, p.validation_score,
                                                       -p.depth, p.node.signature), default=None)
                if extra is not None:
                    signature = extra.node.signature
                    by_signature[signature] = (extra, {"surrogate"})
                    selected_signature_set.add(signature)
                    selected_signatures.append(signature)

            if "archive" in context:
                open_slot = len(selected_signatures) < max_generated_features
                assembled = [by_signature[s][0] for s in selected_signatures]
                replacements = []
                extra = context.pop("archive")(selected=assembled if open_slot else None,
                                           assembled=assembled, on_replace=replacements.append)
                if extra is not None:
                    signature = extra.node.signature
                    by_signature[signature] = (extra, {"surrogate"})
                    selected_signature_set.add(signature)
                    selected_signatures.append(signature)

                if replacements:
                    working, index, proposal = replacements[0]
                    if working == tuple(selected_signatures):
                        signature = proposal.node.signature
                        by_signature[signature] = (proposal, {"surrogate"})
                        selected_signature_set.remove(selected_signatures[index])
                        selected_signature_set.add(signature)
                        selected_signatures[index] = signature

                if len(selected_signatures) < max_generated_features and not getattr(engine, "accepted_bundles_", ()):
                    variance = engine.report_.get("weak_kernel_archive", {}).get("variance_partner", {})
                    signature = variance.get("archived_signature")
                    if signature is not None and signature not in selected_signature_set:
                        # The archive callback writes this proposal last, after its replacement decision.
                        proposal = engine.proposals_[-1]
                        by_signature[signature] = (proposal, {"surrogate"})
                        selected_signature_set.add(signature)
                        selected_signatures.append(signature)

            proposal = None
            slot_budget = 0
            if "residual_split" in context:
                proposal, seed = context["residual_split"]
                receipt = engine.report_["projected_surrogate"]["compact"]["residual_split"]
            elif "late_residual_split" in context:
                kernel = engine.report_["weak_kernel_archive"]
                funded = engine.report_["observed_extension_counts"]["ordinary"]["residual_funded"]
                budget = min(funded, max(0, kernel["global_balance"] - kernel["spent"]))
                assembled = [by_signature[s][0] for s in selected_signatures]
                search, seed = context["late_residual_split"]
                if (len(assembled) == max_generated_features and assembled
                        and not getattr(engine, "accepted_bundles_", ())
                        and budget >= engine._residual_split_min_budget(len(self.variable_names_in_), 8) + 3):
                    slot_budget = 3
                proposal, receipt = search(assembled, budget - slot_budget)
                spent = sum(receipt["costs"].values())
                receipt.update(budget=budget-slot_budget, spent=spent, slot_reserved=slot_budget)
                kernel["late_residual_split"] = receipt
                kernel["costs"]["late_residual_split"] = spent
                kernel["spent"] += spent
                kernel["budget"] = max(kernel["budget"], kernel["spent"])
            if proposal is not None:
                signature = proposal.node.signature
                receipt.update(archived=False, appended=False)
                if not any(p.node is not None and p.node.signature == signature for p in engine.proposals_):
                    engine._archive_output_proposals([proposal], seed)
                    receipt["archived"] = True
                    if (len(selected_signatures) < max_generated_features
                            and signature not in selected_signature_set and not getattr(engine, "accepted_bundles_", ())):
                        by_signature[signature] = (proposal, {"surrogate"})
                        selected_signature_set.add(signature)
                        selected_signatures.append(signature)
                        receipt["appended"] = True
                    elif slot_budget and signature not in selected_signature_set:
                        slot = dict(budget=slot_budget, spent=0, replaced=False)
                        index = context["compare_late_split"](assembled, proposal, slot)
                        kernel["late_residual_output_slot"] = slot
                        kernel["costs"]["late_residual_output_slot"] = slot["spent"]
                        kernel["spent"] += slot["spent"]
                        kernel["budget"] = max(kernel["budget"], kernel["spent"])
                        if index is not None:
                            selected_signature_set.remove(selected_signatures[index])
                            selected_signatures[index] = signature
                            selected_signature_set.add(signature)
                            by_signature[signature] = (proposal, {"surrogate"})
                            slot["replaced"] = True

            if ("late_literal" in context and len(selected_signatures) < max_generated_features
                    and not getattr(engine, "accepted_bundles_", ())):
                proposal = context["late_literal"](selected_signature_set)
                if proposal is not None:
                    signature = proposal.node.signature
                    by_signature[signature] = (proposal, {"surrogate"})
                    selected_signature_set.add(signature)
                    selected_signatures.append(signature)

        # Names are part of the public replay contract and are passed to the
        # Julia backend as variable identifiers.  Two different engines (or
        # two syntactically different candidates) can nevertheless propose
        # the same human-readable base name.  Keep the expression/signature
        # selection intact, then disambiguate names deterministically instead
        # of allowing duplicate dataframe columns or backend variables.
        selected_proposals = [
            by_signature[signature][0] for signature in selected_signatures
        ]
        selected_signature_to_name: dict[str, str] = {
            (
                proposal.node.signature if proposal.node is not None else proposal.name
            ): proposal.name
            for proposal in selected_proposals
        }
        selected_signatures_by_name: dict[str, list[str]] = {}
        for signature in selected_signatures:
            proposal = by_signature[signature][0]
            selected_signatures_by_name.setdefault(proposal.name, []).append(signature)
        used_names = set(self.variable_names_in_)
        name_counts: dict[str, int] = {}
        unique_proposals: list[FeatureProposal] = []
        for proposal in selected_proposals:
            base_name = str(proposal.name)
            candidate_name = base_name
            count = name_counts.get(base_name, 1)
            while candidate_name in used_names:
                count += 1
                candidate_name = f"{base_name}__{count}"
            name_counts[base_name] = count
            used_names.add(candidate_name)
            proposal_signature = (
                proposal.node.signature if proposal.node is not None else proposal.name
            )
            if candidate_name != base_name:
                proposal = replace(proposal, name=candidate_name)
                selected_signature_to_name[proposal_signature] = candidate_name
            else:
                selected_signature_to_name[proposal_signature] = base_name
            # The ensemble's accepted list is the injection contract for all
            # feature engines.  Mark proposals selected here so their
            # provenance records agree with the surrogate engine, whose
            # archive may contain accepted candidates that were not injected
            # because of the global feature budget.
            proposal = replace(
                proposal,
                selected_for_injection=True,
                selection_reason="selected",
                rejection_reason=(None if proposal.rejection_reason == "generated_feature_budget"
                                  else proposal.rejection_reason),
            )
            unique_proposals.append(proposal)
        self.accepted_proposals_ = unique_proposals
        self.proposals_ = list(self.accepted_proposals_)
        # Keep bundle-level column names aligned with the name-disambiguation
        # outcome, especially when two engines generate proposals that start
        # from the same heuristic base name.
        accepted_bundles: list[FeatureBundleProposal] = []
        for _, engine in engines:
            for bundle in getattr(engine, "accepted_bundles_", []):
                resolved_signatures: list[str] = []
                used_fallback_signatures: set[str] = set()
                for node, name in zip(bundle.nodes, bundle.names, strict=False):
                    signature = node.signature
                    if signature not in selected_signature_set:
                        signature = next(
                            (
                                candidate
                                for candidate in selected_signatures_by_name.get(
                                    name, []
                                )
                                if candidate not in used_fallback_signatures
                            ),
                            "",
                        )
                        used_fallback_signatures.add(signature)
                    if signature:
                        resolved_signatures.append(signature)
                if len(resolved_signatures) != len(bundle.nodes):
                    continue
                accepted_bundles.append(
                    replace(
                        bundle,
                        names=tuple(
                            selected_signature_to_name[signature]
                            for signature in resolved_signatures
                        ),
                        downstream_columns=tuple(
                            selected_signature_to_name[signature]
                            for signature in resolved_signatures
                        ),
                    )
                )
        self.accepted_bundles_ = accepted_bundles
        self.report_ = {
            "status": "ok",
            "algorithm": "mysr_dual_feature_engineering_v1",
            "accepted_count": len(self.accepted_proposals_),
            "structural_gate_count": sum(
                bool(proposal.structural_gate) for proposal in self.accepted_proposals_
            ),
            "utility_gate_count": sum(
                bool(proposal.utility_gate) for proposal in self.accepted_proposals_
            ),
            "candidate_count": sum(
                len(getattr(engine, "proposals_", [])) for _, engine in engines
            ),
            "engine_reports": {name: engine.report_ for name, engine in self.engines_},
            "accepted_features": [
                {
                    **proposal.to_record(),
                    "sources": sorted(by_signature[signature][1]),
                }
                for signature, proposal in zip(
                    selected_signatures,
                    self.accepted_proposals_,
                    strict=True,
                )
            ],
            "accepted_bundles": [
                bundle.to_record() for bundle in self.accepted_bundles_
            ],
            "global_generated_feature_budget": max_generated_features,
        }
        self.report_.update(output_comparisons)


    @staticmethod
    def _rank(proposal: FeatureProposal) -> tuple[float, float, float, float]:
        return (
            proposal.improvement_score,
            proposal.validation_score,
            proposal.invariance_score,
            -proposal.complexity,
        )

    @staticmethod
    def _bundle_rank(
        bundle: FeatureBundleProposal,
    ) -> tuple[float, float, float, float]:
        """Return a proposal-compatible rank for bundles without node metadata."""

        improvement = (
            float(bundle.improvement_score)
            if np.isfinite(bundle.improvement_score)
            else float("-inf")
        )
        validation_score = (
            -float(bundle.validation_nmse)
            if np.isfinite(bundle.validation_nmse)
            else float("-inf")
        )
        complexity = (
            float(bundle.complexity) if np.isfinite(bundle.complexity) else float("inf")
        )
        return improvement, validation_score, 0.0, -complexity

    def transform(self, X: Any) -> NDArray[np.float64]:
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError("X does not match the fitted feature shape")
        if not np.all(np.isfinite(values)):
            raise ValueError("X must contain only finite values")
        if not self.accepted_proposals_:
            return values
        transformed = np.column_stack(
            [values]
            + [
                proposal.transform(values).reshape(-1, 1)
                for proposal in self.accepted_proposals_
            ]
        )
        if not np.all(np.isfinite(transformed)):
            raise ValueError("accepted feature replay produced non-finite values")
        return transformed

    def get_feature_names_out(self) -> list[str]:
        return list(self.variable_names_in_) + [
            proposal.name for proposal in self.accepted_proposals_
        ]


def _fit_feature_engines(
    X: NDArray, y: NDArray, names: list[str], config: FeatureEngineeringConfig,
    *, seed: int, kernel_seed: int | None = None, complexity_spec: FeatureComplexitySpec,
    dimension_spec: FeatureDimensionSpec | None, exponent_policy: ExponentPolicy | None,
) -> FeatureEngineeringEnsemble:
    """Fit enabled engines in order and merge their candidates under the global cap."""
    engines: list[tuple[str, Any]] = []
    if config.surrogate_engine.enabled:
        surrogate_engineer = SurrogateFeatureEngineer(
            config.surrogate_engine,
            random_state=seed,
            complexity_spec=complexity_spec,
            dimension_spec=dimension_spec,
            exponent_policy=exponent_policy,
        )
        if not config.feat_engine.enabled and (dimension_spec is None or dimension_spec.policy == "ignore"):
            surrogate_engineer._singleton_output_cap = config.max_generated_features
            surrogate_engineer._assembly_context = {"kernel_seed": seed if kernel_seed is None else kernel_seed}
        surrogate_engineer.fit(X, y, variable_names=names)
        engines.append(("surrogate", surrogate_engineer))
    if config.feat_engine.enabled:
        feat_engineer = FEATLikeFeatureEngineer(
            config.feat_engine,
            random_state=seed + 104729,
            complexity_spec=complexity_spec,
            dimension_spec=dimension_spec,
            exponent_policy=exponent_policy,
        ).fit(X, y, variable_names=names)
        engines.append(("feat", feat_engineer))
    return FeatureEngineeringEnsemble(
        engines,
        names,
        max_generated_features=config.max_generated_features,
    )
