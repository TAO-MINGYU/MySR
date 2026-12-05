"""Public semantic replacement configuration; runtime libraries belong to a fit."""

from collections.abc import Mapping, Sequence
from numbers import Integral, Real

import numpy as np

SEMANTIC_DEFAULTS = {
    "mutation_strategy": "constant",
    "library": None,
    "library_mode": "extend",
    "library_builder": None,
    "fitter": None,
    "max_library_size": 500,
    "top_k": 10,
    "lambda_": 0.01,
    "max_iter": 10,
}
SEMANTIC_PROFILE_FIELDS = {
    "semantic_backprop",
    "weight_semantic_backprop",
    "weight_semantic_crossover",
}


def semantic_weight(value, name, *, inherit=False):
    if value is None and inherit:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real number")
    try:
        converted = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and nonnegative") from exc
    if not np.isfinite(converted) or converted < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return converted


def normalize_semantic_config(value):
    """Return only explicit overrides; None inherits each corresponding field."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("semantic_backprop must be a mapping or None")
    unknown = set(value) - SEMANTIC_DEFAULTS.keys()
    if unknown:
        raise ValueError(
            f"Unknown semantic_backprop field(s): {sorted(map(str, unknown))}"
        )
    result = {}
    for key, item in value.items():
        if item is None:
            continue
        if key in {"mutation_strategy", "library_mode"}:
            choices = (
                {"constant", "library"}
                if key == "mutation_strategy"
                else {"extend", "replace"}
            )
            if not isinstance(item, str) or item not in choices:
                raise ValueError(
                    f"semantic_backprop.{key} must be one of {sorted(choices)}"
                )
        elif key in {"fitter", "library_builder"}:
            if not isinstance(item, str) or not item.strip():
                raise TypeError(
                    f"semantic_backprop.{key} must be Julia function source or None"
                )
        elif key == "library":
            if isinstance(item, (str, bytes)) or not isinstance(item, Sequence):
                raise TypeError(
                    "semantic_backprop.library must be a sequence of expression strings"
                )
            if any(not isinstance(term, str) or not term.strip() for term in item):
                raise ValueError(
                    "semantic_backprop.library terms must be nonempty expression strings"
                )
            item = list(item)
        elif key in {"max_library_size", "top_k", "max_iter"}:
            minimum = 0 if key == "top_k" else 1
            if (
                isinstance(item, (bool, np.bool_))
                or not isinstance(item, Integral)
                or item < minimum
            ):
                raise ValueError(
                    f"semantic_backprop.{key} must be an integer >= {minimum}"
                )
            item = int(item)
        elif key == "lambda_":
            item = semantic_weight(item, "semantic_backprop.lambda_")
        result[key] = item
    return result


def validate_semantic_options(config, mutation_weight, crossover_weight):
    normalize_semantic_config(config)
    semantic_weight(mutation_weight, "weight_semantic_backprop")
    semantic_weight(crossover_weight, "weight_semantic_crossover")


def attach_semantic_options(
    sr, jl, options, config, mutation_weight, crossover_weight, profiles, variable_names
):
    """Bridge plain configuration only; Julia prepares data-dependent libraries."""

    def dictionary(mapping):
        pairs = []
        for key, value in mapping.items():
            if isinstance(value, Mapping):
                value = dictionary(value)
            elif isinstance(value, list):
                value = jl.seval("xs -> String[string(x) for x in xs]")(value)
            pairs.append(jl.Pair(jl.Symbol(key), value))
        return (
            jl.seval("pairs -> Dict{Symbol,Any}(pairs)")(jl.Vector(pairs))
            if pairs
            else jl.seval("Dict{Symbol,Any}()")
        )

    global_config = normalize_semantic_config(config)
    local = {}
    for profile in profiles or []:
        fields = {
            key: value
            for key, value in profile.items()
            if key in SEMANTIC_PROFILE_FIELDS and value is not None
        }
        if "semantic_backprop" in fields:
            fields["semantic_backprop"] = normalize_semantic_config(
                fields["semantic_backprop"]
            )
        if fields:
            local[profile["name"]] = fields
    if not global_config and not mutation_weight and not crossover_weight and not local:
        return options
    return sr.with_semantic_backprop(
        options,
        dictionary(global_config),
        weight_semantic_backprop=mutation_weight,
        weight_semantic_crossover=crossover_weight,
        profile_controls=dictionary(local),
        variable_names=jl.seval("xs -> String[string(x) for x in xs]")(
            list(map(str, variable_names))
        ),
    )
