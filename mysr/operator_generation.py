"""Explicit operator birth priors, independent of replacement affinities."""

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

OPERATOR_GENERATION_FIELDS = {
    "operator_generation_weights",
    "operator_generation_exploration",
}


def normalize_generation_exploration(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("operator_generation_exploration must be a real number")
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("operator_generation_exploration must be finite in [0, 1]")
    return float(value)


def normalize_generation_weights(weights, operator_counts=None):
    """Validate and copy vectors; absent arities retain uniform sampling."""
    if weights is None:
        return None
    if not isinstance(weights, Mapping):
        raise TypeError("operator_generation_weights must map arities to vectors")
    result = {}
    for arity, supplied in weights.items():
        if (
            isinstance(arity, (bool, np.bool_))
            or not isinstance(arity, Integral)
            or arity < 1
        ):
            raise ValueError("operator_generation_weights arities must be positive integers")
        raw = np.asarray(supplied, dtype=object)
        if (
            raw.ndim != 1
            or np.iscomplexobj(raw)
            or any(isinstance(value, (bool, np.bool_)) for value in raw)
            or any(not isinstance(value, Real) for value in raw)
        ):
            raise ValueError("operator_generation_weights must contain real vectors")
        values = np.asarray(supplied, dtype=float).copy()
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("operator_generation_weights must be finite and nonnegative")
        if values.size and not np.any(values > 0):
            raise ValueError("operator_generation_weights must have positive total weight")
        if operator_counts is not None:
            if arity not in operator_counts:
                raise ValueError("operator_generation_weights contains an unconfigured arity")
            if len(values) != operator_counts[arity]:
                raise ValueError(
                    f"operator_generation_weights[{arity}] must match the configured operator count"
                )
        result[int(arity)] = values
    return result


def attach_operator_generation(backend, jl, options, weights, exploration, profiles, operators):
    """Compile global and local priors once, after other options are composed."""
    counts = {arity: len(ops) for arity, ops in operators.items()}
    weights = normalize_generation_weights(weights, counts)
    exploration = normalize_generation_exploration(exploration)
    local_controls = {}
    for profile in profiles or []:
        fields = {}
        if profile.get("operator_generation_weights") is not None:
            fields["operator_generation_weights"] = normalize_generation_weights(
                profile["operator_generation_weights"], counts
            )
        if profile.get("operator_generation_exploration") is not None:
            fields["operator_generation_exploration"] = normalize_generation_exploration(
                profile["operator_generation_exploration"]
            )
        if fields:
            local_controls[profile["name"]] = fields
    def has_vectors(values):
        return any(len(vector) for vector in (values or {}).values())

    if not has_vectors(weights) and not any(
        has_vectors(fields.get("operator_generation_weights"))
        for fields in local_controls.values()
    ):
        return options

    try:
        attach = backend.with_operator_generation
    except AttributeError as exc:
        raise RuntimeError(
            "operator_generation_weights requires the matching candidate MySRCore. "
            "Use the MySRCore revision pinned in mysr/juliapkg.json."
        ) from exc

    from .julia_helpers import jl_array

    # Typed constructors also preserve explicitly empty local mappings.
    make_weights = jl.seval("(xs...) -> Dict{Int,Vector{Float64}}(xs)")
    make_fields = jl.seval("(xs...) -> Dict{Symbol,Any}(xs)")
    make_profiles = jl.seval("(xs...) -> Dict{Symbol,Dict{Symbol,Any}}(xs)")

    def julia_weights(values):
        return make_weights(
            *(jl.Pair(arity, jl_array(value)) for arity, value in values.items())
        )

    controls = make_profiles(
        *(
            jl.Pair(
                jl.Symbol(name),
                make_fields(
                    *(
                        jl.Pair(
                            jl.Symbol(key),
                            julia_weights(value)
                            if key == "operator_generation_weights"
                            else value,
                        )
                        for key, value in fields.items()
                    )
                ),
            )
            for name, fields in local_controls.items()
        )
    )
    return attach(
        options,
        operator_generation_weights=julia_weights(weights or {}),
        operator_generation_exploration=exploration,
        profile_controls=controls,
    )
