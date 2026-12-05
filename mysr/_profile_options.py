"""Compile already-normalized population profiles at the Julia options boundary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .afe_profile import PROFILE_SEARCH_FIELDS


def compile_profile_groups(backend, jl, jl_array, profiles, feature_affinities, operators):
    """Preserve profile/arity order while constructing native population groups."""
    julia_profiles = []
    for profile_index, profile in enumerate(profiles):
        profile_options: dict[str, Any] = {"name": jl.Symbol(profile["name"])}
        local_feature_affinity = feature_affinities[profile_index]
        if local_feature_affinity is not None:
            profile_options["feature_affinity"] = jl_array(
                local_feature_affinity
            )
        if profile.get("operator_affinity") is not None:
            raw_affinity = profile["operator_affinity"]
            max_arity = max(operators.keys()) if operators else 2
            if isinstance(raw_affinity, Mapping):
                extra = set(raw_affinity) - set(range(1, max_arity + 1))
                if extra:
                    raise ValueError(
                        f"Profile operator_affinity contains unconfigured arities: {sorted(extra)}"
                    )
                missing = [
                    arity
                    for arity in range(1, max_arity + 1)
                    if arity not in raw_affinity
                ]
                if missing:
                    raise ValueError(
                        "Each population operator_affinity mapping must provide "
                        f"all arities; missing {missing}"
                    )
                matrices = [
                    raw_affinity[arity] for arity in range(1, max_arity + 1)
                ]
            else:
                matrices = list(raw_affinity)
            if len(matrices) != max_arity:
                raise ValueError(
                    "Each population operator_affinity must contain one matrix per arity"
                )
            matrix_vector = jl.seval(
                "(xs...) -> Matrix{Float64}[Matrix{Float64}(x) for x in xs]"
            )
            profile_options["operator_affinity"] = matrix_vector(
                *[
                    jl_array(np.asarray(matrix, dtype=float))
                    for matrix in matrices
                ]
            )
        julia_profile = backend.IslandProfile(**profile_options)
        julia_profiles.append(
            backend.PopulationProfileGroup(
                julia_profile, float(profile["share"])
            )
        )
    return jl_array(julia_profiles)


def attach_profile_search_controls(
    backend, jl, options, profiles, *, annealing, alpha, operator_affinity_overrides
):
    """Attach local controls only when present; leave older backends untouched otherwise."""
    if profiles is None:
        return options
    local_controls = {
        profile["name"]: {
            key: value
            for key, value in profile.items()
            if key in PROFILE_SEARCH_FIELDS
        }
        for profile in profiles
    }
    if any(local_controls.values()):
        return backend.with_profile_search_controls(
            options,
            jl.Dict(
                [
                    jl.Pair(
                        jl.Symbol(name),
                        jl.Dict(
                            [
                                jl.Pair(jl.Symbol(key), value)
                                for key, value in controls.items()
                            ]
                        ),
                    )
                    for name, controls in local_controls.items()
                    if controls
                ]
            ),
            annealing=annealing,
            alpha=alpha,
            operator_affinity_overrides=operator_affinity_overrides,
        )
    return options
