"""User-defined profile configuration and feature visibility."""

from collections.abc import Mapping, Sequence
from numbers import Integral, Real

import numpy as np

from .operator_generation import (
    OPERATOR_GENERATION_FIELDS,
    normalize_generation_exploration,
    normalize_generation_weights,
)

from .migration import MIGRATION_PROFILE_FIELDS
from .semantic import (
    SEMANTIC_PROFILE_FIELDS,
    normalize_semantic_config,
    semantic_weight,
)

PROFILE_WEIGHT_FIELDS = {
    "weight_" + name
    for name in (
        "add_node",
        "insert_node",
        "delete_node",
        "do_nothing",
        "mutate_constant",
        "mutate_operator",
        "mutate_feature",
        "swap_operands",
        "rotate_tree",
        "randomize",
        "simplify",
        "optimize",
        "backsolve",
    )
}
PROFILE_SEARCH_FIELDS = PROFILE_WEIGHT_FIELDS | {
    "crossover_probability",
    "annealing",
    "alpha",
    "perturbation_factor",
    "probability_negate_constant",
    "skip_mutation_failures",
    "mutation_affinity",
    "mutation_affinity_strength",
    "mutation_affinity_exploration",
}
RNN_PROFILE_FIELDS = {
    "rnn_gpsr_seeding",
    "rnn_gpsr_seed_fraction",
    "rnn_gpsr_diversity_fraction",
}
PROFILE_FIELDS = (
    RNN_PROFILE_FIELDS
    | PROFILE_SEARCH_FIELDS
    | SEMANTIC_PROFILE_FIELDS
    | MIGRATION_PROFILE_FIELDS
    | OPERATOR_GENERATION_FIELDS
    | {
        "name",
        "share",
        "afe",
        "operator_affinity",
        "feature_affinity",
        "forbidden_features",
    }
)


def _matrix(value, label, *, allow_empty=False):
    if np.iscomplexobj(value):
        raise ValueError(f"{label} must be a real matrix")
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a real matrix") from exc
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or (not allow_empty and matrix.shape[0] == 0)
    ):
        raise ValueError(
            f"{label} must be a {'square' if allow_empty else 'nonempty square'} matrix"
        )
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError(f"{label} must contain finite nonnegative weights")
    return matrix


def normalize_profiles(population_profiles, populations):
    """Validate share-based profiles without mutating constructor parameters."""
    entries = population_profiles
    if entries is None:
        return None
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise TypeError("Population profiles must be a sequence of mappings")
    if not entries:
        raise ValueError("Population profiles must not be empty")
    if (
        not isinstance(populations, Integral)
        or isinstance(populations, bool)
        or populations < 1
    ):
        raise ValueError("populations must be a positive integer")
    result, names = [], set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TypeError("Population profiles must be mappings")
        unsupported = set(entry) - PROFILE_FIELDS
        if unsupported:
            raise ValueError(
                "Unsupported population profile field(s): "
                + ", ".join(sorted(map(str, unsupported)))
            )
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Each population profile must define a nonempty string name"
            )
        if name in names:
            raise ValueError("Population profile names must be unique")
        names.add(name)
        normalized = dict(entry)
        for key in OPERATOR_GENERATION_FIELDS & entry.keys():
            if entry[key] is None:
                normalized.pop(key)
            elif key == "operator_generation_weights":
                normalized[key] = normalize_generation_weights(entry[key])
            else:
                normalized[key] = normalize_generation_exploration(entry[key])
        for key in RNN_PROFILE_FIELDS & entry.keys():
            value = entry[key]
            if value is None:
                normalized.pop(key)
            elif key == "rnn_gpsr_seeding":
                if not isinstance(value, bool):
                    raise TypeError(f"Profile {key} must be a bool or None")
            else:
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                    raise TypeError(f"Profile {key} must be a real number or None")
                if not np.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Profile {key} must be finite in [0, 1]")
                normalized[key] = float(value)
        for key in SEMANTIC_PROFILE_FIELDS & entry.keys():
            if entry[key] is None:
                normalized.pop(key)
            elif key == "semantic_backprop":
                normalized[key] = normalize_semantic_config(entry[key])
            else:
                normalized[key] = semantic_weight(entry[key], f"Profile {key}")
        for key in MIGRATION_PROFILE_FIELDS & entry.keys():
            value = entry[key]
            if value is None:
                normalized.pop(key)
            else:
                normalized[key] = semantic_weight(value, f"Profile {key}")
        for key in PROFILE_SEARCH_FIELDS & entry.keys():
            value = entry[key]
            if value is None:
                normalized.pop(key)
            elif key in {"annealing", "skip_mutation_failures"}:
                if not isinstance(value, bool):
                    raise TypeError(f"Profile {key} must be a bool or None")
            elif key == "mutation_affinity":
                if not isinstance(value, str) or value not in {"family", "none"}:
                    raise ValueError(
                        "Profile mutation_affinity must be 'family' or 'none'"
                    )
            else:
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                    raise TypeError(f"Profile {key} must be a real number or None")
                value = float(value)
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"Profile {key} must be finite and nonnegative")
                if key in {"alpha", "mutation_affinity_strength"} and value == 0:
                    raise ValueError(f"Profile {key} must be positive")
                if (
                    key
                    in {
                        "crossover_probability",
                        "probability_negate_constant",
                        "mutation_affinity_exploration",
                    }
                    and value > 1
                ):
                    raise ValueError(f"Profile {key} must be in [0, 1]")
                normalized[key] = value
        if "share" not in entry:
            raise ValueError("Each population profile must define share")
        try:
            if isinstance(entry["share"], (bool, np.bool_)):
                raise TypeError("boolean share")
            share = float(entry["share"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Population profile share must be numeric") from exc
        if not np.isfinite(share) or share <= 0:
            raise ValueError("Population profile share must be finite and positive")
        normalized["share"] = share
        if not isinstance(entry.get("afe", False), bool):
            raise TypeError("Profile afe must be a bool")
        affinity = entry.get("operator_affinity")
        if affinity is not None:
            if isinstance(affinity, Mapping) and any(
                not isinstance(arity, Integral) or isinstance(arity, bool) or arity < 1
                for arity in affinity
            ):
                raise ValueError(
                    "Profile operator_affinity keys must be positive integer arities"
                )
            matrices = affinity.values() if isinstance(affinity, Mapping) else affinity
            if isinstance(matrices, (str, bytes)):
                raise TypeError("Profile operator_affinity must contain matrices")
            for value in matrices:
                matrix = _matrix(value, "Profile operator_affinity", allow_empty=True)
                if matrix.size and np.any(~np.any(matrix > 0, axis=1)):
                    raise ValueError(
                        "Profile operator_affinity must leave each source a positive destination"
                    )
        if entry.get("feature_affinity") is not None and not callable(
            entry["feature_affinity"]
        ):
            _matrix(entry["feature_affinity"], "Profile feature_affinity")
        result.append(normalized)
    if not np.isclose(sum(p["share"] for p in result), 1.0, rtol=1e-10, atol=1e-10):
        raise ValueError("Population profile shares must sum to 1.0")
    if int(populations) < len(result):
        raise ValueError("populations must be at least the number of profiles")
    # Mirror the backend's stable largest-remainder allocation before fit resets
    # any state. A tiny positive share can otherwise receive zero populations.
    shares = np.asarray([p["share"] for p in result], dtype=float)
    ideal = (shares / shares.sum()) * populations
    counts = [int(value) for value in ideal]
    remaining = int(populations) - sum(counts)
    if not 0 <= remaining <= len(result):
        raise ValueError("Population profile quota rounding produced invalid counts")
    order = sorted(range(len(result)), key=lambda i: (counts[i] - ideal[i], i))
    for index in order[:remaining]:
        counts[index] += 1
    if any(count == 0 for count in counts):
        raise ValueError(
            "Each profile must receive at least one population; increase populations or share"
        )
    return result


def generated_feature_profile(profiles):
    """Return the explicitly marked generated-feature receiver, if any."""
    return next((p["name"] for p in profiles or [] if p.get("afe", False)), None)


def validate_profile_features(profiles, *, afe_enabled: bool) -> None:
    """Validate before preprocessing or resetting fitted state."""
    if profiles is None:
        return
    if any(not isinstance(profile, Mapping) for profile in profiles):
        raise TypeError("Population profiles must be mappings")
    receivers = sum(p.get("afe", False) for p in profiles)
    if afe_enabled and receivers != 1:
        raise ValueError("AFE with profiles requires exactly one profile with afe=True")
    if not afe_enabled and receivers:
        raise ValueError("Profile afe=True requires auto_feature_engineering=True")
    bans_by_name = {}
    for profile in profiles:
        name = profile["name"]
        forbidden = profile.get("forbidden_features", [])
        if isinstance(forbidden, (str, bytes)) or not isinstance(forbidden, Sequence):
            raise TypeError(
                "forbidden_features must be a sequence of original feature names"
            )
        if any(not isinstance(value, str) for value in forbidden):
            raise TypeError("forbidden_features must contain original feature names")
        bans = frozenset(forbidden)
        if name in bans_by_name and bans_by_name[name] != bans:
            raise ValueError(
                "Populations with the same profile name must have identical forbidden_features"
            )
        bans_by_name[name] = bans


def resolve_profile_feature_affinities(
    profiles, raw_names, search_names, *, afe_enabled
):
    """Resolve matrix builders once, after generated/selected names are known."""
    if profiles is None:
        return []
    afe_profile = generated_feature_profile(profiles)
    matrices = []
    for profile in profiles:
        basis = (
            raw_names
            if afe_enabled and profile["name"] != afe_profile
            else search_names
        )
        value = profile.get("feature_affinity")
        if callable(value):
            value = value(tuple(map(str, basis)))
            if value is None:
                raise ValueError(
                    "Profile feature_affinity builder must return a matrix"
                )
        if value is not None:
            value = _matrix(value, "Profile feature_affinity")
            expected = len(basis)
            if value.shape != (expected, expected):
                raise ValueError(
                    f"Profile {profile['name']} feature_affinity must match "
                    f"{'original input' if afe_enabled and profile['name'] != afe_profile else 'final search'} features ({expected}, {expected})"
                )
        matrices.append(value)
    return matrices


def build_feature_scope(
    profiles,
    raw_names,
    search_names,
    proposals,
    *,
    afe_enabled,
    affinity,
    local_affinities=None,
    mutation_affinity="family",
):
    """Resolve original names and generated dependencies after feature selection."""
    validate_profile_features(profiles, afe_enabled=afe_enabled)
    afe_profile = generated_feature_profile(profiles)
    if profiles is None:
        return None
    if local_affinities is None:
        local_affinities = resolve_profile_feature_affinities(
            profiles,
            raw_names,
            search_names,
            afe_enabled=afe_enabled,
        )
    if not (afe_enabled or any(p.get("forbidden_features") for p in profiles)):
        return None
    original = {str(name): i + 1 for i, name in enumerate(raw_names)}
    if len(original) != len(raw_names):
        raise ValueError("Original feature names must be unique")
    dependencies = {
        p.name: {str(raw_names[i]) for i in p.input_indices} for p in proposals
    }
    raw_indices = [original.get(str(name), 0) for name in search_names]
    if not afe_enabled:
        # The existing no-AFE affinity API addresses the final search columns.
        raw_indices = list(range(1, len(search_names) + 1))
        if affinity is not None and np.shape(affinity) != (
            len(search_names),
            len(search_names),
        ):
            raise ValueError(
                "Global feature_affinity must match the final search features when AFE is disabled"
            )
    elif affinity is not None and np.shape(affinity) != (
        len(raw_names),
        len(raw_names),
    ):
        raise ValueError(
            "With AFE profiles, global feature_affinity must match the original input features"
        )
    masks = {}
    report = {}
    for profile, local_affinity in zip(profiles, local_affinities, strict=True):
        profile_id = str(profile["name"])
        bans = set(profile.get("forbidden_features", []))
        unknown = bans - original.keys()
        if unknown:
            raise ValueError(f"Unknown forbidden original features: {sorted(unknown)}")
        mask = []
        for name in map(str, search_names):
            generated = name not in original
            if generated and name not in dependencies:
                raise ValueError(f"Missing AFE provenance for feature {name}")
            sources = dependencies[name] if generated else {name}
            mask.append(
                (not generated or profile_id == afe_profile) and not (sources & bans)
            )
        if not any(mask):
            raise ValueError(
                f"Profile {profile_id} has no legal input features after feature selection"
            )
        masks[profile_id] = mask
        report[profile_id] = {
            "available_features": [
                str(name) for name, ok in zip(search_names, mask, strict=True) if ok
            ],
            "uniform_feature_sampling": local_affinity is None
            and (
                profile_id == afe_profile
                or affinity is None
                or profile.get("mutation_affinity", mutation_affinity) == "none"
            ),
        }
    return raw_indices, masks, report
