"""Relative weights for ordinary intra/inter Profile migration channels."""

from .semantic import semantic_weight

MIGRATION_PROFILE_FIELDS = {
    "migration_intra_profile_weight",
    "migration_inter_profile_weight",
}


def validate_migration_weights(intra, inter):
    semantic_weight(intra, "migration_intra_profile_weight")
    semantic_weight(inter, "migration_inter_profile_weight")


def attach_migration_options(sr, jl, options, intra, inter, profiles):
    """Send scalars only; Julia resolves independent per-Profile overrides."""
    local = {}
    for profile in profiles or []:
        fields = {
            key: float(value)
            for key, value in profile.items()
            if key in MIGRATION_PROFILE_FIELDS and value is not None
        }
        if fields:
            local[profile["name"]] = fields
    controls = (
        jl.Dict(
            [
                jl.Pair(
                    jl.Symbol(name),
                    jl.Dict(
                        [
                            jl.Pair(jl.Symbol(key), value)
                            for key, value in fields.items()
                        ]
                    ),
                )
                for name, fields in local.items()
            ]
        )
        if local
        else jl.seval("Dict{Symbol,Any}()")
    )
    return sr.with_profile_migration(
        options,
        migration_intra_profile_weight=float(intra),
        migration_inter_profile_weight=float(inter),
        profile_controls=controls,
    )
