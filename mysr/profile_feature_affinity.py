"""Compile a soft feature-replacement matrix for each profile and a pooled matrix."""

from collections.abc import Mapping

import numpy as np


def plan_profile_feature_affinity(feature_names, *, groups, event_weights=None):
    """Return `pooled, local, report` for use with native `feature_affinity`.

    Rows and columns follow `feature_names`, in the same order as the search
    inputs. Each group supplies a unique name, a positive share, and optional
    features. A named-group source prefers replacements in its own group.
    A source outside the current group prefers the union of other groups to
    which it belongs. An unassigned source prefers the current group. A profile
    with no feature hints always samples uniformly. The fixed preference is 3:1.

    For two or more features, each row sums to one over other columns. With one
    feature, the matrix is [[1.0]] and the native search has no possible move.
    Native visibility, dimension checks and exploration still apply at mutation.

    The global matrix averages the normalized local rows using profile shares.
    Supply optional per-profile relative feature-event frequencies in
    `event_weights` to weight by share times frequency. Missing entries mean
    one. If no feature events can occur, shares provide the nominal mixture.
    No training inputs or targets enter this calculation.
    """
    names = list(feature_names)
    index = {name: i for i, name in enumerate(names)}
    if not names or len(index) != len(names):
        raise ValueError("feature_names must be nonempty and unique")
    if isinstance(groups, Mapping):
        groups = [dict(group, name=name) for name, group in groups.items()]
    else:
        groups = list(groups)
    shares = {group["name"]: float(group["share"]) for group in groups}
    if (len(shares) != len(groups) or not all(np.isfinite(s) and s > 0 for s in shares.values())
            or not np.isclose(sum(shares.values()), 1.0, rtol=1e-10, atol=1e-10)):
        raise ValueError("profile names must be unique and positive shares must sum to one")
    event_weights = {} if event_weights is None else event_weights
    if set(event_weights) - shares.keys():
        raise ValueError("event_weights must name configured profiles")
    frequency = np.array([event_weights.get(name, 1.0) for name in shares], dtype=float)
    if not np.isfinite(frequency).all() or np.any(frequency < 0):
        raise ValueError("event_weights must be finite and nonnegative")
    mixture = np.array(list(shares.values()))
    if frequency.max() > 0:
        mixture *= frequency / frequency.max()
    mixture /= mixture.sum()

    hints = {}
    for group in groups:
        features = group.get("features")
        specified = set(features) if features is not None else set()
        if specified - index.keys():
            raise ValueError(f"unknown feature names for profile {group['name']!r}")
        hints[group["name"]] = {index[n] for n in specified}
    # Resolve each source's other named memberships once. Unassigned sources
    # have an empty set and fall back to the receiving profile's own hint.
    memberships = [set().union(*(cols for cols in hints.values() if i in cols))
                   for i in range(len(names))]
    local = {}
    for name, own in hints.items():
        matrix = np.ones((len(names), len(names)))
        if len(names) > 1:
            if own:
                for i, memberships_i in enumerate(memberships):
                    preferred = own if i in own or not memberships_i else memberships_i
                    matrix[i, list(preferred)] = 3.0
            np.fill_diagonal(matrix, 0.0)
            matrix /= matrix.sum(axis=1, keepdims=True)
        local[name] = matrix
    pooled = np.average(list(local.values()), axis=0, weights=mixture)
    report = dict(feature_names=names, preference_ratio=3.0, no_possible_move=len(names) == 1,
                  shares=shares, event_weights=dict(zip(shares, frequency.tolist())),
                  mixture_weights=dict(zip(shares, mixture.tolist())),
                  all_event_weights_zero=bool(not frequency.any()),
                  group_features={n: [names[i] for i in sorted(cols)] for n, cols in hints.items()})
    return pooled, local, report
