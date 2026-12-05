"""Construct a small shared pool of training-derived native expression guesses."""

from hashlib import sha256
from itertools import combinations, combinations_with_replacement
from numbers import Integral

import numpy as np


_UNARY = {"sin": np.sin, "cos": np.cos, "exp": np.exp, "tanh": np.tanh}


def _atoms(x, names, indices, unary):
    atoms = {names[i]: x[:, i] for i in indices}
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for i, j in combinations_with_replacement(indices, 2):
            atoms[f"({names[i]} * {names[j]})"] = x[:, i] * x[:, j]
        for i in indices:
            scale = x[:, i].std()
            if not np.isfinite(scale) or scale == 0:
                continue
            for frequency in sorted({1., 0.5 / scale, 1. / scale, 2. / scale}):
                arg = names[i] if frequency == 1 else f"({float(frequency)!r} * {names[i]})"
                for name in unary:
                    atoms[f"{name}({arg})"] = _UNARY[name](float(frequency) * x[:, i])
    return atoms


def _fit_terms(terms, values, y, folds, baseline):
    basis = np.column_stack([values[t] for t in terms])
    if not np.isfinite(basis).all():
        return None

    def coefficients(train):
        block = basis[train]
        center, scale = block.mean(axis=0), block.std(axis=0)
        if not np.all(np.isfinite(scale)) or np.any(scale == 0):
            return None
        weights, _, rank, _ = np.linalg.lstsq(
            (block - center) / scale, y[train] - y[train].mean(), rcond=None
        )
        if rank != len(terms) or np.any(np.abs(weights) <= np.finfo(float).eps * y[train].std()):
            return None
        slopes = weights / scale
        return np.r_[y[train].mean() - slopes @ center, slopes]

    scores = []
    for k, (train, valid) in enumerate(folds):
        coef = coefficients(train)
        if coef is None:
            return None
        error = y[valid] - (coef[0] + basis[valid] @ coef[1:])
        scores.append(1 - error @ error / baseline[k])
    score = float(min(scores))
    if not np.isfinite(score) or score <= 0:
        return None
    coef = coefficients(slice(None))
    if coef is None or not np.isfinite(coef).all():
        return None
    eps = 64 * np.finfo(float).eps
    pieces = []
    if abs(coef[0]) > eps * max(abs(y.mean()), y.std()):
        pieces.append(repr(float(coef[0])))
    for term, weight in zip(terms, coef[1:]):
        pieces.append(term if abs(weight - 1) <= eps else f"({float(weight)!r} * {term})")
    return " + ".join(pieces), score


def plan_profile_guesses(X, y, feature_names, *, groups, unary_operators,
                         binary_operators, grouped, max_guesses=6):
    """Return native guess strings and their training-evidence report.

    Each named group supplies `features` (empty or omitted means all columns)
    and optional preferred unary `operators`. A common pool also uses all
    features and supported configured unary operators. The basis uses variables,
    pairwise products, and sin/cos/exp/tanh at a few fixed scales. Each pool
    examines at most eight evenly spaced columns and 256 sampled training rows.
    The six best single terms in each pool can form two-term affine guesses.

    A candidate must beat the training-fold mean on both held-out halves. The
    score is the smaller fractional squared-error improvement. With `grouped`,
    reserve one distinct proposal per named group in order of best score, then
    fill by overall score. Otherwise use overall score throughout. Pass the
    result to the estimator's shared `guesses` parameter. Both modes use
    exactly the same candidate library, scoring rules and maximum count.
    """
    if not isinstance(max_guesses, Integral) or max_guesses < 0:
        raise ValueError("max_guesses must be a nonnegative integer")
    report = dict(grouped=bool(grouped), max_guesses=int(max_guesses), rows_used=0,
                  library_size=0, library_sha256=None, group_features={}, selected=[])
    if max_guesses == 0 or not {"+", "*"} <= set(binary_operators):
        report["reason"] = "zero_budget_or_missing_operators"
        return [], report
    names = list(feature_names)
    if len(set(names)) != len(names) or any(not n.isidentifier() for n in names):
        raise ValueError("feature names must be distinct identifiers for native expressions")
    x, target = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(names) or target.shape != (len(x),):
        raise ValueError("expected a row-by-feature matrix and one target per row")
    if len(y) < 32 or not names:
        report["reason"] = "insufficient_training_data"
        return [], report
    rows = np.random.default_rng(0).choice(len(y), min(256, len(y)), replace=False)
    x, target = x[rows], target[rows]
    report["rows_used"] = len(rows)
    if not np.isfinite(target).all() or target.std() == 0:
        report["reason"] = "invalid_or_constant_target"
        return [], report
    left, right = np.array_split(np.arange(len(rows)), 2)
    folds = [(left, right), (right, left)]
    baseline = [np.sum((target[v] - target[t].mean())**2) for t, v in folds]
    if min(baseline) <= 0:
        report["reason"] = "constant_fold"
        return [], report

    available = set(unary_operators) & _UNARY.keys()
    values, fitted, members = {}, {}, {}
    def score(terms):
        if terms not in fitted:
            fitted[terms] = _fit_terms(terms, values, target, folds, baseline)
        return fitted[terms]

    # None is the common pool. Only explicitly named groups reserve a slot.
    for name, group in [*groups.items(), (None, {})]:
        requested = group.get("features")
        specified = set(requested) if requested is not None else set()
        unknown = specified - set(names)
        if unknown:
            raise ValueError(f"unknown features for group {name!r}: {sorted(unknown)}")
        indices = [i for i, n in enumerate(names) if not specified or n in specified]
        if len(indices) > 8:
            indices = [indices[i] for i in np.linspace(0, len(indices)-1, 8, dtype=int)]
        if name is not None:
            report["group_features"][name] = [names[i] for i in indices]
        preferred = set(group.get("operators") or ())
        unary = sorted(available if not preferred else available & preferred)
        atoms = _atoms(x, names, indices, unary)
        values.update(atoms)
        singles = [(t,) for t in atoms if score((t,)) is not None]
        singles.sort(key=lambda t: (-score(t)[1], t))
        pairs = [tuple(sorted((a[0], b[0]))) for a, b in combinations(singles[:6], 2)]
        for terms in singles + pairs:
            result = score(terms)
            if result is None:
                continue
            text, skill = result
            candidate = members.setdefault(text, dict(equation=text, skill=skill, groups=[]))
            if name is not None and name not in candidate["groups"]:
                candidate["groups"].append(name)

    ranked = sorted(members.values(), key=lambda r: (-r["skill"], len(r["equation"]), r["equation"]))
    report["library_size"] = len(ranked)
    report["library_sha256"] = sha256("\n".join(
        f"{r['skill'].hex()} {r['equation']}" for r in ranked).encode()).hexdigest()
    selected = {}
    if grouped:
        nominees = {g: [r for r in ranked if g in r["groups"]] for g in groups}
        order = sorted((g for g in nominees if nominees[g]), key=lambda g: (-nominees[g][0]["skill"], g))
        for group in order:
            candidate = next((r for r in nominees[group] if r["equation"] not in selected), None)
            if candidate is not None and len(selected) < max_guesses:
                selected[candidate["equation"]] = dict(**candidate, reserved_for=group)
    for r in ranked:
        if len(selected) >= max_guesses:
            break
        selected.setdefault(r["equation"], dict(**r, reserved_for=None))
    report.update(selected=list(selected.values()), reason="planned" if selected else "no_predictive_guess")
    return list(selected), report
