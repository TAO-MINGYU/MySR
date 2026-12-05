"""Recover a fitted Gaussian envelope inside an invertible response link."""

import numpy as np

from .profile_amplitude_guesses import _fit, _starts
from .profile_directional_guesses import _calc, _center_columns, _rounded
from .profile_partial_rational_guesses import plan_profile_partial_rational_guesses
from .profile_sparse_guesses import _catalog, _inverse, _limits, _linear, _weighted


def _linear_text(values, terms, center, scale, response_scale):
    weights = values[1:].copy()
    weights[abs(weights) <= 2e-7 * max(response_scale, max(abs(weights)))] = 0.
    weights /= scale
    offset = values[0] - weights @ center
    if abs(offset) < 2e-7 * max(response_scale, abs(values[0])):
        offset = 0.
    return _linear(_rounded(offset), terms, [_rounded(w) for w in weights])


def _expression(fit, columns, atoms, center, scale, target_scale, link):
    params, background, amplitude = fit
    slopes = params[:-1].copy()
    slopes[abs(slopes) <= 2e-7*max(1., np.max(abs(slopes)))] = 0.
    if not np.any(slopes):
        return None
    slopes /= scale[columns]
    pivot = slopes[np.argmax(abs(slopes))]
    # Factoring the largest slope out of the square identifies its coefficient
    # even when the fitted slopes themselves contain an irrational square root.
    offset = (params[-1] - slopes @ center[columns]) / pivot
    offset = 0. if abs(offset) < 2e-7 else _rounded(offset)
    terms = [a.text for a in atoms]
    axis = _linear(offset, [terms[i] for i in columns], [_rounded(k/pivot) for k in slopes])
    exponent = _weighted(_rounded(-pivot**2), f"({axis} * {axis})")
    envelope = f"exp({exponent})"
    amp = _linear_text(amplitude, terms, center, scale, target_scale)
    if amp == "0.0":
        return None
    if amp != "1.0":
        envelope = f"({amp} * {envelope})"
    bg = _linear_text(background, terms, center, scale, target_scale)
    if bg != "0.0":
        envelope = f"({bg} + {envelope})"
    if link == "neg_exp":
        return f"(-1.0 * exp({envelope}))"
    return envelope if link == "identity" else f"{link}({envelope})"


def _verified_envelope(x, y, names, groups, unary, binary, grouped, maxsize, maxdepth, report):
    left, right = np.array_split(np.arange(len(y)), 2)
    all_rows = np.arange(len(y))
    folds = [(left, right), (right, left), (all_rows, all_rows)]
    atoms = [a for a in _catalog(x, names, set()) if a.degree <= 2]
    if len(atoms) > len(left)//4:
        atoms = [a for a in atoms if a.degree == 1]
    raw = [i for i, atom in enumerate(atoms) if atom.degree == 1]
    if not raw:
        return None
    z, center, scale = _center_columns(np.column_stack([a.values for a in atoms]), left)
    basis = np.column_stack((np.ones(len(x)), z))
    links = (["tanh"] if "tanh" in unary else []) + ["identity", "exp", "neg_exp"]
    for link in links:
        target = _inverse(y, link)
        if target is None:
            continue
        starts = _starts(z, raw, basis, target, left, ["gaussian"], groups,
                         [a.text for a in atoms], grouped)
        for amplitude in ([0], [0, *[i+1 for i in raw]]):
            for op, (_, active, direction, phase, roles), allow_extra in starts:
                columns = raw if allow_extra else [raw[i] for i in active]
                initial = direction if allow_extra else direction[list(active)]
                error = 0.
                for train, valid in folds:
                    fit = _fit(z, basis, target, train, op, columns, initial, phase, amplitude)
                    report["linked_envelope_fits"] += 1
                    expression = _expression(fit, columns, atoms, center, scale, target[train].std(), link)
                    if expression is None:
                        break
                    size, depth = _limits(expression, unary, binary)
                    if size > maxsize or depth > maxdepth:
                        break
                    yhat = _calc(expression, x[valid], names)
                    loss = np.mean((yhat-y[valid])**2) / np.mean((y[valid]-y[train].mean())**2)
                    if not np.isfinite(loss) or loss > 1e-10:
                        break
                    error = max(error, float(loss))
                else:
                    return dict(equation=expression, cv_relative_mse=error, complexity=size,
                                depth=depth, family="linked_gaussian", link=link, roles=list(roles),
                                source="verified_linked_envelope", refined=True)
    return None


def plan_profile_linked_envelope_guesses(X, y, feature_names, *, groups, unary_operators,
                                        binary_operators, grouped, max_guesses=6,
                                        maxsize=38, maxdepth=13):
    """Preserve verified guesses, then test a Gaussian in admissible response coordinates.

    Constant amplitudes precede affine amplitudes. Both fits use the same
    training split and the emitted expression must predict both original-scale
    held-out halves with relative squared error no greater than 1e-10.
    """
    unary, binary = set(unary_operators), set(binary_operators)
    guesses, base = plan_profile_partial_rational_guesses(
        X, y, feature_names, groups=groups, unary_operators=unary, binary_operators=binary,
        grouped=grouped, max_guesses=max_guesses, maxsize=maxsize, maxdepth=maxdepth)
    report = dict(base, linked_envelope_fits=0, verified_linked_envelopes=0)
    if (base["verified_count"] or base["verified_amplitudes"] or base["verified_partial_ratios"]
            or not base["rows_used"] or "exp" not in unary):
        return guesses, report
    y = np.asarray(y, dtype=float)
    rows = np.random.default_rng(0).choice(len(y), min(512, len(y)), replace=False)
    ids = np.linspace(0, len(feature_names)-1, min(8, len(feature_names)), dtype=int)
    names = [feature_names[i] for i in ids]
    with np.errstate(all="ignore"):
        item = _verified_envelope(np.asarray(X, dtype=float)[rows][:, ids], y[rows], names,
                                  groups, unary, binary, grouped, maxsize, maxdepth, report)
    if item is None:
        return guesses, report
    chosen = {item["equation"]: item}
    for row in base["selected"]:
        if len(chosen) == max_guesses:
            break
        chosen.setdefault(row["equation"], row)
    report.update(verified_linked_envelopes=1, reason="verified_linked_envelope_with_exploration",
                  selected=list(chosen.values()))
    return list(chosen), report
