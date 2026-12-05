"""Infer a short denominator while leaving an additive background outside it."""

from itertools import combinations

import numpy as np

from .profile_amplitude_guesses import plan_profile_amplitude_guesses
from .profile_directional_guesses import _calc, _projector, _rounded
from .profile_sparse_guesses import _catalog, _inverse, _limits, _linear


def _basis(x, names, unary, train, target):
    atoms = [a for a in _catalog(x, names, unary)
             if a.degree in (1, 2) or (a.degree == 3 and len(a.features) == 1)
             or (a.op and a.frequency == 1.)]
    if not atoms:
        return None
    values = np.column_stack([a.values for a in atoms])
    scale = np.max(abs(values[train]), axis=0)
    scale[scale == 0] = 1.
    features = values / scale
    bank = np.column_stack((np.ones(len(x)), features))
    raw = [i + 1 for i, atom in enumerate(atoms) if atom.degree == 1]
    # Screen the most useful additional background columns when many inputs
    # would leave too few observations to identify a denominator.
    keep = min(32, len(train) // 6)
    linear = [0, *raw]
    if len(linear) > keep:
        return None
    if bank.shape[1] > keep:
        q = _projector(bank[train][:, linear])
        rest = [i for i in range(1, bank.shape[1]) if i not in raw]
        unexplained = bank[train][:, rest] - q @ (q.T @ bank[train][:, rest])
        score = abs(target[train] @ unexplained) / np.maximum(
            np.linalg.norm(unexplained, axis=0), 1e-15)
        selected = linear + [rest[j] for j in np.argsort(-score)[:keep-len(linear)]]
    else:
        selected = list(range(bank.shape[1]))
    return atoms, bank, np.r_[1., scale], selected


def _denominator(bank, background, target, rows, support):
    """Relax y*D = B*D + N to a small linear subspace to identify D.

    Only products with the nominated denominator support enter the relaxation.
    The subsequent original-scale fit reinstates one shared background B.
    """
    factors = bank[rows][:, [0, *support]]
    basis = background[rows]
    span = np.column_stack([basis * col[:, None] for col in factors.T])
    if span.shape[1] >= len(rows) * .85:
        return None
    q, singular, _ = np.linalg.svd(span, full_matrices=False)
    q = q[:, singular > 1e-12 * singular[0]]
    response = target[rows, None] * factors
    residual = response - q @ (q.T @ response)
    scale = np.linalg.norm(response, axis=0)
    if min(scale) <= 0:
        return None
    _, singular, vt = np.linalg.svd(residual / scale, full_matrices=False)
    weights = vt[-1] / scale
    weights /= max(abs(weights))
    weights[abs(weights) < 1e-9] = 0.
    if max(abs(weights[1:])) < 1e-9:
        return None
    return float(singular[-1]), weights


def _supports(bank, background, target, train, atoms):
    singles = []
    for j, atom in enumerate(atoms, 1):
        if atom.degree > 2:
            continue
        solution = _denominator(bank, background, target, train, (j,))
        if solution is not None:
            singles.append((solution[0], j))
    singles.sort()
    best = [j for _, j in singles[:5]]
    supports = {(j,) for j in best}
    supports.update(combinations(sorted(best), 2))
    leading_fields = set().union(*(atoms[j-1].features for j in best))
    for degree in (1, 2):
        one_field = [i for i, a in enumerate(atoms, 1) if a.degree == degree
                     and len(a.features) == 1 and a.features <= leading_fields]
        supports.update(combinations(one_field, 2))
    # A shifted square may have little separate support for its linear term.
    for j in best:
        same = [i for i, a in enumerate(atoms, 1)
                if a.degree in (1, 2) and a.features == atoms[j-1].features]
        if 1 < len(same) <= 3:
            supports.add(tuple(same))
    return sorted(supports, key=lambda indices: (len(indices), indices)), len(singles)


def _sparse_coefficients(matrix, target):
    """Orthogonal forward selection in the joint B and N/D design."""
    norms = np.linalg.norm(matrix, axis=0)
    active = norms > 1e-14
    design = matrix / np.where(active, norms, 1.)
    remaining = design.copy()
    residual = target.copy()
    columns = []
    tolerance = 1e-8 * max(np.linalg.norm(target - target.mean()), 1e-100)
    for _ in range(min(12, len(norms))):
        lengths = np.linalg.norm(remaining, axis=0)
        eligible = active & (lengths > 1e-9)
        if not eligible.any():
            break
        gains = np.where(eligible, abs(residual @ remaining) / np.maximum(lengths, 1e-15), -1.)
        j = int(gains.argmax())
        columns.append(j)
        active[j] = False
        unit = remaining[:, j] / lengths[j]
        remaining -= np.outer(unit, unit @ remaining)
        weights = np.linalg.lstsq(design[:, columns], target, rcond=1e-12)[0]
        residual = target - design[:, columns] @ weights
        if np.linalg.norm(residual) <= tolerance:
            coeff = np.zeros(len(norms))
            coeff[columns] = weights / norms[columns]
            coeff[abs(coeff) * norms <= tolerance] = 0.
            return coeff
    return None


def _render(bank, background, selected, scale, atoms, target, train, support, denominator):
    den_indices = [0, *support]
    d = bank[train][:, den_indices] @ denominator
    if np.min(abs(d)) <= 1e-10 * np.max(abs(d)):
        return None
    basis = background[train]
    weights = _sparse_coefficients(np.column_stack((basis, basis / d[:, None])), target[train])
    if weights is None:
        return None
    bg, num = np.split(weights, 2)
    num = num / scale[selected]
    bg = bg / scale[selected]
    denominator = denominator / scale[den_indices]
    normal = denominator[0]
    if abs(normal) < 1e-8 * max(abs(denominator)):
        normal = denominator[np.argmax(abs(denominator))]
    denominator, num = denominator / normal, num / normal

    def polynomial(coeff, indices):
        coeff = [(_rounded(w) or float(w)) if w else 0. for w in coeff]
        return _linear(coeff[0], [atoms[i-1].text for i in indices[1:]], coeff[1:])

    if not np.any(num):
        return None
    fraction = f"({polynomial(num, selected)} / {polynomial(denominator, den_indices)})"
    return f"({polynomial(bg, selected)} + {fraction})" if np.any(bg) else fraction


def _verified(x, y, names, unary, binary, maxsize, maxdepth, report):
    left, right = np.array_split(np.arange(len(y)), 2)
    folds = [(left, right), (right, left), (np.arange(len(y)), np.arange(len(y)))]
    links = ["identity"] + [name for name in ("tanh", "exp", "neg_exp")
                            if ("exp" if name == "neg_exp" else name) in unary]
    for link in links:
        target = _inverse(y, link)
        if target is None:
            continue
        catalog = _basis(x, names, unary, left, target)
        if catalog is None:
            continue
        atoms, bank, scale, selected = catalog
        background = bank[:, selected]
        supports, singles = _supports(bank, background, target, left, atoms)
        report["denominator_screens"] += singles
        verified = []
        for support in supports:
            error = 0.
            for train, valid in folds:
                fit = _denominator(bank, background, target, train, support)
                report["denominator_screens"] += 1
                if fit is None or fit[0] > 1e-7:
                    break
                report["partial_ratio_fits"] += 1
                expression = _render(bank, background, selected, scale, atoms, target,
                                     train, support, fit[1])
                if expression is None:
                    break
                if link != "identity":
                    op = "exp" if link == "neg_exp" else link
                    expression = f"{op}({expression})"
                    if link == "neg_exp":
                        expression = f"(-1.0 * {expression})"
                size, depth = _limits(expression, unary, binary)
                if size > maxsize or depth > maxdepth:
                    break
                pred = _calc(expression, x[valid], names)
                loss = np.mean((pred - y[valid])**2) / np.mean((y[valid] - y[train].mean())**2)
                if not np.isfinite(loss) or loss > 1e-10:
                    break
                error = max(error, float(loss))
            else:
                verified.append(dict(equation=expression, cv_relative_mse=error, complexity=size,
                                     depth=depth, family="partial_rational", link=link,
                                     source="verified_partial_rational", refined=True))
        if verified:
            return min(verified, key=lambda r: (r["complexity"], r["cv_relative_mse"]))
    return None


def plan_profile_partial_rational_guesses(X, y, feature_names, *, groups, unary_operators,
                                         binary_operators, grouped, max_guesses=6,
                                         maxsize=38, maxdepth=13):
    """Retain a verified V6 guess or try a sparse additive background and fraction.

    Discover short denominator supports on the first training half. Refit their
    coefficients and jointly fit numerator and background on each half. Only
    expressions with original-scale relative MSE <= 1e-10 on both held-out
    folds and the final training refit may take one ordinary proposal slot.
    """
    unary, binary = set(unary_operators), set(binary_operators)
    guesses, base = plan_profile_amplitude_guesses(
        X, y, feature_names, groups=groups, unary_operators=unary, binary_operators=binary,
        grouped=grouped, max_guesses=max_guesses, maxsize=maxsize, maxdepth=maxdepth)
    report = dict(base, denominator_screens=0, partial_ratio_fits=0, verified_partial_ratios=0)
    if base["verified_count"] or base["verified_amplitudes"] or not base["rows_used"] or "/" not in binary:
        return guesses, report
    y = np.asarray(y, dtype=float)
    rows = np.random.default_rng(0).choice(len(y), min(512, len(y)), replace=False)
    ids = np.linspace(0, len(feature_names)-1, min(8, len(feature_names)), dtype=int)
    names = [feature_names[i] for i in ids]
    with np.errstate(all="ignore"):
        item = _verified(np.asarray(X, dtype=float)[rows][:, ids], y[rows], names, unary,
                         binary, maxsize, maxdepth, report)
    if item is None:
        return guesses, report
    chosen = {item["equation"]: item}
    for row in base["selected"]:
        if len(chosen) == max_guesses:
            break
        chosen.setdefault(row["equation"], row)
    report.update(verified_partial_ratios=1, reason="verified_partial_rational_with_exploration",
                  selected=list(chosen.values()))
    return list(chosen), report
