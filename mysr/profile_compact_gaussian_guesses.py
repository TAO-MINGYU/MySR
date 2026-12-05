"""Compact an already verified Gaussian while retaining the original proposal."""

import ast

import numpy as np

from .profile_amplitude_guesses import _fit, _starts
from .profile_directional_guesses import _calc, _center_columns
from .profile_linked_envelope_guesses import _expression
from .profile_product_gate_guesses import plan_profile_product_gate_guesses
from .profile_sparse_guesses import _catalog, _limits
from .profile_verified_guesses import _polynomial, _square, _validated


def _normalized_gaussian(text):
    tree = ast.parse(text, mode="eval")
    exponentials = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == "exp"]
    if len(exponentials) != 1:
        return None, ()
    gate = exponentials[0]
    polynomial = _polynomial(gate.args[0])
    if polynomial is None:
        return None, ()
    fields = sorted({a for powers in polynomial for a in powers})
    if not any(polynomial.get((a, a), 0.) < 0 for a in fields):
        return None, ()
    # This verified family has a negative square of an affine direction. The
    # existing rank-one factorization places its scale outside the repeated axis.
    square = _square(polynomial)
    if square is None:
        return None, fields
    gate.args[0] = ast.parse(square, mode="eval").body
    return ast.unparse(tree), fields


def _constant_amplitude(x, y, names, fields, parent, unary, binary, maxsize, maxdepth, report):
    all_rows = np.arange(len(y))
    left, right = np.array_split(all_rows, 2)
    atoms = [a for a in _catalog(x, names, set()) if a.degree <= 2]
    if len(atoms) > len(left)//4:
        atoms = [a for a in atoms if a.degree == 1]
    columns = [i for i, a in enumerate(atoms) if a.degree == 1 and a.text in fields]
    if not columns:
        return None
    # Only retry the already verified axis support, with one amplitude
    # coefficient. Each fold nominates its starting direction on its own rows.
    z, center, scale = _center_columns(np.column_stack([a.values for a in atoms]), left)
    basis = np.column_stack((np.ones(len(y)), z))
    ceiling = min(1e-10, max(1e-22, parent["cv_relative_mse"]))
    worst = 0.
    for train, valid in ((left, right), (right, left), (all_rows, all_rows)):
        starts = _starts(z, columns, basis, y, train, ["gaussian"], {},
                         [a.text for a in atoms], False)
        for op, (_, _, initial, phase, _), _ in starts:
            fit = _fit(z, basis, y, train, op, columns, initial, phase, [0])
            report["compact_gaussian_fits"] += 1
            expr = _expression(fit, columns, atoms, center, scale, y[train].std(), "identity")
            if expr is None:
                continue
            size, depth = _limits(expr, unary, binary)
            if size >= parent["complexity"] or size > maxsize or depth > maxdepth:
                continue
            pred = _calc(expr, x[valid], names)
            error = np.mean((pred-y[valid])**2) / np.mean((y[valid]-y[train].mean())**2)
            if np.isfinite(error) and error <= ceiling:
                worst = max(worst, float(error))
                break
        else:
            return None
    return dict(parent, equation=expr, complexity=size, depth=depth,
                cv_relative_mse=worst, source="verified_constant_gaussian",
                parent_equation=parent["equation"])


def plan_profile_compact_gaussian_guesses(X, y, feature_names, *, groups, unary_operators,
                                          binary_operators, grouped, max_guesses=6,
                                          maxsize=38, maxdepth=13):
    """Add at most one shorter form of a verified multicolumn Gaussian.

    Preserve the original verified rows and their order. When the queue is
    already full, only the final exploratory row can yield its slot.
    """
    unary, binary = set(unary_operators), set(binary_operators)
    guesses, base = plan_profile_product_gate_guesses(
        X, y, feature_names, groups=groups, unary_operators=unary, binary_operators=binary,
        grouped=grouped, max_guesses=max_guesses, maxsize=maxsize, maxdepth=maxdepth)
    report = dict(base, compact_gaussian_fits=0, verified_compact_gaussians=0)
    selected = base["selected"]
    parents = [r for r in selected if r.get("family") == "multicolumn_gaussian"
               and r.get("source") == "verified_amplitude" and r["cv_relative_mse"] <= 1e-10]
    if not parents or (len(selected) >= max_guesses and selected[-1]["source"] != "simple"):
        return guesses, report
    x, target = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    ids = np.linspace(0, len(feature_names)-1, min(8, len(feature_names)), dtype=int)
    names = [feature_names[i] for i in ids]
    rows = np.random.default_rng(0).choice(len(target), min(512, len(target)), replace=False)
    variants = []
    seen = {ast.dump(ast.parse(text, mode="eval")) for text in guesses}
    with np.errstate(all="ignore"):
        for parent in parents:
            normalized, fields = _normalized_gaussian(parent["equation"])
            if not fields:
                continue
            constant = _constant_amplitude(x[rows][:, ids], target[rows], names, fields,
                                           parent, unary, binary, maxsize, maxdepth, report)
            if constant is not None and ast.dump(ast.parse(constant["equation"], mode="eval")) not in seen:
                variants.append(constant)
            if normalized is None or ast.dump(ast.parse(normalized, mode="eval")) in seen:
                continue
            legal = _validated(normalized, parent["equation"], x, target, feature_names,
                               unary, binary, maxsize, maxdepth)
            if legal is not None and legal[0] <= parent["complexity"]:
                variants.append(dict(parent, equation=normalized, complexity=legal[0], depth=legal[1],
                                     source="verified_gaussian_rewrite", parent_equation=parent["equation"]))
    if not variants:
        return guesses, report
    best = min(variants, key=lambda r: (r["complexity"], r["cv_relative_mse"], r["depth"]))
    prefix = selected[:max_guesses-1]
    insert_at = next((i for i,r in enumerate(prefix) if r["source"] == "simple"), len(prefix))
    chosen = [*prefix[:insert_at], best, *prefix[insert_at:]]
    report.update(selected=chosen, verified_compact_gaussians=1, reason="verified_gaussian_compaction")
    return [r["equation"] for r in chosen], report
