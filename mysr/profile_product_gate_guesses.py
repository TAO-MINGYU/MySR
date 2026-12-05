"""Screen a few activated quadratic products as amplitudes of a Gaussian."""

from types import SimpleNamespace

import numpy as np

from .profile_directional_guesses import _calc, _center_columns, _projector
from .profile_linked_envelope_guesses import _expression, plan_profile_linked_envelope_guesses
from .profile_separable_guesses import _Gate, _activation, _fit, _screen
from .profile_sparse_guesses import _catalog, _inverse, _limits
from .profile_two_component_guesses import _canonical_term


def _nominated_products(atoms, target, train, basis, operators):
    projector = _projector(basis[train])
    residual = target[train] - projector @ (projector.T @ target[train])
    if np.linalg.norm(residual) < 1e-8*np.linalg.norm(target[train]-target[train].mean()):
        return []
    gates, products = [], []
    for j, atom in enumerate(atoms):
        if atom.degree != 2:
            continue
        scale = atom.values[train].std()
        if scale == 0:
            continue
        x = atom.values / scale
        for op in operators:
            for k in (.7, 1.6):
                value = _activation(k*x, op)[0]
                gates.append(_Gate(atom.text, value, op, atom.text, x, scale, k))
                products.append(j)
    if not gates:
        return []
    columns = np.column_stack([gate.values[train] for gate in gates])
    columns -= projector @ (projector.T @ columns)
    scores = abs(residual @ columns) / np.maximum(np.linalg.norm(columns, axis=0), 1e-12)
    # At most three different products, with two distinct activation functions
    # per product. Frequency and phase will be re-estimated from training data.
    order = np.argsort(-scores, kind="stable")
    top = list(dict.fromkeys(products[j] for j in order))[:3]
    result = []
    for index in top:
        used = set()
        for j in order:
            if products[j] == index and gates[j].name not in used:
                result.append((index, gates[j]))
                used.add(gates[j].name)
                if len(used) == 2:
                    break
    return result


def _verified_product(x, y, names, unary, binary, maxsize, maxdepth, report):
    left, right = np.array_split(np.arange(len(y)), 2)
    all_rows = np.arange(len(y))
    folds = [(left, right), (right, left), (all_rows, all_rows)]
    atoms = [a for a in _catalog(x, names, set()) if a.degree in (1, 2)]
    raw = [i for i, atom in enumerate(atoms) if atom.degree == 1]
    if not raw or len(atoms) > len(left)//3:
        return None
    z, center, scale = _center_columns(np.column_stack([a.values for a in atoms]), left)
    basis = np.column_stack((np.ones(len(y)), z))
    for link in ["identity", *(["tanh"] if "tanh" in unary else [])]:
        target = _inverse(y, link)
        if target is None:
            continue
        nominated = _nominated_products(atoms, target, left, basis,
                                        sorted(unary & {"tanh", "sin", "cos", "exp"}))
        if not nominated:
            continue
        gates = [gate for _, gate in nominated]
        report["product_gates_screened"] += len(gates)
        for _, op, j, initial, phase in _screen(z[:, raw], gates, basis, target, left, ["gaussian"]):
            index, gate = nominated[j]
            error = 0.
            for train, valid in folds:
                k, shift, v, w = _fit(z[:, raw], basis, target, train, gate, op, initial, phase)
                report["product_gate_fits"] += 1
                # The gate uses the uncentered product divided by its training
                # scale. Normalize its phase before fitting it into the amplitude.
                h = _canonical_term(gate.name, v, (0,), [atoms[index]], np.array([0.]),
                                    np.array([gate.scale]), 1., unary)
                if h is None or abs(w[-1])*gate.values[train].std() <= 1e-7*target[train].std():
                    break
                extended = [*atoms, SimpleNamespace(text=h[0])]
                fit = (np.r_[k, shift], np.r_[w[:-2], 0.],
                       np.r_[w[-2], np.zeros(len(atoms)), w[-1]*h[1]])
                expr = _expression(fit, raw, extended, np.r_[center, 0.], np.r_[scale, 1.],
                                   target[train].std(), link)
                if expr is None:
                    break
                size, depth = _limits(expr, unary, binary)
                if size > maxsize or depth > maxdepth:
                    break
                pred = _calc(expr, x[valid], names)
                loss = np.mean((pred-y[valid])**2) / np.mean((y[valid]-y[train].mean())**2)
                if not np.isfinite(loss) or loss > 1e-10:
                    break
                error = max(error, float(loss))
            else:
                return dict(equation=expr, cv_relative_mse=error, complexity=size, depth=depth,
                            family="product_gate_gaussian", source="verified_product_gate",
                            link=link, refined=True)
    return None


def plan_profile_product_gate_guesses(X, y, feature_names, *, groups, unary_operators,
                                      binary_operators, grouped, max_guesses=6,
                                      maxsize=38, maxdepth=13):
    """Try a residual-nominated activated product only when earlier evidence is weak."""
    unary, binary = set(unary_operators), set(binary_operators)
    guesses, base = plan_profile_linked_envelope_guesses(
        X, y, feature_names, groups=groups, unary_operators=unary, binary_operators=binary,
        grouped=grouped, max_guesses=max_guesses, maxsize=maxsize, maxdepth=maxdepth)
    report = dict(base, product_gates_screened=0, product_gate_fits=0, verified_product_gates=0)
    if (base["verified_count"] or base["verified_amplitudes"] or base["verified_partial_ratios"]
            or base["verified_linked_envelopes"] or not base["rows_used"] or "exp" not in unary):
        return guesses, report
    y = np.asarray(y, dtype=float)
    rows = np.random.default_rng(0).choice(len(y), min(512, len(y)), replace=False)
    ids = np.linspace(0, len(feature_names)-1, min(8, len(feature_names)), dtype=int)
    names = [feature_names[i] for i in ids]
    with np.errstate(all="ignore"):
        item = _verified_product(np.asarray(X, dtype=float)[rows][:, ids], y[rows], names,
                                 unary, binary, maxsize, maxdepth, report)
    if item is None:
        return guesses, report
    chosen = {item["equation"]: item}
    for row in base["selected"]:
        if len(chosen) == max_guesses:
            break
        chosen.setdefault(row["equation"], row)
    report.update(verified_product_gates=1, reason="verified_product_gate_with_exploration",
                  selected=list(chosen.values()))
    return list(chosen), report
