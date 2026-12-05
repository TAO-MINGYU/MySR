"""Fit one archived tree literal with a degree-eight Legendre response."""

from dataclasses import replace
from fractions import Fraction

import numpy as np

from .feature_engineering import FeatureProposal


def _paths(node, path=()):
    if node.operator == "constant":
        yield path
    for j, child in enumerate(node.children):
        yield from _paths(child, (*path, j))


def _dual(node, path, X, c):
    """Replay the literal's ancestor chain with its analytic derivative."""
    if not path:
        return np.full(len(X), c), np.ones(len(X))
    j = path[0]
    a, g = _dual(node.children[j], path[1:], X, c)
    op = node.operator
    if len(node.children) == 1:
        unary = {
            "square": (np.square, lambda t: 2 * t),
            "cube": (lambda t: t**3, lambda t: 3 * t * t),
            "sin": (np.sin, np.cos),
            "cos": (np.cos, lambda t: -np.sin(t)),
            "exp": (np.exp, np.exp),
            "abs": (np.abs, np.sign),
            "log_abs": (lambda t: np.log(abs(t)), lambda t: 1 / t),
            "sqrt_abs": (
                lambda t: np.sqrt(abs(t)),
                lambda t: np.sign(t) / (2 * np.sqrt(abs(t))),
            ),
            "reciprocal": (lambda t: 1 / t, lambda t: -1 / t**2),
            "power": (
                lambda t: t**node.value,
                lambda t: node.value * t ** (node.value - 1),
            ),
        }
        f, df = unary[op]
        return f(a), df(a) * g
    b = node.children[1 - j].evaluate(X)
    l, r = (a, b) if j == 0 else (b, a)
    if op == "mul":
        return a * b, b * g
    if op == "add":
        return a + b, g
    if op == "sub":
        return l - r, g if j == 0 else -g
    if op == "hypot":
        z = np.hypot(l, r)
        return z, (a / z) * g
    if op == "normalized_sub":
        return (l - r) / (l + r), (2 * r if j == 0 else -2 * l) * g / (l + r) ** 2
    q = l / r
    dq = g / r if j == 0 else -l * g / r**2
    if op == "div":
        return q, dq
    if op == "log_ratio":
        return np.log(abs(q)), dq / q
    if op == "exp_ratio":
        return np.exp(q), np.exp(q) * dq
    if op == "sin_ratio":
        return np.sin(q), np.cos(q) * dq
    if op == "cos_ratio":
        return np.cos(q), -np.sin(q) * dq
    raise ValueError(op)


def _change(node, path, value):
    if not path:
        return replace(node, value=float(value))
    kids = list(node.children)
    kids[path[0]] = _change(kids[path[0]], path[1:], value)
    return replace(node, children=tuple(kids))


def refine_literal(eng, X, y, train, folds, names, background, report, *, wide=False):
    raw, err, floor, sums = background
    costs, budget = report["costs"], report["budget"]

    def losses(error):
        return np.array([error[ix] @ error[ix] for ix in folds])

    known = {p.node.signature for p in eng.proposals_ if p.node}
    pool = {}
    for p in eng.proposals_:
        n = p.node
        if n is None or not p.accepted or n.depth > eng.config.max_composition_depth:
            continue
        paths = list(_paths(n))
        if len(paths) == 1 and len(n.input_indices) >= 2:
            pool[n.signature] = (n, paths[0])
    # Structural ordering only selects the bounded screening pool. Compare its
    # candidates on training residuals, without using archived holdout scores.
    candidates = []
    if wide:
        # Each replay and training screen is charged. Leave five units for two updates and validation.
        ordered = list(pool.values())[:min(12, (budget - 5) // 2)]
    else:
        ordered = sorted(pool.values(), key=lambda v: (v[0].depth, v[0].signature))[:max(1, min(2, budget - 6))]
    for n, path in ordered:
        leaf = n
        for i in path:
            leaf = leaf.children[i]
        with np.errstate(all="ignore"):
            z, dz = _dual(n, path, X, leaf.value)
        costs["parent_replays"] += 1
        if (
            not np.isfinite(z).all()
            or not np.isfinite(dz[train]).all()
            or z[train].std() < 1e-12
        ):
            continue
        if wide:
            costs["training_screens"] += 1
        zt = (z[train] - z[train].mean()) / z[train].std()
        B = np.column_stack((zt, zt**2, zt**3))
        s = np.max(abs(B.T @ err[train]) / np.maximum(np.linalg.norm(B, axis=0), 1e-12))
        candidates.append((s, n, path, leaf.value, z, dz))
    if not candidates:
        return
    _, parent, path, old, v, dv = max(candidates, key=lambda t: t[0])
    report.update(parent=parent.signature, old=old, screened=len(candidates))

    def flexible_basis(value):
        lo, hi = np.min(value[train]), np.max(value[train])
        half = (hi - lo) / 2
        u = (value - (lo + half)) / half
        return np.polynomial.legendre.legvander(u, 8)[:, 1:], u, half

    c = old
    baseline = None
    for step in range(2):
        terms, u, half = flexible_basis(v)
        design = np.column_stack((raw, terms))
        left, singular, right = np.linalg.svd(design[train], full_matrices=False)
        costs["profile_fits"] += 1
        keep = singular > singular[0] * max(design[train].shape) * np.finfo(float).eps
        left = left[:, keep]
        beta = right[keep].T @ ((left.T @ y[train]) / singular[keep])
        error = y - design @ beta
        if baseline is None:
            baseline = losses(error)
        # Derivatives of the affine scaling lie in the fitted polynomial space.
        derivative = np.polynomial.legendre.legder(np.r_[0.0, beta[-8:]])
        jac = np.polynomial.legendre.legval(u[train], derivative) * dv[train] / half
        jac -= left @ (left.T @ jac)
        norm = jac @ jac
        if norm < 1e-18:
            return
        bound = max(1, abs(c)) / 2
        c = float(c + np.clip((error[train] @ jac) / norm, -bound, bound))
        if not np.isfinite(c):
            return
        rounded = float(Fraction(c).limit_denominator(12))
        if abs(c - rounded) <= 1e-5 * max(1, abs(c)):
            c = rounded
        if step or sum(costs.values()) + 4 > budget:
            break
        with np.errstate(all="ignore"):
            v, dv = _dual(parent, path, X, c)
        costs["step_replays"] += 1
        if (
            not np.isfinite(v).all()
            or not np.isfinite(dv[train]).all()
            or v[train].std() < 1e-12
        ):
            return

    node = _change(parent, path, c)
    if node.signature in known or not eng._dimension_check(node)[0]:
        return
    v, valid = eng._node_support(node, X)
    costs["terminal_replay"] += 1
    report["estimate"] = c
    if not valid.all() or v[train].std() < 1e-12:
        return
    design = np.column_stack((raw, flexible_basis(v)[0]))
    error = y - design @ np.linalg.lstsq(design[train], y[train], rcond=None)[0]
    costs["terminal_fit"] += 1
    loss = losses(error)
    gain = 1 - loss / floor
    report.update(
        relative=gain.tolist(), parent_delta=((baseline - loss) / sums).tolist()
    )
    if not (np.all(loss < baseline) and np.all(gain >= 0.35)):
        return
    r2 = 1 - loss / sums
    return _refined_proposal(eng, node, names, r2, gain, "refined_archive_literal")


def _refined_proposal(eng, node, names, r2, gain, relation):
    i, j = node.input_indices[:2]
    return FeatureProposal(
        node.operator,
        i,
        j,
        eng._candidate_name(node),
        node.expression(names),
        0.0,
        float(min(r2)),
        1.0,
        True,
        feature_kind="recursive_composition",
        node=node,
        depth=node.depth,
        complexity=eng._node_complexity(node),
        construction_score=float(r2[0]),
        validation_score=float(r2[1]),
        improvement_score=float(min(gain)),
        utility_gate=True,
        relation_kind=relation,
        selection_reason="conditional_archive",
    )


def refine_two_literals(eng, X, y, train, folds, names, background, report):
    """Profile two identifiable literals of one accepted parent against the paid background."""
    raw, _, floor, sums = background
    parents = {
        p.node.signature: p.node for p in eng.proposals_
        if p.accepted and p.node is not None and len(p.node.input_indices) >= 2
        and p.node.depth <= eng.config.max_composition_depth and len(tuple(_paths(p.node))) == 2
    }
    report["parent_count"] = len(parents)
    if not parents or np.any(floor <= np.finfo(float).eps * sums):
        return
    node = min(parents.values(), key=lambda n: (n.depth, n.signature))
    report["parent"] = node.signature
    paths = tuple(_paths(node))
    costs = report["costs"]

    def basis(z):
        half = np.ptp(z[train]) / 2
        u = (z - (z[train].min() + half)) / half
        design = np.column_stack((raw, np.polynomial.legendre.legvander(u, 8)[:, 1:]))
        return design, u, half

    for step in range(2):
        values, derivatives = [], []
        for path in paths:
            leaf = node
            for index in path:
                leaf = leaf.children[index]
            with np.errstate(all="ignore"):
                z, dz = _dual(node, path, X, leaf.value)
            costs["dual_replay"] += 1
            if not np.isfinite(z).all() or not np.isfinite(dz[train]).all() or np.ptp(z[train]) <= 1e-12:
                return
            values.append(leaf.value)
            derivatives.append(dz[train])

        design, u, half = basis(z)
        left, singular, right = np.linalg.svd(design[train], full_matrices=False)
        costs["profile_fit"] += 1
        keep = singular > singular[0] * max(design[train].shape) * np.finfo(float).eps
        left = left[:, keep]
        beta = right[keep].T @ ((left.T @ y[train]) / singular[keep])
        error = y - design @ beta
        if step == 0:
            parent_loss = np.array([error[ix] @ error[ix] for ix in folds])
        slope = np.polynomial.legendre.legder(np.r_[0., beta[-8:]])
        jac = np.column_stack(derivatives) * (np.polynomial.legendre.legval(u[train], slope) / half)[:, None]
        jac -= left @ (left.T @ jac)
        delta, _, rank, _ = np.linalg.lstsq(jac, error[train], rcond=None)
        costs["joint_step"] += 1
        if rank < 2 or not np.isfinite(delta).all():
            return
        bound = .5 * np.maximum(1, np.abs(values))
        for path, value in zip(paths, values + np.clip(delta, -bound, bound)):
            node = _change(node, path, value)

    if not eng._dimension_check(node)[0] or any(p.node and p.node.signature == node.signature for p in eng.proposals_):
        return
    z, valid = eng._node_support(node, X)
    costs["terminal_replay"] += 1
    if not valid.all() or np.ptp(z[train]) <= 1e-12:
        return
    design, _, _ = basis(z)
    error = y - design @ np.linalg.lstsq(design[train], y[train], rcond=None)[0]
    costs["terminal_fit"] += 1
    loss = np.array([error[ix] @ error[ix] for ix in folds])
    gain = 1 - loss / floor
    report.update(relative=gain.tolist(), parent_delta=((parent_loss - loss) / sums).tolist())
    if np.all(loss < parent_loss) and np.all(gain >= .35):
        return _refined_proposal(eng, node, names, 1-loss/sums, gain, "refined_two_archive_literals")
