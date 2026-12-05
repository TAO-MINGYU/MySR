"""Screen denominator offsets for an accepted weak-route numerator."""
from itertools import chain

import numpy as np

from ._literal_profile import _refined_proposal
from .feature_engineering import FeatureNode


def _outside_pole(v, c):
    margin = .02 * np.ptp(v)
    return not v.min() - margin <= -c <= v.max() + margin


def _legendre_design(raw, z, train):
    half = np.ptp(z[train]) / 2
    t = (z - (z[train].min() + half)) / half
    return np.column_stack((raw, np.polynomial.legendre.legvander(t, 8)[:, 1:])), t, half


def accepted_ratio(eng, X, y, train, folds, names, selected, order, report):
    cfg, costs, budget = eng.config, report["costs"], report["budget"]
    grammar = eng._composition_operator_pool()
    if not cfg.enable_recursive_composition or not {"add", "div"}.issubset(grammar):
        return
    anchors = {}
    for p in chain(selected, (p for p in eng.proposals_ if p.accepted)):
        n = p.node
        if n is not None and n.depth < cfg.max_composition_depth and 1 < len(n.input_indices) < X.shape[1]:
            anchors.setdefault(n.signature, n)
            if len(anchors) == min(3, (budget - 9) // 2):
                break
    if not anchors:
        return
    raw = np.column_stack((np.ones(len(y)), X))
    error = y - raw @ np.linalg.lstsq(raw[train], y[train], rcond=None)[0]
    costs["raw_fit"] += 1
    floor = np.array([error[ix] @ error[ix] for ix in folds])
    sums = np.array([len(ix) * y[ix].var() for ix in folds])
    if np.any(floor <= np.finfo(float).eps * sums):
        return
    candidates = []
    for anchor in anchors.values():
        u = anchor.evaluate(X)
        costs["anchor_replay"] += 1
        if not np.isfinite(u).all() or u[train].std() < 1e-12:
            continue
        v = (u[train] - u[train].mean()) / u[train].std()
        design = np.column_stack((raw[train], v, v*v, v**3))
        err = y[train] - design @ np.linalg.lstsq(design, y[train], rcond=None)[0]
        costs["anchor_fit"] += 1
        candidates.append((np.linalg.norm(err), anchor, u))
    if not candidates:
        return
    _, anchor, u = min(candidates, key=lambda row: row[0])
    report["numerator"] = anchor.signature
    ranked = train[np.argsort(y[train], kind="stable")]
    groups = [ranked[np.signbit(u[ranked]) == sign] for sign in (True, False)]
    left = np.concatenate([g[:-1] for g in groups])
    right = np.concatenate([g[1:] for g in groups])
    gaps = np.abs(y[left] - y[right])
    scale = max(np.median(gaps), np.finfo(float).eps * np.ptp(y[train]), 1e-16)
    weights = 1 / np.sqrt(1 + (gaps / scale)**2)
    diff = weights * (u[left] - u[right])
    square = cfg.enable_unary_composition and "square" in cfg.candidate_unary_operators
    screens = []
    for i in dict.fromkeys(chain(order, range(X.shape[1]))):
        if i in anchor.input_indices:
            continue
        atom = FeatureNode.variable(i)
        for word in ((atom, FeatureNode("square", (atom,))) if square else (atom,)):
            if sum(costs.values()) + 8 > budget:
                break
            v = word.evaluate(X)
            costs["word_replay"] += 1
            rhs = weights * (u[right]*v[left] - u[left]*v[right])
            c = float(np.linalg.lstsq(diff[:, None], rhs, rcond=None)[0][0])
            costs["offset_fit"] += 1
            node = _ratio(anchor, word, c)
            if not _outside_pole(v, c) or node.depth > cfg.max_composition_depth or not eng._dimension_check(node)[0]:
                continue
            norm = np.linalg.norm(rhs) + abs(c)*np.linalg.norm(diff)
            if norm > 0:
                screens.append((np.linalg.norm(c*diff-rhs)/norm, word, v, c, node))
    if not screens:
        return
    _, word, v, c, node = min(screens, key=lambda row: row[0])
    z, valid = eng._node_support(node, X)
    costs["terminal_replay"] += 1
    if not valid.all() or z[train].std() < 1e-12:
        return
    # The initial coordinate and final readout share the flexible response basis.
    design, t, half = _legendre_design(raw, z, train)
    left, singular, right = np.linalg.svd(design[train], full_matrices=False)
    costs["profile_fit"] += 1
    keep = singular > singular[0] * max(design[train].shape)*np.finfo(float).eps
    left = left[:, keep]
    beta = right[keep].T @ ((left.T @ y[train])/singular[keep])
    slope = np.polynomial.legendre.legval(t[train], np.polynomial.legendre.legder(np.r_[0., beta[-8:]]))
    jac = -slope*u[train]/((v[train]+c)**2*half)
    jac -= left @ (left.T @ jac)
    norm = jac @ jac
    costs["profile_step"] += 1
    if norm < 1e-18:
        return
    bound = .5 * max(1, abs(c))
    c += float(np.clip(jac @ (y[train] - design[train] @ beta)/norm, -bound, bound))
    node = _ratio(anchor, word, c)
    if not _outside_pole(v, c) or not eng._dimension_check(node)[0]:
        return
    z, valid = eng._node_support(node, X)
    costs["final_replay"] += 1
    if not valid.all() or z[train].std() < 1e-12:
        return
    design, _, _ = _legendre_design(raw, z, train)
    error = y - design @ np.linalg.lstsq(design[train], y[train], rcond=None)[0]
    costs["final_fit"] += 1
    loss = np.array([error[ix] @ error[ix] for ix in folds])
    gain = 1 - loss/floor
    report.update(relative=gain.tolist(), denominator=word.signature, offset=c)
    if np.all(gain >= .35) and all(p.node is None or p.node.signature != node.signature for p in eng.proposals_):
        return _refined_proposal(eng, node, names, 1-loss/sums, gain, "accepted_numerator_ratio")


def _ratio(numerator, word, offset):
    return FeatureNode("div", (numerator, FeatureNode("add", (word, FeatureNode.constant(offset)))))
