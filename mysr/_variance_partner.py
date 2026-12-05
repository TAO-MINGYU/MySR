"""Complete an unobserved cubic product using paid weak-stream training columns."""
from collections import Counter

import numpy as np

from .feature_engineering import FeatureNode, FeatureProposal


def monomial(node):
    if node.operator == "variable":
        return (node.index,)
    if node.operator in ("square", "cube") and node.children[0].operator == "variable":
        return (node.children[0].index,) * (2 if node.operator == "square" else 3)
    if node.operator == "mul":
        left, right = map(monomial, node.children)
        if left and right and len(left) + len(right) <= 3:
            return tuple(sorted(left + right))
    return ()


class PaidWords:
    def __init__(self, X, train):
        self.columns = {(i,): X[train, i] for i in range(X.shape[1])}
        self.nodes = {}
        self.beta = None
        self.train = train

    def remember(self, node, values, valid, *, train_only):
        key = monomial(node)
        if key and key not in self.columns and valid.all():
            self.columns[key] = values if train_only else values[self.train]
            self.nodes[key] = node


def variance_partner(eng, X, y, train, folds, names, paid, remaining):
    costs = Counter()
    report = dict(available_before=remaining, budget=min(9, remaining), costs=costs)

    def finish(reason, proposal=None):
        report.update(reason=reason, spent=sum(costs.values()), passed=int(proposal is not None))
        return proposal, report

    if paid.beta is None:
        return finish("no_paid_background")
    if remaining < 9:
        return finish("balance")
    keys = sorted(paid.columns)
    triples = [k for k in keys if len(set(k)) == len(k) == 3]
    squares = [k for k in keys if len(k) == 2 and k[0] == k[1]]
    if not triples or len(squares) < 3:
        return finish("paid_dictionary")
    target = y[train]
    design = np.column_stack([paid.columns[k] for k in keys])
    halves = np.arange(0, len(train), 2), np.arange(1, len(train), 2)
    residual = np.empty_like(target)
    effects = []
    for fit, test in (halves, halves[::-1]):
        Z = (design - design[fit].mean(axis=0)) / np.maximum(design[fit].std(axis=0), 1e-12)
        beta = np.linalg.solve(Z[fit].T @ Z[fit] + np.eye(len(keys)),
                               Z[fit].T @ (target[fit] - target[fit].mean()))
        effects.append(beta)
        residual[test] = target[test] - target[fit].mean() - Z[test] @ beta
        costs["dictionary_half_fits"] += 1
    stable = [i for i,k in enumerate(keys) if k in triples and effects[0][i]*effects[1][i] > 0]
    if not stable:
        return finish("no_anchor")
    index = max(stable, key=lambda i: min(abs(beta[i]) for beta in effects))
    anchor = keys[index]
    squares = [k for k in squares if k[0] not in anchor]
    if len(squares) < 3:
        return finish("outside_squares")
    Q = np.column_stack([paid.columns[k] for k in squares])
    supports = []
    for h in halves:
        Z = (Q[h] - Q[h].mean(axis=0)) / np.maximum(Q[h].std(axis=0), 1e-12)
        u = residual[h]**2
        weights = np.linalg.lstsq(Z, u-u.mean(), rcond=None)[0]
        supports.append(tuple(sorted(squares[j][0] for j in np.argsort(-weights)[:3] if weights[j] > 0)))
        costs["variance_half_fits"] += 1
    partner = supports[0]
    if len(partner) != 3 or partner != supports[1]:
        return finish("unstable_variance")
    if partner in paid.columns:
        return finish("partner_already_paid")
    a,b,c = map(FeatureNode.variable, partner)
    binary = eng._composition_node
    product = binary("mul", binary("mul", a,b), c)
    col, valid = eng._node_support(product, X)
    costs["partner_replay"] += 1
    if not valid.all():
        return finish("partner_domain")
    signs = []
    for h, opposite in zip(halves, reversed(effects)):
        v = col[train[h]]
        signs.append(np.sign(((v-v.mean()) @ residual[h]) * opposite[index]))
        costs["direction_checks"] += 1
    if not signs[0] or signs[0] != signs[1]:
        return finish("unstable_sign")
    node = binary("add" if signs[0] > 0 else "sub", paid.nodes[anchor], product)
    if node.depth > eng.config.max_composition_depth or not eng._dimension_check(node)[0]:
        return finish("grammar")
    z,valid = eng._node_support(node, X)
    costs["terminal_replay"] += 1
    if not valid.all() or z[train].std() == 0:
        return finish("terminal_domain")
    raw = np.column_stack((np.ones(len(y)), X))
    r = y - raw @ paid.beta
    z = (z-z[train].mean()) / z[train].std()
    full = np.column_stack((raw,z,z*z,z**3))
    err = y - full @ np.linalg.lstsq(full[train], target, rcond=None)[0]
    costs["terminal_fit"] += 1
    floor = np.array([r[h] @ r[h] for h in folds])
    sums = np.array([len(h)*y[h].var() for h in folds])
    loss = np.array([err[h] @ err[h] for h in folds])
    if np.any(floor <= np.finfo(float).eps*sums) or np.any(loss > .65*floor):
        return finish("quality")
    scores = 1 - loss / sums
    proposal = FeatureProposal(node.operator, *node.input_indices[:2], eng._candidate_name(node),
        node.expression(names), 0., float(min(scores)), 1., True, node=node,
        feature_kind="recursive_composition", depth=node.depth, complexity=eng._node_complexity(node),
        construction_score=float(scores[0]), validation_score=float(scores[1]),
        improvement_score=float(min(1-loss/floor)), utility_gate=True,
        relation_kind="variance_partner", selection_reason="conditional_archive")
    return finish("passed", proposal)
