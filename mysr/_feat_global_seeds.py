"""Bounded residual screening over all configured unary/raw product pairs."""

from bisect import bisect_left
from itertools import islice

import numpy as np

from .feature_engineering import FeatureNode


def screen_global_seeds(self, base, values):
    """Score a bounded full-variable pool, retaining at most max_seed_nodes ASTs.

    The saved private-training residual from a construction-selected sparse head is reused. Budget counts every visited
    product, including dimension/domain rejections. Full-row support is checked
    before a candidate enters the retained ranking, so an invalid high score
    cannot displace a valid lower-scoring candidate. No pool-sized AST list or
    signature set is created; unary operators are deduplicated up front.
    """
    layout = "screened_global"
    budget = getattr(self.config, "seed_screen_budget", 256)
    cap = self.config.max_seed_nodes
    operators = tuple(dict.fromkeys(self.config.unary_operators))
    info = {
        "requested": layout,
        "effective": "legacy",
        "base_seed_count": len(base),
        "mixed_candidates_examined": 0,
        "mixed_seed_count": 0,
        "screening": {
            "budget": budget,
            "considered": 0,
            "dimension_checks": 0,
            "supported": 0,
            "proxy_scores": 0,
            "full_row_checks": 0,
            "full_row_rejections": 0,
            "retained_candidate_peak": 0,
            "selection_support_checks": 0,
            "possible_products": len(operators) * self.n_features_in_**2,
            "additional_training_predictions": getattr(
                self, "_screen_training_predictions_", 0
            ),
            "additional_regression_fits": 0,
            "target_source": "private_training_residual_from_construction_selected_sparse_head",
            "candidate_pool": "all_raw_variables_and_unique_configured_unary_operators",
            "physical_work_complete": False,
            "enumeration_complete": False,
        },
    }
    self._seed_layout_info_ = info
    work = info["screening"]
    if "mul" not in self.config.binary_operators or self.config.max_depth < 2:
        info["reason"] = "mixing_grammar_unavailable"
        return base
    if not operators:
        info["reason"] = "no_unary_operators"
        return base
    residual = getattr(self, "_screen_training_residual_", None)
    if residual is None:
        info["reason"] = "training_residual_unavailable"
        return base
    residual = np.asarray(residual, dtype=float)
    if not np.isfinite(residual).all():
        info["reason"] = "nonfinite_training_residual"
        return base
    scale = float(np.max(np.abs(residual)))
    if scale == 0:
        info["reason"] = "inactive_training_residual"
        return base
    residual = residual / scale
    residual = residual - float(np.mean(residual))
    residual_norm = float(np.linalg.norm(residual))
    if residual_norm == 0:
        info["reason"] = "inactive_training_residual"
        return base

    variables = [FeatureNode.variable(i) for i in range(self.n_features_in_)]
    unary = [FeatureNode(op, (variable,)) for variable in variables for op in operators]
    retained = []
    for distance in range(self.n_features_in_):
        for node in unary:
            if work["considered"] >= budget:
                break
            index = (node.children[0].index + distance) % self.n_features_in_
            product = FeatureNode("mul", (node, variables[index]))
            work["considered"] += 1
            work["dimension_checks"] += 1
            if not self._dimension_check(product)[0]:
                continue
            matrix = self._feature_matrix((product,), self._values_train)
            if matrix is None:
                continue
            work["supported"] += 1
            column = matrix[:, 0]
            column_scale = float(np.max(np.abs(column)))
            if column_scale == 0:
                continue
            column = column / column_scale
            column = column - float(np.mean(column))
            norm = float(np.linalg.norm(column))
            if norm == 0:
                continue
            score = abs(float(np.dot(column, residual))) / (norm * residual_norm)
            if not np.isfinite(score):
                continue
            work["proxy_scores"] += 1
            key = (-score, self._node_complexity(product), product.signature)
            if len(retained) == cap and key >= retained[-1][0]:
                continue
            work["full_row_checks"] += 1
            if self._feature_matrix((product,), values) is None:
                work["full_row_rejections"] += 1
                continue
            position = bisect_left([entry[0] for entry in retained], key)
            if len(retained) == cap:
                retained.pop()
            retained.insert(position, (key, product))
            work["retained_candidate_peak"] = max(
                work["retained_candidate_peak"], len(retained)
            )
        if work["considered"] >= budget:
            break
    work["enumeration_complete"] = work["considered"] == work["possible_products"]
    atoms = iter(n for n in base if n.depth <= 1)
    mixed = iter(n for _, n in retained)
    compound = iter(n for n in base if n.depth > 1)

    def sequence():
        while True:
            block = [(n, False) for n in islice(atoms, 1)]
            block.extend((n, True) for n in islice(mixed, 1))
            block.extend((n, False) for n in islice(compound, 1))
            if not block:
                break
            yield from block

    selected, signatures = [], set()
    for node, is_mixed in sequence():
        if is_mixed:
            info["mixed_candidates_examined"] += 1
        if node.signature in signatures or node.depth > self.config.max_depth:
            continue
        work["selection_support_checks"] += 1
        if self._feature_matrix((node,), values) is None:
            continue
        signatures.add(node.signature)
        selected.append(node)
        info["mixed_seed_count"] += int(is_mixed)
        if len(selected) >= cap:
            break
    if not info["mixed_seed_count"]:
        info["reason"] = "no_supported_mixed_seeds"
        return base
    info.update(effective=layout, reason=None)
    return selected
