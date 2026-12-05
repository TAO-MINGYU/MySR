"""Archived coordinates proposed from weak-route kernel gradients."""

from collections import Counter
from fractions import Fraction
from functools import partial
from itertools import chain, combinations

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from .feature_engineering import FeatureNode, FeatureProposal, _round_robin


def standardize(x):
    scale = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(scale > 1e-14, scale, 1.0)


def _kernel_gradient(x, y, points, seed):
    x, y = x[:384], y[:384]
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    z = (x - center) / scale
    targets = standardize(np.column_stack((y, rankdata(y), (y - y.mean()) ** 2)))
    moment = np.max(abs(standardize(np.column_stack((z, z * z))).T @ targets), axis=1)
    relevance = np.maximum(*np.split(moment, 2))
    weight = np.sqrt(0.25 + relevance / (max(relevance) or 1.0))
    centers = z * weight
    gamma = (0.55 + 0.18 * (seed % 3)) / x.shape[1]

    def radial(query):
        return np.exp(-gamma * cdist(query, centers, metric="sqeuclidean"))

    def polynomial(query):
        return 1 + query @ centers.T / x.shape[1]

    eig, vec = eigh(radial(centers) + 0.30 * polynomial(centers) ** 3)
    eig = np.maximum(eig, 0)
    projected = vec.T @ (y - y.mean())
    best = np.inf
    for ridge in (0.0003, 0.003, 0.03, 0.3):
        inverse = 1 / (eig + ridge)
        coef = vec @ (projected * inverse)
        loss = np.mean((coef / ((vec * vec) @ inverse)) ** 2)
        if loss < best:
            best, coefficients = loss, coef
    query = (points - center) / scale * weight
    K = radial(query) * coefficients
    shift = 2 * gamma * (K @ centers - K.sum(axis=1)[:, None] * query)
    slope = (0.9 / x.shape[1]) * ((polynomial(query) ** 2 * coefficients) @ centers)
    return (shift + slope) * weight / scale


def _stable_pair_weight(g, h, costs):
    """Fit the gradient ratio separately on alternating training query points."""
    norm = np.linalg.norm(g) * np.linalg.norm(h)
    if norm <= 1e-10 or abs(g @ h) <= .82 * norm:
        return None
    slopes = []
    for start in (0, 1):
        x, y = g[start::2], h[start::2]
        slopes.append(float(x @ y / max(x @ x, 1e-12)))
        costs["calibrations"] += 1
    center = (slopes[0] + slopes[1]) / 2
    if .15 < abs(center) < 5 and abs(slopes[0] - slopes[1]) < .2 * abs(center):
        weight = float(Fraction(center).limit_denominator(8))
        if abs(abs(weight) - 1.) > .08:
            return weight
    return None


def archive_kernel_blocks(eng, X, y, train, folds, names, seed, kernel_seed, reduction, *, selected=None, assembled=None, on_replace=None, paid_words=None, assembly_context=None):
    fit = eng.report_
    extension = fit["observed_extension_counts"]
    projected = fit["projected_surrogate"]
    partner = fit.get("anchor_partner_output", {})
    prior = dict(
        structural=fit["candidate_budgets"]["structural"],
        raw=X.shape[1],
        moment=extension.get("moment", {}).get("attempted", 0),
        ordinary=extension.get("ordinary", {}).get("attempted", 0),
        ratio=fit["observed_shifted_ratio"]["readouts"],
        probes=projected.get("pair_probes", 0),
        projected=projected.get("new_attempts", 0),
        compact=projected.get("compact", {}).get("budget", 0),
        split=fit["support_split"]["attempts"],
        sliced=fit.get("weak_sliced_index", {}).get("spent", 0),
        partner=sum(
            partner.get(k, 0)
            for k in ("raw_readouts", "conditional_readouts", "attempts")
        )
        + partner.get("anchor_partner", {}).get("spent", 0),
    )
    cfg = eng.config
    global_balance = max(0, cfg.max_total_candidates - sum(prior.values()))
    available = min(cfg.max_composition_candidates, global_balance)
    funded_tail = extension.get("ordinary", {}).get("funded_tail", 0)
    budget = min(128, available, max(0, global_balance - funded_tail))
    costs = Counter()
    report = dict(
        budget=min(available, budget + (4 if selected is not None else 0)),
        discovery_budget=budget, global_balance=global_balance, handoff_budget=0,
        ordinary_tail_funded=funded_tail,
        prior_costs=prior,
        composition_reduction=reduction,
        discovery_spent=0, handoff_spent=0,
        spent=0,
        passed=0,
        costs=costs,
    )
    fit["weak_kernel_archive"] = report
    if budget < max(24, X.shape[1] + 8):
        return
    from ._literal_profile import refine_literal, refine_two_literals

    background = []
    winner = _discover_blocks(eng, X, y, train, folds, names, seed, kernel_seed,
                              report, selected=selected, background_out=background)
    initial_room = available - report["spent"]
    literal_minimum = 6
    defer_variance = initial_room >= 9 + literal_minimum

    def try_variance():
        from ._variance_partner import variance_partner
        variance_proposal, detail = variance_partner(eng, X, y, train, folds, names, paid_words,
                                                    available - report["spent"])
        detail.update(initial_room=initial_room, after_old_tail=defer_variance)
        report["variance_partner"] = detail
        costs["variance_partner"] = detail["spent"]
        report["spent"] += detail["spent"]
        report["budget"] = max(report["budget"], report["spent"])
        return variance_proposal

    variance_proposal = try_variance() if paid_words is not None and not defer_variance else None
    remaining = min(8, available - report["spent"])
    detail = dict(budget=remaining, spent=0, costs=Counter(), passed=0)
    report["literal_refinement"] = detail
    if remaining >= literal_minimum and background and cfg.enable_parameterized_symmetry:
        proposal = refine_literal(eng, X, y, train, folds, names, background[0], detail)
        detail["spent"] = sum(detail["costs"].values())
        report["budget"] = max(report["budget"], report["spent"] + remaining)
        costs["literal_refinement"] = detail["spent"]
        report["spent"] += detail["spent"]
        if proposal is not None:
            eng._archive_output_proposals([proposal], seed)
            detail["passed"] = 1
    spare = min(10, available - report["spent"])
    detail = dict(budget=spare, spent=0, costs=Counter(), passed=0)
    report["two_literal_refinement"] = detail
    if spare == 10 and background and cfg.enable_parameterized_symmetry:
        proposal = refine_two_literals(eng, X, y, train, folds, names, background[0], detail)
        detail["spent"] = sum(detail["costs"].values())
        costs["two_literal_refinement"] = detail["spent"]
        report["spent"] += detail["spent"]
        report["budget"] = max(report["budget"], report["spent"])
        if proposal is not None:
            eng._archive_output_proposals([proposal], seed)
            detail["passed"] = 1
    spare = min(24, available - report["spent"])
    detail = dict(budget=spare, spent=0, costs=Counter(), passed=0)
    report["accepted_numerator_ratio"] = detail
    if spare >= 11 and cfg.enable_parameterized_symmetry and background:
        from ._accepted_ratio import accepted_ratio
        final = list(assembled if assembled is not None else (selected or ()))
        if winner is not None:
            final.append(winner)
        proposal = accepted_ratio(eng, X, y, train, folds, names, final, report.get("moment_order", ()), detail)
        detail["spent"] = sum(detail["costs"].values())
        costs["accepted_numerator_ratio"] = detail["spent"]
        report["spent"] += detail["spent"]
        report["budget"] = max(report["budget"], report["spent"])
        if proposal is not None:
            eng._archive_output_proposals([proposal], seed)
            detail["passed"] = 1
            if on_replace is not None:
                slot = dict(budget=min(4, available - report["spent"]), spent=0,
                            training_factorizations=0, readouts=0, candidates=[], replaced=False)
                report["accepted_numerator_output_slot"] = slot
                if slot["budget"] >= 3 and final:
                    decision = eng._compare_closure_slot(
                        X, y, train, folds, background[0][3], final, [proposal], False, slot)
                    costs["accepted_numerator_output_slot"] = slot["spent"]
                    report["spent"] += slot["spent"]
                    report["budget"] = max(report["budget"], report["spent"])
                    if decision is not None:
                        baseline = np.asarray(slot["baseline_r2"])
                        delta = np.asarray(slot["candidates"][0]["r2"]) - baseline
                        relative = delta / np.maximum(1 - baseline, 1e-12)
                        slot.update(absolute=delta.tolist(), relative=relative.tolist())
                        if np.all(delta > 1e-6) and np.all(relative >= .15):
                            on_replace(decision)
                            slot["replaced"] = True
    if paid_words is not None and defer_variance:
        variance_proposal = try_variance()
    if variance_proposal is not None and all(p.node != variance_proposal.node for p in eng.proposals_):
        eng._archive_output_proposals([variance_proposal], seed)
        report["variance_partner"]["archived_signature"] = variance_proposal.node.signature
    if assembly_context is not None and background and cfg.enable_parameterized_symmetry:
        assembly_context["late_literal"] = partial(
            _late_archive_literal, eng, X, y, train, folds, names, seed, background[0], report
        )
    return winner


def _late_archive_literal(eng, X, y, train, folds, names, seed, background, report, selected):
    from ._literal_profile import refine_literal

    room = min(eng.config.max_composition_candidates, report["global_balance"]) - report["spent"]
    budget = min(23, room)
    if budget < 7:
        return None
    detail = dict(budget=budget, costs=Counter(), passed=0)
    proposal = refine_literal(eng, X, y, train, folds, names, background, detail, wide=True)
    detail["spent"] = sum(detail["costs"].values())
    report["late_literal_refinement"] = detail
    report["costs"]["late_literal_refinement"] = detail["spent"]
    report["spent"] += detail["spent"]
    report["budget"] = max(report["budget"], report["spent"])
    if proposal is not None and proposal.node.signature not in selected:
        eng._archive_output_proposals([proposal], seed)
        detail["passed"] = 1
        return proposal
    return None


def archive_nuisance_blocks(eng, X, y, train, folds, names, seed, kernel_seed, raw_beta, shallow):
    used = sum(shallow[k] for k in ("raw_readouts", "conditional_readouts", "attempts"))
    used += sum(shallow["quadratic"][k] for k in ("terms", "background_fits", "omp_fits", "terminal_attempts"))
    used += sum(shallow.get(k, {}).get("spent", 0) for k in (
        "anchor_partner", "retained_closure", "sliced_index", "weighted_index", "closure_slot",
        "equal_response_ratio", "ratio_output_slot", "ratio_constant_refinement"))
    budget = min(128, max(0, shallow["budget"] - used))
    report = dict(budget=budget, prior_spent=used, spent=0, passed=0, costs=Counter())
    shallow["nuisance_kernel_archive"] = report
    if budget >= max(28, X.shape[1]+9):
        _discover_blocks(eng, X, y, train, folds, names, seed, kernel_seed, report, nuisance=True, raw_beta=raw_beta)


def _discover_blocks(eng, X, y, train, folds, names, seed, kernel_seed, report, *, selected=None, nuisance=False, raw_beta=None, background_out=None):
    budget, costs, cfg = report.get("discovery_budget", report["budget"]), report["costs"], eng.config
    report["handoff_reserved"] = 0
    x = X[train]
    raw = np.column_stack((np.ones(len(y)), X))
    if nuisance:
        if raw_beta is None:
            raw_beta = np.linalg.lstsq(raw[train], y[train], rcond=None)[0]
            costs["raw_background_fit"] = 1
        weights = (raw_beta[1:] * x.std(axis=0))**2
        j = int(np.argmax(weights))
        costs["dominance_screen"] = 1
        report["spent"] = sum(costs.values())
        if weights[j] < .55*np.var(y[train]) or weights[j] < .73*np.sum(weights) or weights[j] == 0:
            return
        z = (X[:,j]-x[:,j].mean()) / x[:,j].std()
        raw = np.column_stack((raw, z*z, z**3))
        report["dominant_column"] = j
    coef = np.linalg.lstsq(raw[train], y[train], rcond=None)[0]
    residual = y - raw @ coef
    costs["background"] += 1
    floor = np.array([residual[ix] @ residual[ix] for ix in folds])
    sums = np.array([np.sum((y[ix] - y[ix].mean()) ** 2) for ix in folds])
    if np.any(floor <= np.finfo(float).eps * sums):
        report["discovery_spent"] = report["spent"] = sum(costs.values())
        return
    if background_out is not None and np.all(sums > 0):
        background_out.append((raw, residual, floor, sums))
    modes = standardize(
        np.column_stack((y[train], residual[train], residual[train] ** 2))
    )
    variance_views = standardize(np.column_stack((x, x * x)))
    ranks = np.max(np.abs(variance_views.T @ modes), axis=1)
    order = np.argsort(-np.maximum(*np.split(ranks, 2)), kind="stable")[:8]
    if not nuisance:
        report["moment_order"] = order.tolist()
    costs["columns"] = X.shape[1]
    points = X[train[:84]]
    g = _kernel_gradient(x, residual[train], points, kernel_seed)
    if not nuisance:
        # Pair scoring uses both the full derivative and its linear-background residual.
        g = g + coef[1:]
    if not nuisance and x.shape[1] > 8:
        moment_columns = order.tolist()
        prefix = moment_columns[:4]
        sensitivity = g.std(axis=0) * x.std(axis=0)
        ranked = np.argsort(-sensitivity, kind="stable").tolist()
        order = prefix + [i for i in ranked if i not in prefix][:4]
        report["gradient_columns"] = {"moment": moment_columns, "chosen": order}
    gradients = {int(i): g[:, i] for i in order}
    costs.update(kernel_fits=1, gradient_batches=1)
    grammar = eng._composition_operator_pool()

    def node(op, a, b):
        return eng._composition_node(op, a, b)

    pairs = []
    pair_order = list(combinations(map(int, order), 2))
    magnitude = {i: np.linalg.norm(g) for i, g in gradients.items()}
    pair_order.sort(key=lambda ij: -magnitude[ij[0]] * magnitude[ij[1]])
    costs["pair_screen_batches"] += 1
    for i, j in pair_order:
        a, b = FeatureNode.variable(i), FeatureNode.variable(j)
        u, v = points[:, i], points[:, j]
        one = np.ones(len(points))
        g, h = gradients[i], gradients[j]
        options = []
        additive = "add" if g @ h >= 0 else "sub"
        for op, du, dv in (
            ("add", one, one),
            ("sub", one, -one),
            ("mul", v, u),
            ("div", v, -u),
        ):
            if op in grammar:
                if op in {"add", "sub"} and additive in grammar and op != additive:
                    continue
                options.append((node(op, a, b), du, dv))
        if (
            {"add"}.issubset(grammar)
            and cfg.enable_unary_composition
            and "square" in cfg.candidate_unary_operators
        ):
            options.append(
                (
                    node(
                        "add", FeatureNode("square", (a,)), FeatureNode("square", (b,))
                    ),
                    u,
                    v,
                )
            )
        strength = float(np.sqrt(np.mean(g * g) * np.mean(h * h)))
        best = []
        if (not nuisance and cfg.enable_parameterized_symmetry and "mul" in grammar
                and additive in grammar and sum(costs.values()) + 3 < round(.55 * budget)):
            weight = _stable_pair_weight(g, h, costs)
            if weight is not None:
                scaled = node("mul", FeatureNode.constant(abs(weight)), b)
                options.insert(0, (node(additive, a, scaled), one, weight * one))
        for n, du, dv in options:
            if sum(costs.values()) >= round(0.55 * budget):
                break
            costs["pair_directions"] += 1
            error = []
            regimes = ((g, h),) if nuisance else ((g, h), (g - coef[i + 1], h - coef[j + 1]))
            for gi, gj in regimes:
                first, second = gi * dv, gj * du
                norm = np.linalg.norm(first) + np.linalg.norm(second)
                if norm > 1e-10:
                    error.append(float(np.linalg.norm(first - second) / norm))
            if error:
                quality = 1 - min(error)
                best.append((quality * np.log1p(strength), quality, n))
        best = sorted(best, key=lambda a: -a[0])[:1]
        pairs.extend(best)
        if best and best[0][2].operator == "div":
            value, quality, _ = best[0]
            pairs.append((value, quality, node("div", b, a)))
    parents = [
        n for _, quality, n in sorted(pairs, key=lambda a: -a[0])[:12] if quality >= 0.6
    ]
    atoms = [FeatureNode.variable(int(i)) for i in order]
    ops = [op for op in ("mul", "add", "sub", "div") if op in grammar]
    seen = {p.node.signature for p in eng.proposals_ if p.node is not None}
    archive = []
    fertile = []

    def validate(stream, cap):
        candidates = []
        start = sum(costs.values())
        for trial in stream:
            if sum(costs.values()) >= min(budget, start + cap):
                break
            if trial.signature in seen or trial.depth > cfg.max_composition_depth:
                continue
            seen.add(trial.signature)
            costs["terminal_attempts"] += 1
            val, valid = eng._node_support(trial, X)
            if (
                not valid.all()
                or not eng._dimension_check(trial)[0]
                or val[train].std() <= 1e-10
            ):
                continue
            v = (val - val[train].mean()) / val[train].std()
            design = np.column_stack((raw, v, v * v, v * v * v))
            solution = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
            delta = y - design @ solution
            loss = np.array([delta[ix] @ delta[ix] for ix in folds])
            score = float(min(1 - loss / floor))
            if score >= 0.35:
                r2 = 1 - loss / sums
                indices = trial.input_indices
                archive.append(
                    FeatureProposal(
                        trial.operator,
                        indices[0],
                        indices[1],
                        eng._candidate_name(trial),
                        trial.expression(names),
                        0.0,
                        float(min(r2)),
                        1.0,
                        True,
                        feature_kind="recursive_composition",
                        node=trial,
                        depth=trial.depth,
                        complexity=eng._node_complexity(trial),
                        construction_score=float(r2[0]),
                        validation_score=float(r2[1]),
                        improvement_score=score,
                        utility_gate=True,
                        relation_kind="nuisance_kernel_block" if nuisance else "weak_kernel_block",
                        selection_reason="conditional_archive",
                    )
                )
            training = 1 - np.sum(delta[train] ** 2) / max(
                np.sum(residual[train] ** 2), 1e-12
            )
            candidates.append((training, trial))
        return candidates

    def partners(anchor, pool):
        for other in pool:
            if set(anchor.input_indices).isdisjoint(other.input_indices):
                for op in ops:
                    yield node(op, anchor, other)

    terminal_share = max(1, (budget - sum(costs.values())) // 2)
    fertile.extend(
        validate(
            _round_robin(partners(p, [*parents, *atoms]) for p in parents),
            terminal_share,
        )
    )
    report["first_stage_spent"] = sum(costs.values())
    shortlist = [
        n
        for _, n in sorted(fertile, key=lambda row: -row[0])[:10]
        if n.depth < cfg.max_composition_depth
    ]
    wrappers = (
        op
        for op in cfg.candidate_unary_operators
        if op in {"sin", "cos", "exp", "log_abs", "square"}
    )
    unary = list(wrappers) if cfg.enable_unary_composition else []

    def close(p):
        nodes = [FeatureNode(op, (p,)) for op in unary]
        return _round_robin(chain((q,), partners(q, parents)) for q in nodes)

    wrap_share = max(1, (budget - sum(costs.values())) * 2 // 3)
    validate(_round_robin(close(p) for p in parents), wrap_share)
    report["second_stage_spent"] = sum(costs.values()) - report["first_stage_spent"]
    remaining = budget - sum(costs.values())
    validate(
        _round_robin(partners(p, [*parents, *shortlist, *atoms]) for p in shortlist),
        remaining,
    )
    eng._archive_output_proposals(archive, seed)
    report.update(
        spent=sum(costs.values()), passed=len(archive), kernel_rows=min(384, len(train))
    )
    report["discovery_spent"] = report["spent"]
    if selected is None:
        return None
    readout_limit = min(4, report["budget"] - report["discovery_spent"])
    report["handoff_budget"] = readout_limit
    if readout_limit < 2 or not archive:
        return None
    known = {p.node.signature for p in selected}
    ranked = sorted((p for p in archive if p.node.signature not in known),
                    key=lambda p: (-p.improvement_score, p.depth, p.node.signature))[:readout_limit-1]
    if not ranked:
        return None
    decision = {"conditional_readouts": 0, "appended": False}
    candidate = eng._conditional_challenger(
        X, y, train, folds, sums, selected, ranked, decision, append=True)
    report["handoff"] = decision
    costs["handoff_readouts"] = report["handoff_spent"] = decision["conditional_readouts"]
    report["spent"] = sum(costs.values())
    if candidate is not None:
        baseline = np.asarray(decision["incumbent_r2"])
        delta = np.asarray(decision["challenger_r2"]) - baseline
        if np.all(delta > 1e-6) and np.all(delta / np.maximum(1 - baseline, 1e-12) >= .15):
            decision["appended"] = True
            return candidate
    return None
