"""Bounded training-only log-pole refinement before native feature injection."""
import copy
import math
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from ._feat_curve_interactions import aligned_scale
from ._feat_log_refit import _log_atom
from ._feature_initialization import formula
from .feature_engineering import FeatureNode


class _ProjectionBudgetExhausted(Exception):
    pass


def _contains(node, signature):
    return node.signature == signature or any(_contains(child, signature) for child in node.children)


def refit_log_pole_initialization(ensemble, engine, X, y, names, initialization, costs):
    """Keep the selected structure/side fixed and return a consistent new graph.

    All coefficient and pole decisions use full training rows after the existing
    construction selection and validation gate. At most32 additional projection
    attempts fit within the remaining configured curve budget. Input objects are
    never mutated; attempted work remains reported when a candidate is declined.
    """
    result = copy.deepcopy(initialization)
    receipt = dict(status="declined", reason="unsupported_selected_head",
        projection_attempts=0, failed_projection_attempts=0, linear_solve_calls=0,
        scalar_optimizations=0, profiles=[], fixed_structure=True,
        outer_validation_target_access=False,
        data_scope="full_training_after_structure_and_internal_gate_fixed",
        validation_metric_scope="before_full_training_parameter_refit",
        physical_work_complete=False)
    result["log_pole_refit"] = receipt

    def finish(candidate=None):
        snapshot = ensemble if candidate is None else candidate
        result["linear_solve_calls"] = initialization.get("linear_solve_calls", 0)+receipt["linear_solve_calls"]
        if receipt["projection_attempts"]:
            if candidate is None:
                snapshot = copy.copy(ensemble)
            snapshot.report_ = copy.deepcopy(ensemble.report_)
            curve = snapshot.report_["engine_reports"]["feat"]["curve_parameter_search"]
            curve["small_projection_solves"] += receipt["projection_attempts"]
            curve["failed_projection_attempts"] = curve.get("failed_projection_attempts", 0)+receipt["failed_projection_attempts"]
            curve["optimizer_calls"] = curve.get("optimizer_calls", 0)+receipt["scalar_optimizations"]
            curve["post_selection_projection_solves"] = receipt["projection_attempts"]
            snapshot.report_["post_selection_log_pole_refit"] = copy.deepcopy(receipt)
        if candidate is not None:
            original_records = {record["name"]: record for record in ensemble.report_["accepted_features"]}
            snapshot.report_["accepted_features"] = [dict(proposal.to_record(),
                sources=original_records[proposal.name].get("sources", []),
                selection_metric_scope="before_full_training_parameter_refit") for proposal in snapshot.accepted_proposals_]
            snapshot.report_["accepted_bundles"] = [dict(bundle.to_record(),
                selection_metric_scope="before_full_training_parameter_refit") for bundle in snapshot.accepted_bundles_]
            snapshot.report_["engine_reports"]["feat"]["parameter_scope"] = "before_full_training_log_parameter_refit"
        return snapshot, result

    if initialization.get("status") != "proposed":
        return finish()
    config = getattr(engine, "config", None)
    if "log_abs" not in (getattr(config, "parameterized_curve_families", None) or ()):
        return finish()
    search = engine.report_.get("curve_parameter_search", {})
    shape = search.get("selected_shape")
    if not shape or shape["family"] != "log_abs" or shape["modulator"] is None:
        return finish()
    gauge = initialization.get("log_parameter_refit", {})
    current = gauge["transformation"] if gauge.get("status") == "accepted" else shape
    try:
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all() or not np.isfinite(y).all():
            receipt["reason"] = "nonfinite_or_incompatible_training_data"
            return finish()
        n = ensemble.n_features_in_
        if X.shape[1] != n or list(names) != ensemble.get_feature_names_out():
            return finish()
        head = initialization["head"]
        indices = list(head["indices"])
        proposals = ensemble.accepted_proposals_
        if len(indices) < 2 or len(set(indices)) != len(indices) or any(i < n or i >= n+len(proposals) for i in indices):
            return finish()
        nodes = [proposals[i-n].node for i in indices]
        if any(node is None for node in nodes):
            return finish()
        atom = _log_atom(current["slope"], current["intercept"], shape["column"])
        modulation = FeatureNode("mul", (FeatureNode.variable(shape["modulator"]), atom))
        atoms = [j for j, node in enumerate(nodes) if node.signature == atom.signature]
        mods = [j for j, node in enumerate(nodes) if node.signature == modulation.signature]
        if len(atoms) != 1 or len(mods) != 1:
            return finish()
        atom_pos, mod_pos = atoms[0], mods[0]
        if any(_contains(node, atom.signature) for j, node in enumerate(nodes) if j not in (atom_pos, mod_pos)):
            receipt["reason"] = "background_contains_selected_curve"
            return finish()
        curve = ensemble.report_["engine_reports"]["feat"]["curve_parameter_search"]
        remaining = config.parameterized_curve_budget-curve["small_projection_solves"]
        budget = min(32, remaining)
        if budget < 3:
            receipt["reason"] = "insufficient_remaining_projection_budget"
            return finish()
        values = ensemble.transform(X)[:, indices]
        old_prediction = values@np.asarray(head["coefficients"])+head["intercept"]
        old_mse = float(np.mean((old_prediction-y)**2))
        if not np.isfinite(old_mse) or old_mse <= 1e-24*max(float(np.var(y)), np.finfo(float).tiny):
            receipt["reason"] = "already_precise_or_nonfinite"
            return finish()
        x, mod = X[:, shape["column"]], X[:, shape["modulator"]]
        pole = -current["intercept"]/current["slope"]
        scale = float(np.std(x))
        if not np.isfinite(pole) or x.min() <= pole <= x.max() or scale <= 1e-12:
            receipt["reason"] = "unsupported_pole_domain"
            return finish()
        side = 1 if pole > x.max() else -1
        boundary = float(x.max() if side > 0 else x.min())
        z0 = math.log(side*(pole-boundary)/scale)
        lo, hi = max(math.log(.02), z0-math.log(4)), min(math.log(16.), z0+math.log(4))
        if not lo < z0 < hi:
            receipt["reason"] = "initial_pole_outside_refit_domain"
            return finish()
        receipt.update(old_pole=pole, side=side, boundary=boundary, coordinate_scale=scale,
            scalar_parameter_bounds=[lo, hi], solve_budget=budget, old_training_mse=old_mse)

        def solve(z):
            if receipt["projection_attempts"] >= budget:
                raise _ProjectionBudgetExhausted()
            receipt["projection_attempts"] += 1
            p = boundary+side*scale*math.exp(float(z))
            try:
                projected = values.copy()
                projected[:, atom_pos] = np.log(np.abs(x-p))
                projected[:, mod_pos] = mod*projected[:, atom_pos]
                design = np.column_stack([projected, mod, np.ones(len(X))])
                beta = np.linalg.lstsq(design, y, rcond=None)[0]
                receipt["linear_solve_calls"] += 1
                mse = float(np.mean((design@beta-y)**2))
                if not np.isfinite(beta).all() or not np.isfinite(mse):
                    raise FloatingPointError("nonfinite projection")
                receipt["profiles"].append(dict(z=float(z), pole=p, coefficients=beta.tolist(), training_mse=mse))
                return mse
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                receipt["failed_projection_attempts"] += 1
                return float("inf")

        solve(z0)
        receipt["scalar_optimizations"] = 1
        try:
            optimized = minimize_scalar(solve, bounds=(lo, hi), method="bounded",
                options=dict(maxiter=budget-1, xatol=1e-12))
            receipt["optimizer_success"] = bool(optimized.success)
        except _ProjectionBudgetExhausted:
            receipt["optimizer_success"] = False
        if not receipt["profiles"]:
            receipt["reason"] = "no_finite_projection"
            return finish()
        best = min(receipt["profiles"], key=lambda profile: profile["training_mse"])
        beta = np.asarray(best["coefficients"])
        transform = aligned_scale(1., -best["pole"], float(beta[-2]), float(beta[mod_pos]))
        if transform is None:
            receipt["reason"] = "unsafe_argument_scale"
            return finish()
        new_atom = _log_atom(transform["slope"], transform["intercept"], shape["column"])
        new_mod = FeatureNode("mul", (FeatureNode.variable(shape["modulator"]), new_atom))
        replacements = {indices[atom_pos]-n: new_atom, indices[mod_pos]-n: new_mod}
        updated = list(proposals)
        for index, node in replacements.items():
            if node.ast_complexity(costs) != proposals[index].complexity or node.depth != proposals[index].depth:
                receipt["reason"] = "feature_cost_or_depth_changed"
                return finish()
            updated[index] = replace(proposals[index], node=node, expression=node.expression(ensemble.variable_names_in_))
        candidate = copy.copy(ensemble)
        candidate.accepted_proposals_, candidate.proposals_ = updated, list(updated)
        intercept = float(beta[-1]-beta[atom_pos]*transform["shift"])
        prediction = candidate.transform(X)[:, indices]@beta[:len(indices)]+intercept
        mse = float(np.mean((prediction-y)**2))
        projected = values.copy()
        projected[:, atom_pos] = np.log(np.abs(x-best["pole"]))
        projected[:, mod_pos] = mod*projected[:, atom_pos]
        design = np.column_stack([projected, mod, np.ones(len(X))])
        if not np.isfinite(prediction).all() or not np.isfinite(mse) or not np.allclose(prediction, design@beta, rtol=2e-11, atol=2e-12):
            receipt["reason"] = "compact_prediction_identity_failed"
            return finish()
        if mse > old_mse:
            receipt["reason"] = "full_training_loss_not_reduced"
            return finish()
        by_signature = {proposals[i].node.signature: node for i, node in replacements.items()}
        candidate.accepted_bundles_ = []
        for bundle in ensemble.accepted_bundles_:
            changed = tuple(by_signature.get(node.signature, node) for node in bundle.nodes)
            candidate.accepted_bundles_.append(replace(bundle, nodes=changed,
                expressions=tuple(node.expression(ensemble.variable_names_in_) for node in changed)))
        receipt.update(status="accepted", reason="full_training_loss_reduced", candidate_pole=best["pole"],
            transformation=transform, training_mse=mse, changed_feature_names=[proposals[i].name for i in replacements],
            normal_equations_residual=float(np.linalg.norm(design.T@(design@beta-y))))
        result["head"] = dict(indices=indices, coefficients=beta[:len(indices)].tolist(), intercept=intercept)
        result["formulas"] = [formula(result["head"], names)]
        result["internal_validation_scope"] = "before_full_training_parameter_refit"
        return finish(candidate)
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
        receipt.update(reason="numerical_refit_unavailable", numerical_error=str(error))
        return finish()
