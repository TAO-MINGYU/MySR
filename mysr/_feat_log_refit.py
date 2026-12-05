"""Refit a selected log gauge on full training data before native injection."""
import copy
from dataclasses import replace

import numpy as np

from ._feat_curve_interactions import aligned_scale
from ._feature_initialization import formula
from .feature_engineering import FeatureNode


def _log_atom(slope, intercept, column):
    product = FeatureNode("mul", (FeatureNode.constant(slope), FeatureNode.variable(column)))
    argument = FeatureNode("add", (product, FeatureNode.constant(intercept)))
    return FeatureNode("log_abs", (argument,))


def refit_log_initialization(ensemble, engine, X, y, names, initialization, costs):
    """Return a consistent new ensemble/head, or leave all input state intact.

    Structure selection and its private validation gate have already finished.
    Only the positive log-argument scale is refit, with the learned pole fixed.
    Selection metrics remain explicitly identified as pre-refit evidence.
    """
    result = copy.deepcopy(initialization)
    receipt = dict(status="declined", reason="unsupported_selected_head",
        linear_solve_attempts=0, linear_solve_calls=0,
        data_scope="full_training_after_structure_and_internal_gate_fixed",
        validation_metric_scope="before_full_training_parameter_refit",
        outer_validation_target_access=False, learned_pole_unchanged=True,
        physical_work_complete=False)
    result["log_parameter_refit"] = receipt
    if initialization.get("status") != "proposed":
        return ensemble, result
    shape = engine.report_.get("curve_parameter_search", {}).get("selected_shape")
    if not shape or shape["family"] != "log_abs" or shape["modulator"] is None:
        return ensemble, result
    try:
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all() or not np.isfinite(y).all():
            receipt["reason"] = "nonfinite_or_incompatible_training_data"
            return ensemble, result
        n = ensemble.n_features_in_
        if X.shape[1] != n or list(names) != ensemble.get_feature_names_out():
            return ensemble, result
        head = initialization["head"]
        indices = list(head["indices"])
        if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(names) for i in indices):
            return ensemble, result
        atom = _log_atom(shape["slope"], shape["intercept"], shape["column"])
        modulation = FeatureNode("mul", (FeatureNode.variable(shape["modulator"]), atom))
        proposals = ensemble.accepted_proposals_
        selected_nodes = [proposals[i-n].node if i >= n else None for i in indices]
        matches = lambda signature: [j for j, node in enumerate(selected_nodes) if node is not None and node.signature == signature]
        atom_matches, modulation_matches = matches(atom.signature), matches(modulation.signature)
        if len(atom_matches) != 1 or len(modulation_matches) != 1 or shape["modulator"] in indices:
            return ensemble, result
        atom_pos, mod_pos = atom_matches[0], modulation_matches[0]
        values = ensemble.transform(X)[:, indices]
        old_prediction = values @ np.asarray(head["coefficients"]) + head["intercept"]
        old_mse = float(np.mean((old_prediction-y)**2))
        design = np.column_stack([values, X[:, shape["modulator"]], np.ones(len(X))])
        receipt["linear_solve_attempts"] = 1
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        receipt["linear_solve_calls"] = 1
        result["linear_solve_calls"] = result.get("linear_solve_calls", 0) + 1
        transform = aligned_scale(shape["slope"], shape["intercept"], float(beta[-2]), float(beta[mod_pos]))
        if transform is None:
            receipt["reason"] = "unsafe_argument_scale"
            return ensemble, result
        new_atom = _log_atom(transform["slope"], transform["intercept"], shape["column"])
        new_modulation = FeatureNode("mul", (FeatureNode.variable(shape["modulator"]), new_atom))
        replacements = {indices[atom_pos]-n: new_atom, indices[mod_pos]-n: new_modulation}
        updated = list(proposals)
        for index, node in replacements.items():
            if node.ast_complexity(costs) != proposals[index].complexity or node.depth != proposals[index].depth:
                receipt["reason"] = "feature_cost_or_depth_changed"
                return ensemble, result
            updated[index] = replace(proposals[index], node=node, expression=node.expression(ensemble.variable_names_in_))
        # Build only local objects until every numeric and structural guard passes.
        candidate = copy.copy(ensemble)
        candidate.accepted_proposals_ = updated
        candidate.proposals_ = list(updated)
        after = candidate.transform(X)[:, indices]
        intercept = float(beta[-1]-beta[atom_pos]*transform["shift"])
        prediction = after @ beta[:len(indices)] + intercept
        mse = float(np.mean((prediction-y)**2))
        if not np.isfinite(mse) or not np.isfinite(prediction).all() or not np.allclose(prediction, design@beta, rtol=2e-11, atol=2e-12):
            receipt["reason"] = "compact_prediction_identity_failed"
            return ensemble, result
        if not np.isfinite(old_mse) or mse > old_mse:
            receipt["reason"] = "full_training_loss_not_reduced"
            return ensemble, result
        by_signature = {proposals[i].node.signature: node for i, node in replacements.items()}
        candidate.accepted_bundles_ = []
        for bundle in ensemble.accepted_bundles_:
            nodes = tuple(by_signature.get(node.signature, node) for node in bundle.nodes)
            candidate.accepted_bundles_.append(replace(bundle, nodes=nodes,
                expressions=tuple(node.expression(ensemble.variable_names_in_) for node in nodes)))
        candidate.report_ = copy.deepcopy(ensemble.report_)
        original_records = {r["name"]: r for r in ensemble.report_["accepted_features"]}
        candidate.report_["accepted_features"] = [
            dict(proposal.to_record(), sources=original_records[proposal.name].get("sources", []),
                 selection_metric_scope="before_full_training_parameter_refit") for proposal in updated]
        candidate.report_["accepted_bundles"] = [dict(bundle.to_record(),
            selection_metric_scope="before_full_training_parameter_refit") for bundle in candidate.accepted_bundles_]
        receipt.update(status="accepted", reason="full_training_loss_reduced",
            transformation=transform, old_training_mse=old_mse, training_mse=mse,
            changed_feature_names=[proposals[i].name for i in replacements],
            normal_equations_residual=float(np.linalg.norm(design.T@(design@beta-y))))
        candidate.report_["post_selection_log_refit"] = copy.deepcopy(receipt)
        candidate.report_["engine_reports"]["feat"]["parameter_scope"] = "before_full_training_log_refit"
        result["head"] = dict(indices=indices, coefficients=beta[:len(indices)].tolist(), intercept=intercept)
        result["formulas"] = [formula(result["head"], names)]
        result["internal_validation_scope"] = "before_full_training_parameter_refit"
        return candidate, result
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
        receipt.update(reason="numerical_refit_unavailable", numerical_error=str(error))
        return ensemble, result
