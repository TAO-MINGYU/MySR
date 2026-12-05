"""Private bounded two-input periodic projection and opt-in seed preparation."""
import itertools
import math

import numpy as np
from scipy.optimize import least_squares

from .feature_engineering import FeatureNode


class _BudgetExhausted(Exception):
    pass


def discover_periodic_pair(train_X, train_y, construction_X, construction_y,
                           *, budget=1024, eligible_columns=None):
    """Fit mixed frequencies on private training, choose on construction rows."""
    report = {"status": "skipped", "solve_budget": budget, "small_projection_solves": 0,
                  "budget_exhausted": False, "train_rows": len(train_X),
                  "construction_rows": len(construction_X), "train_columns": train_X.shape[1],
                  "validation_target_access": False, "optimizer_calls": 0,
                  "optimizer_reported_nfev": 0, "possible_pairs": 0, "pairs_started": 0,
                  "pairs_grid_complete": 0, "retained_pair_peak": 0, "selected": [],
                  "frequency_bounds_standardized": [[.125, 8.], [-8., 8.]],
                  "grid_magnitudes": [.25, .5, 1., 2., 4.], "max_atoms": 1,
                  "physical_work_complete": False,
                  "accounting": "every_small_projection_solve_including_optimizer_finite_differences"}
    if budget == 0:
        return [], dict(report, reason="disabled")
    if train_X.shape[1] + 3 >= len(train_X):
        return [], dict(report, reason="insufficient_projection_degrees_of_freedom")
    with np.errstate(all="ignore"):
        center, scale = np.mean(train_X, axis=0), np.std(train_X, axis=0)
        target_center, target_scale = float(np.mean(train_y)), float(np.std(train_y))
    if not (np.isfinite(center).all() and np.isfinite(scale).all()
            and np.isfinite(target_center) and np.isfinite(target_scale) and target_scale > 0):
        return [], dict(report, reason="nonfinite_or_constant_standardization")
    eligible = np.flatnonzero(scale > 1e-10)
    if eligible_columns is not None:
        allowed = set(eligible_columns)
        eligible = np.asarray([i for i in eligible if i in allowed], dtype=int)
    if len(eligible) < 2:
        return [], dict(report, reason="fewer_than_two_eligible_columns")
    safe_scale = np.where(scale > 1e-10, scale, 1.)
    T, C = (train_X - center) / safe_scale, (construction_X - center) / safe_scale
    yt, yc = (train_y - target_center) / target_scale, (construction_y - target_center) / target_scale
    if not (np.isfinite(T).all() and np.isfinite(C).all()
            and np.isfinite(yt).all() and np.isfinite(yc).all()):
        return [], dict(report, reason="nonfinite_standardized_rows")
    report["possible_pairs"] = len(eligible) * (len(eligible) - 1) // 2
    train_base = np.column_stack([np.ones(len(T)), T])
    construction_base = np.column_stack([np.ones(len(C)), C])

    def solve(pair=None, omega=None):
        if report["small_projection_solves"] >= budget:
            raise _BudgetExhausted
        report["small_projection_solves"] += 1
        A, B = train_base, construction_base
        if pair is not None:
            t, c = T[:, pair] @ omega, C[:, pair] @ omega
            A = np.column_stack([A, np.sin(t), np.cos(t)])
            B = np.column_stack([B, np.sin(c), np.cos(c)])
        beta = np.linalg.lstsq(A, yt, rcond=None)[0]
        residual, prediction = A @ beta - yt, B @ beta
        if not (np.isfinite(beta).all() and np.isfinite(residual).all() and np.isfinite(prediction).all()):
            raise FloatingPointError("Nonfinite periodic pair projection")
        return {"pair": pair, "omega": None if omega is None else np.asarray(omega),
                    "beta": beta, "residual": residual, "train_mse": float(np.mean(residual**2)),
                    "construction_mse": float(np.mean((prediction - yc)**2))}

    try:
        baseline = solve()
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return [], dict(report, reason="numerical_projection_failure")
    report["baseline_construction_mse"] = baseline["construction_mse"]
    retained = []
    try:
        for pair in itertools.combinations(map(int, eligible), 2):
            report["pairs_started"] += 1
            best = None
            for first in report["grid_magnitudes"]:
                for second in report["grid_magnitudes"]:
                    for sign in (-1., 1.):
                        trial = solve(pair, np.asarray([first, sign * second]))
                        if best is None or trial["train_mse"] < best["train_mse"]:
                            best = trial
            report["pairs_grid_complete"] += 1
            retained.append(best)
            retained.sort(key=lambda fit: fit["train_mse"])
            del retained[3:]
            report["retained_pair_peak"] = max(report["retained_pair_peak"], len(retained))
        # Only the three training-ranked pair candidates receive nonlinear work.
        for index, candidate in enumerate(list(retained)):
            best = candidate

            def residual(omega, *, pair=candidate["pair"]):
                nonlocal best
                trial = solve(pair, omega)
                if trial["train_mse"] < best["train_mse"]:
                    best = trial
                return trial["residual"]

            report["optimizer_calls"] += 1
            result = least_squares(residual, candidate["omega"], bounds=([.125, -8.], [8., 8.]),
                                   max_nfev=24, ftol=1e-11, xtol=1e-11, gtol=1e-11)
            report["optimizer_reported_nfev"] += int(result.nfev)
            # Construction may reject a training-only refinement.
            if best["construction_mse"] < candidate["construction_mse"]:
                retained[index] = best
    except _BudgetExhausted:
        report["budget_exhausted"] = True
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as error:
        report.update(numerical_failure=True, numerical_error=str(error))
    report["enumeration_complete"] = report["pairs_grid_complete"] == report["possible_pairs"]
    if not retained:
        return [], dict(report, reason="no_completed_pair_candidate")
    chosen = min(retained, key=lambda fit: fit["construction_mse"])
    if chosen["construction_mse"] >= .99 * baseline["construction_mse"]:
        return [], dict(report, reason="no_construction_improvement")
    pair = chosen["pair"]
    frequencies = chosen["omega"] / safe_scale[list(pair)]
    a, b = chosen["beta"][-2:]
    phase = float((math.atan2(b, a) - np.dot(frequencies, center[list(pair)]) + math.pi) % (2 * math.pi) - math.pi)
    terms = [FeatureNode("mul", (FeatureNode.constant(float(w)), FeatureNode.variable(col)))
             for col, w in zip(pair, frequencies)]
    argument = FeatureNode("add", (FeatureNode("add", tuple(terms)), FeatureNode.constant(phase)))
    node = FeatureNode("sin", (argument,))
    report.update(status="completed", final_train_mse=chosen["train_mse"],
                  final_construction_mse=chosen["construction_mse"], retained_nodes=1,
                  selected=[{"columns": list(pair), "frequencies": frequencies.tolist(), "phase": phase,
                                 "amplitude": float(np.hypot(a, b) * target_scale), "signature": node.signature}])
    return [node], report


def augment_pair_seed_nodes(engine, values, base, budget, univariate_budget):
    """Run explicit univariate work, then prepend a supported two-input atom."""
    if univariate_budget:
        from ._feat_periodic_parameters import augment_seed_nodes

        base = augment_seed_nodes(engine, values, base, univariate_budget)
    cfg = engine.config
    report = {"status": "skipped", "solve_budget": budget, "small_projection_solves": 0,
                  "validation_target_access": False, "physical_work_complete": False}
    engine._periodic_pair_parameter_report_ = report
    if cfg.max_depth < 4 or "sin" not in cfg.unary_operators or not {"add", "mul"} <= set(cfg.binary_operators):
        report["reason"] = "requires_depth4_sin_add_mul"
        return base
    eligible = [i for i in range(engine.n_features_in_)
                if engine._dimension_check(FeatureNode("sin", (FeatureNode.variable(i),)))[0]]
    if len(eligible) < 2:
        report["reason"] = "fewer_than_two_dimensionally_eligible_columns"
        return base
    nodes, report = discover_periodic_pair(
        engine._values_train, engine._target_train,
        engine._values_construction, engine._target_construction,
        budget=budget, eligible_columns=eligible)
    supported = [node for node in nodes if node.depth <= cfg.max_depth
                 and engine._dimension_check(node)[0]
                 and engine._feature_matrix((node,), values) is not None]
    report["supported_nodes"] = len(supported)
    engine._periodic_pair_parameter_report_ = report
    selected, seen = [], set()
    for node in [*supported, *base]:
        if node.signature not in seen:
            selected.append(node)
            seen.add(node.signature)
            if len(selected) >= cfg.max_seed_nodes:
                break
    return selected
