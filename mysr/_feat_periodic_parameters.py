"""Private bounded train/construction-only periodic feature parameter search."""
import math

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from .feature_engineering import FeatureNode


class _ProbeBudgetExhausted(Exception):
    pass


def discover_periodic_atoms(train_X, train_y, construction_X, construction_y,
                            *, budget=512, grid_size=17, max_atoms=2,
                            eligible_columns=None):
    """Fit frequencies on train rows, select columns/refinements on construction.

    The signature intentionally has no validation arrays, target formula,
    benchmark identity, or native search. Each projection solve is counted.
    """
    with np.errstate(all="ignore"):
        center = np.mean(train_X, axis=0)
        scale = np.std(train_X, axis=0)
        target_center = float(np.mean(train_y))
        target_scale = float(np.std(train_y))
    report = dict(small_projection_solves=0, solve_budget=budget, budget_exhausted=False,
                  frequency_bounds_standardized=[0.125, 8.0], grid_size=grid_size,
                  max_atoms=max_atoms, train_rows=len(train_X), construction_rows=len(construction_X),
                  train_columns=train_X.shape[1], validation_target_access=False,
                  optimizer_calls=0, optimizer_reported_nfev=0, selected=[])
    if train_X.shape[1] + 2*max_atoms + 1 >= len(train_X):
        return [], dict(report, status="skipped", reason="insufficient_projection_degrees_of_freedom")
    if not (np.isfinite(center).all() and np.isfinite(scale).all()
            and np.isfinite(target_center) and np.isfinite(target_scale) and target_scale > 0):
        return [], dict(report, status="skipped", reason="nonfinite_or_constant_standardization")
    eligible = np.flatnonzero(scale > 1e-10)
    if eligible_columns is not None:
        allowed = set(eligible_columns)
        eligible = np.asarray([i for i in eligible if i in allowed], dtype=int)
    if not len(eligible):
        return [], dict(report, status="skipped", reason="no_eligible_variable_columns")
    safe_scale = np.where(scale > 1e-10, scale, 1.0)
    T = (train_X - center) / safe_scale
    C = (construction_X - center) / safe_scale
    yt = (train_y - target_center) / target_scale
    yc = (construction_y - target_center) / target_scale
    if not (np.isfinite(T).all() and np.isfinite(C).all()
            and np.isfinite(yt).all() and np.isfinite(yc).all()):
        return [], dict(report, status="skipped", reason="nonfinite_standardized_rows")
    grid = np.geomspace(0.125, 8.0, grid_size)

    def solve(columns, frequencies):
        if report["small_projection_solves"] >= budget:
            raise _ProbeBudgetExhausted
        report["small_projection_solves"] += 1
        train_parts = [np.ones(len(T)), *T.T]
        construction_parts = [np.ones(len(C)), *C.T]
        for col, omega in zip(columns, frequencies):
            train_parts.extend((np.sin(omega*T[:, col]), np.cos(omega*T[:, col])))
            construction_parts.extend((np.sin(omega*C[:, col]), np.cos(omega*C[:, col])))
        A = np.column_stack(train_parts)
        B = np.column_stack(construction_parts)
        beta = np.linalg.lstsq(A, yt, rcond=None)[0]
        residual = A @ beta - yt
        if not (np.isfinite(beta).all() and np.isfinite(residual).all()
                and np.isfinite(B @ beta).all()):
            raise FloatingPointError("Nonfinite periodic projection")
        return dict(columns=list(columns), frequencies=np.asarray(frequencies), beta=beta,
                    residual=residual, train_mse=float(np.mean(residual**2)),
                    construction_mse=float(np.mean((B @ beta-yc)**2)))

    try:
        current = solve([], [])
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return [], dict(report, status="skipped", reason="numerical_projection_failure")
    report["baseline_construction_mse"] = current["construction_mse"]
    try:
        for _ in range(max_atoms):
            trials = []
            for col in eligible:
                if col in current["columns"]:
                    continue
                columns = current["columns"] + [int(col)]
                prefix = list(current["frequencies"])
                grid_fits = [solve(columns, prefix+[omega]) for omega in grid]
                best_i = min(range(len(grid)), key=lambda i: grid_fits[i]["train_mse"])
                best = grid_fits[best_i]
                if 0 < best_i < len(grid)-1:
                    candidates = []

                    def objective(omega):
                        fit = solve(columns, prefix+[omega])
                        candidates.append(fit)
                        return fit["train_mse"]

                    report["optimizer_calls"] += 1
                    result = minimize_scalar(objective, bounds=(grid[best_i-1], grid[best_i+1]),
                                             method="bounded", options={"maxiter": 12, "xatol": 1e-6})
                    report["optimizer_reported_nfev"] += int(result.nfev)
                    if candidates:
                        best = min([best, *candidates], key=lambda fit: fit["train_mse"])
                trials.append(best)
            if not trials:
                break
            best = min(trials, key=lambda fit: fit["construction_mse"])
            if best["construction_mse"] >= 0.99*current["construction_mse"]:
                break
            current = best
            refinements = []

            def residual(frequencies):
                fit = solve(current["columns"], frequencies)
                refinements.append(fit)
                return fit["residual"]

            report["optimizer_calls"] += 1
            result = least_squares(residual, current["frequencies"], bounds=(0.125, 8.0),
                                   max_nfev=24, ftol=1e-11, xtol=1e-11, gtol=1e-11)
            report["optimizer_reported_nfev"] += int(result.nfev)
            if refinements:
                refined = min(refinements, key=lambda fit: fit["train_mse"])
                if refined["construction_mse"] < current["construction_mse"]:
                    current = refined
    except _ProbeBudgetExhausted:
        report["budget_exhausted"] = True
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        report["numerical_failure"] = True

    nodes = []
    offset = 1 + train_X.shape[1]
    for k, (col, omega) in enumerate(zip(current["columns"], current["frequencies"])):
        a, b = current["beta"][offset+2*k:offset+2*k+2]
        frequency = float(omega / safe_scale[col])
        phase = float((math.atan2(b, a)-frequency*center[col]+math.pi) % (2*math.pi)-math.pi)
        argument = FeatureNode("add", (FeatureNode("mul", (FeatureNode.constant(frequency),
                                                          FeatureNode.variable(col))),
                                       FeatureNode.constant(phase)))
        node = FeatureNode("sin", (argument,))
        nodes.append(node)
        report["selected"].append(dict(column=col, frequency=frequency, phase=phase,
                                        amplitude=float(np.hypot(a,b)*target_scale),
                                        signature=node.signature))
    report.update(status="completed", final_train_mse=current["train_mse"], final_construction_mse=current["construction_mse"],
                  retained_nodes=len(nodes), physical_work_complete=False,
                  accounting="every_small_projection_solve_including_optimizer_finite_differences")
    return nodes, report


def augment_seed_nodes(engine, values, base, budget):
    """Keep the default library untouched unless a supported opt-in probe runs."""
    cfg = engine.config
    report = dict(status="skipped", solve_budget=budget, small_projection_solves=0,
                  validation_target_access=False, physical_work_complete=False)
    engine._periodic_parameter_report_ = report
    if cfg.max_depth < 3 or "sin" not in cfg.unary_operators or not {"add", "mul"} <= set(cfg.binary_operators):
        report["reason"] = "requires_depth3_sin_add_mul"
        return base
    eligible = [i for i in range(engine.n_features_in_)
                if engine._dimension_check(FeatureNode("sin", (FeatureNode.variable(i),)))[0]]
    if not eligible:
        report["reason"] = "no_dimensionally_eligible_columns"
        return base
    nodes, report = discover_periodic_atoms(
        engine._values_train, engine._target_train,
        engine._values_construction, engine._target_construction,
        budget=budget, max_atoms=min(2, cfg.max_bundle_size, cfg.max_generated_features),
        eligible_columns=eligible)
    supported = [node for node in nodes
                 if node.depth <= cfg.max_depth and engine._dimension_check(node)[0]
                 and engine._feature_matrix((node,), values) is not None]
    report["supported_nodes"] = len(supported)
    engine._periodic_parameter_report_ = report
    selected, seen = [], set()
    for node in [*supported, *base]:
        if node.signature not in seen:
            selected.append(node)
            seen.add(node.signature)
            if len(selected) >= cfg.max_seed_nodes:
                break
    return selected
