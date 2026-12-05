"""Private bounded train/construction-only exponential and reciprocal atoms."""
import math

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from .feature_engineering import FeatureNode


class _BudgetExhausted(Exception):
    pass


def discover_curve_atoms(train_X, train_y, construction_X, construction_y, *,
                         budget=512, max_atoms=2, families=("exp", "reciprocal"),
                         eligible_columns=None):
    """Project linear coefficients while fitting one shape parameter per atom.

    Rates are bounded in standardized coordinates. Reciprocal poles remain
    outside the observed train/construction interval; finite support on all
    available training rows still needs the existing FEAT acceptance check.
    Every projection attempt, including finite differences/failures, is counted.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if isinstance(max_atoms, bool) or not isinstance(max_atoms, int) or max_atoms < 1:
        raise ValueError("max_atoms must be a positive integer")
    if max_atoms > 2:
        raise ValueError("curve parameter search supports at most two atoms")
    if not set(families) <= {"exp", "reciprocal", "log_abs"}:
        raise ValueError("unsupported atom family")
    report = dict(status="skipped", solve_budget=budget, small_projection_solves=0,
        failed_projection_attempts=0, budget_exhausted=False, selected=[],
        validation_target_access=False, physical_work_complete=False,
        accounting="all_small_projection_attempts_including_finite_differences",
        optimizer_calls=0, completed_grid_candidates=0,
        exponential_rate_bounds_standardized=[-8.0, 8.0],
        reciprocal_pole_distance_bounds_standardized=[0.02, 16.0])
    train_X = np.asarray(train_X, dtype=float)
    construction_X = np.asarray(construction_X, dtype=float)
    train_y = np.asarray(train_y, dtype=float)
    construction_y = np.asarray(construction_y, dtype=float)
    if (train_X.ndim != 2 or construction_X.ndim != 2
            or train_X.shape[1] != construction_X.shape[1]
            or train_y.shape != (len(train_X),)
            or construction_y.shape != (len(construction_X),)):
        raise ValueError("incompatible matrix/target shapes")
    report.update(train_rows=len(train_X), construction_rows=len(construction_X),
                  columns=train_X.shape[1])
    if not budget or not families:
        return [], dict(report, reason="disabled_or_empty_vocabulary")
    if len(train_X) <= train_X.shape[1] + max_atoms + 1 or not len(construction_X):
        return [], dict(report, reason="insufficient_projection_degrees_of_freedom")
    if not all(np.isfinite(v).all() for v in (train_X, train_y, construction_X, construction_y)):
        return [], dict(report, reason="nonfinite_input")
    with np.errstate(all="ignore"):
        center, scale = np.mean(train_X, axis=0), np.std(train_X, axis=0)
        y_center, y_scale = float(np.mean(train_y)), float(np.std(train_y))
    if not (np.isfinite(center).all() and np.isfinite(scale).all()
            and np.isfinite(y_scale) and y_scale > 0):
        return [], dict(report, reason="constant_or_nonfinite_standardization")
    eligible = [int(i) for i in np.flatnonzero(scale > 1e-10)]
    if eligible_columns is not None:
        allowed = set(eligible_columns)
        eligible = [i for i in eligible if i in allowed]
    if not eligible:
        return [], dict(report, reason="no_eligible_columns")
    safe_scale = np.where(scale > 1e-10, scale, 1.0)
    T, C = (train_X-center)/safe_scale, (construction_X-center)/safe_scale
    yt, yc = (train_y-y_center)/y_scale, (construction_y-y_center)/y_scale
    if not all(np.isfinite(v).all() for v in (T, C, yt, yc)):
        return [], dict(report, reason="nonfinite_standardized_input")
    lower = np.minimum(T.min(axis=0), C.min(axis=0))
    upper = np.maximum(T.max(axis=0), C.max(axis=0))
    base_train = np.column_stack([np.ones(len(T)), T])
    base_construction = np.column_stack([np.ones(len(C)), C])
    # Coarse coverage first; spend refinement on a few genuinely competitive
    # structures. Three-column/two-atom probes leave enough of the same512
    # budget to jointly optimize both rates instead of freezing the first one.
    exp_grid = np.r_[-np.geomspace(8.0, 0.125, 9), np.geomspace(0.125, 8.0, 9)]
    pole_grid = np.linspace(math.log(.02), math.log(16.), 9)
    report.update(refinement_shortlist=4, prefix_beam_width=2, refinement_candidates=[], coarse_exp_points=18, coarse_pole_points_per_side=9,
                  coarse_groups_completed=0, joint_refinement_attempts=0)

    def columns_for(atoms, parameters, values):
        columns = []
        with np.errstate(all="ignore"):
            for (family, col, side), parameter in zip(atoms, parameters):
                if family == "exp":
                    columns.append(np.exp(parameter*values[:, col]))
                else:
                    boundary = lower[col] if side < 0 else upper[col]
                    shift = boundary + side*np.exp(parameter)
                    argument = values[:, col]-shift
                    columns.append(np.log(np.abs(argument)) if family == "log_abs" else 1.0/argument)
        return columns

    def solve(atoms, parameters):
        if report["small_projection_solves"] >= budget:
            raise _BudgetExhausted
        report["small_projection_solves"] += 1
        try:
            A = np.column_stack([base_train, *columns_for(atoms, parameters, T)])
            B = np.column_stack([base_construction, *columns_for(atoms, parameters, C)])
            if not (np.isfinite(A).all() and np.isfinite(B).all()):
                raise FloatingPointError("nonfinite atom values")
            beta = np.linalg.lstsq(A, yt, rcond=None)[0]
            residual, prediction = A@beta-yt, B@beta
            if not (np.isfinite(beta).all() and np.isfinite(residual).all() and np.isfinite(prediction).all()):
                raise FloatingPointError("nonfinite projected values")
            train_mse = float(np.mean(residual**2))
            construction_mse = float(np.mean((prediction-yc)**2))
            if not np.isfinite([train_mse, construction_mse]).all():
                raise FloatingPointError("nonfinite projected metrics")
            return dict(atoms=list(atoms), parameters=np.asarray(parameters), beta=beta,
                residual=residual, train_mse=train_mse,
                construction_mse=construction_mse)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            report["failed_projection_attempts"] += 1
            raise

    try:
        current = solve([], [])
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return [], dict(report, reason="numerical_baseline_failure")
    report["baseline_construction_mse"] = current["construction_mse"]
    if current["train_mse"] <= 1e-24 and current["construction_mse"] <= 1e-24:
        return [], dict(report, reason="raw_affine_already_precise")
    def coarse(prefix):
        trials = []
        try:
            for family in families:
                for col in eligible:
                    if any(a[0] == family and a[1] == col for a in prefix["atoms"]):
                        continue
                    for side in ((0,) if family == "exp" else (-1, 1)):
                        atom = (family, col, side)
                        grid = exp_grid if family == "exp" else pole_grid
                        fits = []
                        for parameter in grid:
                            fit = solve(prefix["atoms"]+[atom], [*prefix["parameters"], parameter])
                            fits.append(fit)
                            report["completed_grid_candidates"] += 1
                        i = min(range(len(fits)), key=lambda i: fits[i]["train_mse"])
                        trials.append(dict(fits[i], grid_index=i, grid=grid))
                        report["coarse_groups_completed"] += 1
        except _BudgetExhausted:
            report["budget_exhausted"] = True
        return trials

    def refine(trial, allocations_left=1):
        best = trial
        try:
            if len(trial["atoms"]) == 1:
                grid, i = trial["grid"], trial["grid_index"]
                family = trial["atoms"][0][0]
                if 0 < i < len(grid)-1 and (family != "exp" or grid[i-1]*grid[i+1] > 0):
                    fits = []

                    def objective(parameter):
                        fit = solve(trial["atoms"], [parameter])
                        fits.append(fit)
                        return fit["train_mse"]

                    report["optimizer_calls"] += 1
                    try:
                        minimize_scalar(objective, bounds=(grid[i-1], grid[i+1]),
                            method="bounded", options=dict(maxiter=12, xatol=1e-8))
                    finally:
                        if fits:
                            best = min([best, *fits], key=lambda f:f["train_mse"])
            available = budget-report["small_projection_solves"]
            # Reserve a fair finite-difference allowance for each finalist.
            # The hard solve() counter still covers all actual attempts.
            nfev = min(24, available//((len(trial["atoms"])+1)*allocations_left))
            if nfev < 1:
                return best
            fits = []

            def residual(parameters):
                fit = solve(trial["atoms"], parameters)
                fits.append(fit)
                return fit["residual"]

            lo = [-8. if a[0] == "exp" else math.log(.02) for a in trial["atoms"]]
            hi = [8. if a[0] == "exp" else math.log(16.) for a in trial["atoms"]]
            report["optimizer_calls"] += 1
            report["joint_refinement_attempts"] += 1
            try:
                least_squares(residual, best["parameters"], bounds=(lo, hi), max_nfev=nfev,
                    ftol=1e-11, xtol=1e-11, gtol=1e-11)
            finally:
                if fits:
                    best = min([best, *fits], key=lambda f:f["train_mse"])
        except _BudgetExhausted:
            report["budget_exhausted"] = True
        report["refinement_candidates"].append(dict(atoms=best["atoms"],
            train_mse=best["train_mse"], construction_mse=best["construction_mse"]))
        return best

    try:
        first = coarse(current)
        # Keep one training-ranked prefix per configured family. A reciprocal
        # approximation to an exponential must not remove the exponential
        # branch before both nonlinear terms can be fitted jointly.
        parents = []
        for family in dict.fromkeys(families):
            pool = [fit for fit in first if fit["atoms"][0][0] == family]
            if pool:
                parents.append(refine(min(pool, key=lambda f:f["train_mse"])))
                precise = [f for f in parents if f["train_mse"] <= 1e-24 and f["construction_mse"] <= 1e-24]
                if precise:
                    current = min(precise, key=lambda f:f["construction_mse"])
                    break
        else:
            candidates = [current, *first, *parents]
            if max_atoms >= 2 and not report["budget_exhausted"]:
                pairs = [fit for parent in parents for fit in coarse(parent)]
                candidates.extend(pairs)
                # Ensure the few refined pairs cover distinct family patterns,
                # then fill remaining slots by training error. No C/V ranking
                # is used to allocate the joint optimizer budget.
                shortlist = []
                patterns = sorted({tuple(sorted(a[0] for a in fit["atoms"])) for fit in pairs})
                for pattern in patterns:
                    pool = [f for f in pairs if tuple(sorted(a[0] for a in f["atoms"])) == pattern]
                    shortlist.append(min(pool, key=lambda f:f["train_mse"]))
                selected_ids = {id(f) for f in shortlist}
                for fit in sorted(pairs, key=lambda f:f["train_mse"]):
                    if id(fit) not in selected_ids and len(shortlist) < 4:
                        shortlist.append(fit)
                        selected_ids.add(id(fit))
                for i, trial in enumerate(shortlist):
                    candidates.append(refine(trial, len(shortlist)-i))
            best = min(candidates, key=lambda f:f["construction_mse"])
            if best["construction_mse"] < .99*current["construction_mse"]:
                current = best
    except _BudgetExhausted:
        report["budget_exhausted"] = True
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        report["numerical_search_failure"] = True

    nodes = []
    for (family, col, side), parameter in zip(current["atoms"], current["parameters"]):
        if family == "exp":
            slope, intercept = float(parameter/safe_scale[col]), float(-parameter*center[col]/safe_scale[col])
        else:
            boundary = lower[col] if side < 0 else upper[col]
            shift = boundary + side*np.exp(parameter)
            slope, intercept = float(1./safe_scale[col]), float(-center[col]/safe_scale[col]-shift)
        argument = FeatureNode("add", (FeatureNode("mul", (FeatureNode.constant(slope), FeatureNode.variable(col))), FeatureNode.constant(intercept)))
        node = FeatureNode(family, (argument,))
        nodes.append(node)
        report["selected"].append(dict(family=family, column=col, side=side,
            standardized_parameter=float(parameter), slope=slope, intercept=intercept,
            expression=node.expression([f"x{i}" for i in range(train_X.shape[1])]),
            signature=node.signature))
    report.update(status="completed", final_train_mse=current["train_mse"],
        final_construction_mse=current["construction_mse"], retained_nodes=len(nodes))
    return nodes, report


def augment_seed_nodes(engine, values, base, budget):
    """Offer supported atoms through the existing FEAT validation pipeline."""
    cfg = engine.config
    report = dict(status="skipped", solve_budget=budget, small_projection_solves=0,
        validation_target_access=False, physical_work_complete=False)
    engine._curve_parameter_report_ = report
    if cfg.max_depth < 3 or not {"add", "mul"} <= set(cfg.binary_operators):
        report["reason"] = "requires_depth3_add_mul"
        return base
    configured = getattr(cfg, "parameterized_curve_families", None)
    choices = ("exp", "reciprocal") if configured is None else configured
    families = tuple(family for family in choices
                     if family in cfg.unary_operators)
    if not families:
        report["reason"] = ("requires_exp_or_reciprocal_vocabulary" if configured is None
                            else "requires_configured_curve_vocabulary")
        return base
    # Both parameterizations add an ordinary scalar offset to the input.
    # Dimensionful offsets are not inferred from unlabelled float constants.
    eligible = [i for i in range(engine.n_features_in_)
                if engine._dimension_check(FeatureNode("exp", (FeatureNode.variable(i),)))[0]]
    if not eligible:
        report["reason"] = "no_dimensionally_eligible_columns"
        return base
    if getattr(cfg, "parameterized_curve_interactions", False):
        if cfg.max_depth < 4:
            report["reason"] = "interaction_mode_requires_depth4"
            return base
        from ._feat_curve_interactions import discover_modulated_curve

        nodes, report = discover_modulated_curve(
            engine._values_train, engine._target_train,
            engine._values_construction, engine._target_construction,
            budget=budget, max_basis=cfg.max_seed_nodes,
            max_features=min(cfg.max_bundle_size, cfg.max_generated_features),
            max_terms=cfg.proxy_max_terms,max_complexity=cfg.proxy_max_complexity,
            families=families,eligible_columns=eligible,
            complexity_spec=engine.complexity_spec_)
    else:
        nodes, report = discover_curve_atoms(
            engine._values_train, engine._target_train,
            engine._values_construction, engine._target_construction,
            budget=budget, max_atoms=min(2, cfg.max_bundle_size, cfg.max_generated_features),
            families=families, eligible_columns=eligible)
    supported = [node for node in nodes
                 if node.depth <= cfg.max_depth and engine._dimension_check(node)[0]
                 and engine._feature_matrix((node,), values) is not None]
    report["supported_nodes"] = len(supported)
    report["families"] = list(families)
    engine._curve_parameter_report_ = report
    selected, seen = [], set()
    for node in [*supported, *base]:
        if node.signature not in seen:
            selected.append(node)
            seen.add(node.signature)
            if len(selected) >= cfg.max_seed_nodes:
                break
    supported_signatures = {node.signature for node in supported}
    joint = tuple(node for node in selected if node.signature in supported_signatures)
    report["retained_seed_nodes"] = len(joint)
    # These atoms were fitted together. Singleton ranking can discard both
    # before their complementary contribution is ever scored by FEAT.
    if len(joint) >= 2:
        engine._curve_seed_bundle_ = joint
    return selected
