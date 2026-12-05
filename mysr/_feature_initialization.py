"""Private bounded, training-only initialization from engineered input columns."""
import time

import numpy as np


def _matrix(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("finite two-dimensional inputs required")
    return X


def fit_affine(X, y, indices):
    X = _matrix(X)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(X),) or not len(y) or not np.isfinite(y).all():
        raise ValueError("finite scalar targets required")
    values = X[:, indices]
    scales = np.max(np.abs(values), axis=0) if indices else np.empty(0)
    scales = np.where(scales > 0, scales, 1.0)
    scaled = values / scales
    means = np.mean(scaled, axis=0)
    design = np.column_stack([np.ones(len(X)), scaled-means])
    target_scale = max(float(np.max(np.abs(y))), np.finfo(float).tiny)
    solution = np.linalg.lstsq(design, y/target_scale, rcond=None)[0]
    coefficients = (solution[1:] / scales) * target_scale
    intercept = float(target_scale * (solution[0] - np.dot(solution[1:], means)))
    if not np.isfinite(coefficients).all() or not np.isfinite(intercept):
        raise ValueError("nonfinite affine coefficient")
    return dict(indices=list(indices), coefficients=coefficients.tolist(), intercept=intercept)


def predict_affine(model, X):
    values = _matrix(X)
    return values[:, model["indices"]] @ np.asarray(model["coefficients"]) + model["intercept"]


def sparse_head(X, y, construction_X, construction_y, *, complexities,
                max_terms=3, max_complexity=18, constant_cost=1.0, mul_cost=1.0, add_cost=1.0,
                preferred_groups=None):
    """Compare greedy prefixes and at most 32 supplied groups on construction rows.

    Coefficients always use fitting rows. Supplied groups do not enumerate new
    structures or relax term/expanded-complexity limits; absent groups preserve
    the legacy result and work report.
    """
    X, C = _matrix(X), _matrix(construction_X)
    y, cy = np.asarray(y, dtype=np.float64), np.asarray(construction_y, dtype=np.float64)
    if C.shape[1] != X.shape[1] or y.shape != (len(X),) or cy.shape != (len(C),):
        raise ValueError("incompatible data shapes")
    if not np.isfinite(y).all() or not np.isfinite(cy).all() or len(X) < 4 or not len(C):
        raise ValueError("finite nonempty fitting/construction partitions required")
    costs = np.asarray(complexities, dtype=float)
    if costs.shape != (X.shape[1],) or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("nonnegative feature complexities required")
    extra_cost = constant_cost + mul_cost + add_cost
    if not np.isfinite([constant_cost, mul_cost, add_cost]).all() or min(constant_cost, mul_cost, add_cost) < 0:
        raise ValueError("nonnegative finite operator/constant complexities required")
    groups = _validate_preferred_groups(preferred_groups, X.shape[1])
    scales = np.max(np.abs(X), axis=0)
    safe = np.where(scales > 0, scales, 1.0)
    scaled = X/safe
    centered = scaled-np.mean(scaled, axis=0)
    norms = np.linalg.norm(centered, axis=0)
    usable = np.isfinite(norms) & (norms > 1e-12)
    normalized = centered/np.where(usable, norms, 1.0)
    target_scale = max(float(np.max(np.abs(y))), np.finfo(float).tiny)
    residual = (y-np.mean(y))/target_scale
    selected, records = [], []
    for _ in range(min(max_terms, X.shape[1])):
        basis = np.column_stack([np.ones(len(X)), normalized[:, selected]])
        q, _ = np.linalg.qr(basis, mode="reduced")
        conditional = normalized - q @ (q.T @ normalized)
        conditional_norms = np.linalg.norm(conditional, axis=0)
        scores = np.abs(conditional.T @ residual) / np.where(conditional_norms > 1e-10, conditional_norms, 1.0)
        candidates = [j for j in range(X.shape[1]) if usable[j] and conditional_norms[j] > 1e-10 and j not in selected and
            round(sum(costs[selected])+costs[j]+extra_cost*(len(selected)+1)+constant_cost) <= max_complexity]
        if not candidates:
            break
        j = min(candidates, key=lambda j:(-scores[j], j))
        if scores[j] <= 1e-12 * max(1.0,float(np.linalg.norm(residual))):
            break
        selected.append(j)
        model = fit_affine(X, y, selected)
        prediction = predict_affine(model, C)
        if not np.isfinite(prediction).all():
            break
        model.update(complexity=round(sum(costs[selected])+extra_cost*len(selected)+constant_cost),
            construction_scaled_mse=float(np.mean(((prediction-cy)/target_scale)**2)))
        records.append(model)
        residual = (y-predict_affine(model, X))/target_scale
    greedy_solves = len(records)
    group_work = None
    if groups:
        group_work = dict(attempts=0, successful_solves=0, failed_solves=0,
                          nonfinite_predictions=0, reused_prefixes=0,
                          groups_skipped=0, duplicate_groups=0)
        seen = set()
        for group in groups:
            key = tuple(sorted(group))
            if key in seen:
                group_work["duplicate_groups"] += 1
                continue
            seen.add(key)
            complexity = round(sum(costs[list(group)]) + extra_cost*len(group) + constant_cost)
            if len(group) > max_terms or complexity > max_complexity:
                group_work["groups_skipped"] += 1
                continue
            if any(tuple(sorted(record["indices"])) == key for record in records):
                group_work["reused_prefixes"] += 1
                continue
            group_work["attempts"] += 1
            try:
                model = fit_affine(X, y, list(group))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                group_work["failed_solves"] += 1
                continue
            group_work["successful_solves"] += 1
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    prediction = predict_affine(model, C)
                    error = float(np.mean(((prediction-cy)/target_scale)**2))
                if not np.isfinite(prediction).all() or not np.isfinite(error):
                    group_work["nonfinite_predictions"] += 1
                    continue
                model.update(complexity=complexity, construction_scaled_mse=error)
                records.append(model)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                group_work["nonfinite_predictions"] += 1
    solves = greedy_solves + (group_work["successful_solves"] if group_work else 0)
    if not records:
        result = dict(selected=None, prefixes=[], linear_solve_calls=solves)
    else:
        best = min(records,key=lambda r:(r["construction_scaled_mse"],r["complexity"],r["indices"]))
        result = dict(selected=best,prefixes=records,linear_solve_calls=solves)
    if group_work is not None:
        result["preferred_group_work"] = group_work
    return result


def _validate_preferred_groups(groups, n_features):
    """Accept only a bounded, explicitly supplied collection of column groups."""
    if groups is None:
        return ()
    if not isinstance(groups, (tuple, list)):
        raise TypeError("preferred_groups must be a tuple, list, or None")
    if len(groups) > 32:
        raise ValueError("at most 32 preferred groups may be supplied")
    result = []
    for group in groups:
        if not isinstance(group, (tuple, list)) or not group:
            raise ValueError("preferred groups must be nonempty index sequences")
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
               or not 0 <= i < n_features for i in group):
            raise ValueError("preferred group indices must be valid integer columns")
        if len(set(group)) != len(group):
            raise ValueError("a preferred group must not repeat a column")
        result.append(tuple(int(i) for i in group))
    return tuple(result)


def _add_preferred_group_work(report, head):
    """Accumulate extra group work without changing legacy reports."""
    if "preferred_group_work" in head:
        stats = head["preferred_group_work"]
        work = report.setdefault("preferred_group_work", {key: 0 for key in stats})
        for key, value in stats.items():
            work[key] += value


def formula(model, names):
    terms = [f"({coefficient!r} * {names[index]})" for index,coefficient in
        zip(model["indices"],model["coefficients"])]
    return " + ".join(terms+[f"({model['intercept']!r})"])


def build_seed(ensemble, engine, raw_X, y, names, complexities, *, max_terms,
               maxsize, constant_cost=1.0, mul_cost=1.0, add_cost=1.0):
    """Select on private construction rows, gate independently, then refit."""
    started = time.perf_counter()
    report = dict(requested=True, status="skipped", reason="no_sparse_candidate",
                  formulas=[], linear_solve_calls=0, native_preview_evaluations=0,
                  work_accounting="successful_affine_solves_and_native_tree_previews",
                  physical_work_complete=False)
    try:
        groups = None
        config = getattr(engine, "config", None)
        if (getattr(config, "proxy_model", "ridge") == "sparse_affine"
                or "log_abs" in (getattr(config, "parameterized_curve_families", None) or ())):
            group = tuple(range(engine.n_features_in_, len(complexities)))
            groups = (group,) if group else ()
        head = sparse_head(
            ensemble.transform(engine._values_train), engine._target_train,
            ensemble.transform(engine._values_construction), engine._target_construction,
            complexities=complexities, max_terms=max_terms, max_complexity=maxsize,
            constant_cost=constant_cost, mul_cost=mul_cost, add_cost=add_cost,
            preferred_groups=groups,
        )
        report["linear_solve_calls"] = head["linear_solve_calls"]
        _add_preferred_group_work(report, head)
        if head["selected"] is None:
            return report
        prediction = predict_affine(head["selected"], ensemble.transform(engine._values_validation))
        nmse = engine._nmse(engine._target_validation, prediction)
        baseline = engine.report_["baseline_validation_nmse"]
        report.update(
            internal_validation_nmse=nmse if np.isfinite(nmse) else None,
            raw_baseline_validation_nmse=baseline if np.isfinite(baseline) else None,
        )
        if not np.isfinite(nmse) or not np.isfinite(baseline):
            report["reason"] = "nonfinite_internal_validation_metric"
            return report
        if baseline-nmse < engine.config.min_validation_improvement:
            report["reason"] = "insufficient_internal_validation_improvement"
            return report
        refit = fit_affine(ensemble.transform(raw_X), y, head["selected"]["indices"])
        report["linear_solve_calls"] += 1
        report.update(status="proposed", reason="internal_validation_passed",
                      formulas=[formula(refit, names)], head=refit,
                      required_features=[str(names[i]) for i in refit["indices"]],
                      proposed_complexity=head["selected"]["complexity"])
        return report
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        report.update(reason="numerical_head_unavailable", numerical_error=str(error))
        return report
    finally:
        report["setup_seconds"] = time.perf_counter()-started


def build_raw_seed(engine, raw_X, y, names, complexities, *, max_terms,
                   maxsize, constant_cost=1.0, mul_cost=1.0, add_cost=1.0):
    """Validate a sparse raw head against a training-mean constant, then refit.

    A good raw proxy needs no generated features. Reuse its construction-selected
    model when it satisfies the native seed limits; its earlier proxy solves are
    reported separately from incremental initialization work.
    """
    started = time.perf_counter()
    report = {
        "requested": True, "status": "skipped", "reason": "no_sparse_raw_candidate",
        "formulas": [], "linear_solve_calls": 0, "native_preview_evaluations": 0,
        "work_accounting": "successful_incremental_affine_solves_and_native_tree_previews",
        "physical_work_complete": False, "source": "raw_sparse_proxy",
        "validation_reference": "training_mean_constant",
        "reused_sparse_proxy_head": False, "reused_proxy_linear_solve_calls": 0,
    }
    try:
        cached = getattr(engine, "_sparse_proxy_models_", {}).get(())
        model = cached["model"] if cached is not None else None
        costs = np.asarray(complexities, dtype=float)
        extra_cost = constant_cost + mul_cost + add_cost
        eligible = model is not None and 0 < len(model["indices"]) <= max_terms
        if eligible:
            eligible = all(0 <= i < len(costs) for i in model["indices"])
        if eligible:
            complexity = round(sum(costs[model["indices"]])
                               + extra_cost * len(model["indices"]) + constant_cost)
            eligible = complexity <= maxsize
        if eligible:
            report.update(reused_sparse_proxy_head=True,
                          reused_proxy_linear_solve_calls=cached["linear_solve_calls"])
        else:
            head = sparse_head(
                engine._values_train, engine._target_train,
                engine._values_construction, engine._target_construction,
                complexities=complexities, max_terms=max_terms, max_complexity=maxsize,
                constant_cost=constant_cost, mul_cost=mul_cost, add_cost=add_cost,
            )
            report["linear_solve_calls"] = head["linear_solve_calls"]
            model = head["selected"]
            if model is None:
                return report
            complexity = model["complexity"]
        prediction = predict_affine(model, engine._values_validation)
        nmse = engine._nmse(engine._target_validation, prediction)
        null_prediction = np.full(len(engine._target_validation),
                                  float(np.mean(engine._target_train)))
        null_nmse = engine._nmse(engine._target_validation, null_prediction)
        report.update(internal_validation_nmse=nmse if np.isfinite(nmse) else None,
                      null_baseline_validation_nmse=null_nmse if np.isfinite(null_nmse) else None,
                      raw_baseline_validation_nmse=engine.report_.get("baseline_validation_nmse"))
        if not np.isfinite(nmse) or not np.isfinite(null_nmse):
            report["reason"] = "nonfinite_internal_validation_metric"
            return report
        if null_nmse - nmse < engine.config.min_validation_improvement:
            report["reason"] = "insufficient_constant_baseline_validation_improvement"
            return report
        refit = fit_affine(raw_X, y, model["indices"])
        report["linear_solve_calls"] += 1
        report.update(status="proposed", reason="raw_constant_baseline_validation_passed",
                      formulas=[formula(refit, names)], head=refit,
                      required_features=[str(names[i]) for i in refit["indices"]],
                      proposed_complexity=complexity)
        return report
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        report.update(reason="numerical_head_unavailable", numerical_error=str(error))
        return report
    finally:
        report["setup_seconds"] = time.perf_counter() - started


def native_seed_guesses(jl, jl_array, values, names, options, operators, report):
    """Preview generated seeds without changing any true native loss scores."""
    if report.get("status") != "proposed":
        return None
    names = [str(name) for name in names]
    if not set(report["required_features"]).issubset(names):
        report.update(status="skipped", reason="seed_features_removed")
        return None
    if "+" not in operators.get(2, []) or "*" not in operators.get(2, []):
        report.update(status="skipped", reason="requires_addition_and_multiplication")
        return None
    preview = jl.seval("""function (text, values, names, options)
        SR = MySRCore.SymbolicRegression
        tree = SR.parse_expression(String(text); operators=options.operators,
            variable_names=String.(names), node_type=SR.Node{eltype(values),2})
        prediction, complete = SR.eval_tree_array(tree, values, options)
        return (valid=complete && all(isfinite, prediction) && SR.check_constraints(tree, options),
            complexity=SR.compute_complexity(tree, options))
    end""")
    started = time.perf_counter()
    checked = preview(report["formulas"][0], values, jl_array(names), options)
    report["native_preview_seconds"] = time.perf_counter()-started
    report["native_preview_evaluations"] += 1
    report["native_complexity"] = int(checked.complexity)
    if checked.valid:
        report.update(status="accepted", reason="native_constraints_passed")
        return list(report["formulas"])
    report.update(status="skipped", reason="native_constraints_or_domain")
    return None
