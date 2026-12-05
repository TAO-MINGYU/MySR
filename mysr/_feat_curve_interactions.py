"""Bounded curve proposals with one conditionally selected raw modulator.

Shape parameters use private training rows. Private construction rows select
the sparse structure; ordinary FEAT validation still decides acceptance.
"""
import math

import numpy as np
from scipy.optimize import minimize_scalar

from .feature_engineering import FeatureComplexitySpec, FeatureNode
from ._feature_initialization import _add_preferred_group_work, sparse_head


class _BudgetExhausted(Exception):
    pass


def discover_modulated_curve(TX, ty, CX, cy, *, budget=512, max_basis=24,
                             max_features=3, max_terms=3, max_complexity=30,
                             families=("exp", "reciprocal"), eligible_columns=None,
                             complexity_spec=None):
    """Fit one scalar shape using training rows; select its terms on C rows."""
    report = dict(status="skipped", solve_budget=budget, small_projection_solves=0,
        failed_projection_attempts=0, optimizer_calls=0, validation_target_access=False,
        physical_work_complete=False, accounting="dense_parameter_projections; sparse_selection_counted_separately",
        basis_mode="conditionally_selected_single_curve_modulator", supported_nodes=0,
        linear_rhs_targets=0, analytic_modulator_scores=0,
        separate_sparse_head_solves=0, failed_sparse_heads=0)
    for name,value in (("budget",budget),("max_basis",max_basis),
                       ("max_features",max_features),("max_terms",max_terms),
                       ("max_complexity",max_complexity)):
        if not isinstance(value,int) or isinstance(value,bool):
            raise TypeError(f"{name} must be an integer")
        if value < (0 if name == "budget" else 1):
            raise ValueError(f"{name} is out of range")
    families = tuple(dict.fromkeys(families))
    if any(f not in {"exp","reciprocal","log_abs"} for f in families):
        raise ValueError("unsupported curve family")
    TX, CX, ty, cy = map(lambda x:np.asarray(x, dtype=float), (TX,CX,ty,cy))
    if TX.ndim != 2 or CX.ndim != 2 or not TX.shape[1] or not len(TX) or not len(CX) or CX.shape[1] != TX.shape[1] or ty.shape != (len(TX),) or cy.shape != (len(CX),):
        raise ValueError("incompatible projection input shapes")
    n = TX.shape[1]
    basis_count = n*(n-1)//2+n+1
    # Check the quadratic bound before allocating any pair list or matrices.
    if budget < 3 or basis_count > max_basis or len(TX) <= n+basis_count+2:
        return [], dict(report, reason="disabled_or_insufficient_basis_budget_or_rows")
    if not all(np.isfinite(x).all() for x in (TX,CX,ty,cy)):
        return [], dict(report, reason="nonfinite_input")
    if np.ptp(ty) == 0:
        return [], dict(report, reason="constant_target")
    with np.errstate(all="ignore"):
        center, scale = np.mean(TX,axis=0), np.std(TX,axis=0)
        ym, ys = float(np.mean(ty)), float(np.std(ty))
    if not np.isfinite([*center,*scale,ym,ys]).all() or ys <= 0:
        return [],dict(report,reason="unstable_standardization")
    columns = list(range(n)) if eligible_columns is None else list(dict.fromkeys(eligible_columns))
    if any(not isinstance(i,(int,np.integer)) or isinstance(i,(bool,np.bool_)) or not 0 <= i < n for i in columns):
        raise ValueError("eligible_columns must contain valid input indices")
    columns = [int(i) for i in columns if scale[i] > 1e-12]
    if not columns or not families:
        return [],dict(report,reason="no_eligible_curve_columns_or_families")
    costs = complexity_spec or FeatureComplexitySpec.from_user(n)
    if len(costs.variable_complexities) != n:
        raise ValueError("complexity specification does not match inputs")
    if any(v < 0 for v in (*costs.variable_complexities,costs.constant_complexity,
                            *(v for _,v in costs.operator_complexities))):
        return [],dict(report,reason="negative_complexity_unsupported")
    pairs = [(i,j) for i in range(n) for j in range(i+1,n)]
    scale = np.where(scale > 1e-12,scale,1.)
    T,C = (TX-center)/scale,(CX-center)/scale
    yt,yc = (ty-ym)/ys,(cy-ym)/ys
    lower,upper = np.minimum(T.min(0),C.min(0)),np.maximum(T.max(0),C.max(0))
    pair_T = [TX[:,i]*TX[:,j] for i,j in pairs]
    pair_C = [CX[:,i]*CX[:,j] for i,j in pairs]

    def curve(spec,parameter,values):
        family,col,side = spec
        if family == "exp":
            return np.exp(parameter*values[:,col])
        boundary = lower[col] if side < 0 else upper[col]
        argument = values[:,col]-(boundary+side*np.exp(parameter))
        return np.log(np.abs(argument)) if family == "log_abs" else 1./argument

    def solve(spec=None, parameter=None, raw_only=False, include_pairs=True):
        if report["small_projection_solves"] >= budget:
            raise _BudgetExhausted
        report["small_projection_solves"] += 1
        try:
            with np.errstate(all="ignore"):
                A,B = (T,C) if raw_only or not include_pairs else (np.column_stack([T,*pair_T]),np.column_stack([C,*pair_C]))
                if spec is not None:
                    a,b = curve(spec,parameter,T),curve(spec,parameter,C)
                    A = np.column_stack([A,a])
                    modulation_T = a[:,None]*TX
                    modulation_C = b[:,None]*CX
                    B = np.column_stack([B,b])
                mean,std = A.mean(0),A.std(0)
                std = np.where(std>0,std,1.)
                A = np.column_stack([np.ones(len(T)),(A-mean)/std])
                B = np.column_stack([np.ones(len(C)),(B-mean)/std])
            if not (np.isfinite(A).all() and np.isfinite(B).all()):
                raise FloatingPointError("nonfinite projected basis")
            modulator = None
            gauge_raw, gauge_curve = 0., 0.
            if spec is None:
                beta = np.linalg.lstsq(A,yt,rcond=None)[0]
                train_mse = float(np.mean((A@beta-yt)**2))
                construction_mse = float(np.mean((B@beta-yc)**2))
                report["linear_rhs_targets"] = report.get("linear_rhs_targets",0)+1
            else:
                # One factorization jointly solves the target and all candidate
                # modulation projections. Each alternative adds only one raw
                # modulator, keeping unrelated derivative columns out of its fit.
                m = modulation_T.mean(0)
                z = modulation_T.std(0)
                z = np.where(z>0,z,1.)
                ZT,ZC = (modulation_T-m)/z,(modulation_C-m)/z
                solution = np.linalg.lstsq(A,np.column_stack([yt,ZT]),rcond=None)[0]
                beta,gamma = solution[:,0],solution[:,1:]
                residual = yt-A@beta
                conditional = ZT-A@gamma
                norms2 = np.sum(conditional**2,axis=0)
                valid = np.isfinite(norms2) & (norms2>1e-20)
                delta = np.where(valid,(conditional.T@residual)/np.where(valid,norms2,1.),0.)
                errors = np.mean((residual[:,None]-conditional*delta)**2,axis=0)
                errors[~valid] = np.inf
                train_mse = float(np.mean(residual**2))
                prediction = B@beta
                if np.any(valid) and float(np.min(errors)) < train_mse:
                    modulator = int(np.argmin(errors))
                    train_mse = float(errors[modulator])
                    prediction = prediction+(ZC[:,modulator]-B@gamma[:,modulator])*delta[modulator]
                construction_mse = float(np.mean((prediction-yc)**2))
                report["linear_rhs_targets"] = report.get("linear_rhs_targets",0)+n+1
                report["analytic_modulator_scores"] = report.get("analytic_modulator_scores",0)+n
                if spec[0] == "log_abs" and modulator is not None:
                    adjusted_beta = beta - gamma[:, modulator]*delta[modulator]
                    gauge_raw = float(adjusted_beta[1 + modulator] / (std[modulator]*scale[modulator]))
                    gauge_curve = float(delta[modulator] / z[modulator])

            if not np.isfinite([train_mse,construction_mse]).all():
                raise FloatingPointError("nonfinite projected errors")
            alternatives = []
            if spec is not None and spec[0] == "reciprocal":
                # Reuse existing conditional projections; no extra dense solve.
                for j in np.argsort(errors, kind="stable"):
                    if len(alternatives) >= 2:
                        break
                    j = int(j)
                    if j == modulator or not valid[j] or not np.isfinite(errors[j]):
                        continue
                    alternative_prediction = B@beta+(ZC[:,j]-B@gamma[:,j])*delta[j]
                    alternative_error = float(np.mean((alternative_prediction-yc)**2))
                    if np.isfinite(alternative_error):
                        alternatives.append(dict(modulator=j,train_mse=float(errors[j]),
                            construction_mse=alternative_error))
            report["conditional_alternative_prediction_vectors"] = report.get("conditional_alternative_prediction_vectors", 0)+len(alternatives)
            return dict(spec=spec, parameter=parameter, train_mse=train_mse,
                construction_mse=construction_mse, include_pairs=include_pairs,modulator=modulator,
                gauge_raw=gauge_raw, gauge_curve=gauge_curve,modulator_alternatives=alternatives)
        except (np.linalg.LinAlgError,FloatingPointError,ValueError):
            report["failed_projection_attempts"] += 1
            return dict(spec=spec,parameter=parameter,train_mse=float("inf"),
                        construction_mse=float("inf"),include_pairs=include_pairs,
                        modulator=None)

    raw = solve(raw_only=True)
    if not np.isfinite(raw["train_mse"]):
        return [],dict(report,reason="numerical_projection_unavailable")
    if raw["train_mse"] <= 1e-24 and raw["construction_mse"] <= 1e-24:
        return [],dict(report,reason="raw_affine_already_precise")
    fits = [solve(include_pairs=False),solve(include_pairs=True)]
    coarse = []
    try:
        for include_pairs in (False,True):
            for family in families:
                grid = np.r_[-np.geomspace(8.,.125,9),np.geomspace(.125,8.,9)] if family == "exp" else np.linspace(math.log(.02),math.log(16.),9)
                for col in columns:
                    for side in ((0,) if family == "exp" else (-1,1)):
                        records = [solve((family,col,side),float(p),include_pairs=include_pairs) for p in grid]
                        i = min(range(len(records)),key=lambda i:records[i]["train_mse"])
                        item = records[i]
                        item["bounds"] = (float(grid[max(0,i-1)]),float(grid[min(len(grid)-1,i+1)]))
                        coarse.append(item)
                        fits.extend(records)
        finalists = []
        for include_pairs in (False,True):
            for family in families:
                group = [f for f in coarse if f["include_pairs"] == include_pairs and f["spec"][0] == family]
                if group:
                    finalists.append(min(group,key=lambda f:f["train_mse"]))
        for i,item in enumerate(finalists):
            lo,hi = item["bounds"]
            limit = min(64,(budget-report["small_projection_solves"])//(len(finalists)-i))
            if lo >= hi or limit < 1:
                continue
            report["optimizer_calls"] += 1
            def objective(parameter):
                f = solve(item["spec"],float(parameter),include_pairs=item["include_pairs"])
                fits.append(f)
                return f["train_mse"]
            minimize_scalar(objective,bounds=(lo,hi),method="bounded",
                options=dict(maxiter=limit,xatol=1e-13))
    except _BudgetExhausted:
        report["budget_exhausted"] = True
    candidates = list(fits[:2])
    for include_pairs in (False,True):
        for family in families:
            group = [f for f in fits if f["spec"] is not None and f["include_pairs"] == include_pairs and f["spec"][0] == family]
            if group:
                candidates.append(min(group,key=lambda f:f["train_mse"]))
    # Preserve each original candidate and at most two train-ranked alternatives.
    expanded = []
    for fit in candidates:
        expanded.append(fit)
        for alternative in fit.get("modulator_alternatives", ()):
            expanded.append(dict(fit, **alternative))
    report["base_sparse_structures"] = len(candidates)
    report["additional_modulator_structures"] = len(expanded)-len(candidates)
    candidates = expanded
    choices = []
    sparse_solves = 0
    for fit in candidates:
        if not np.isfinite([fit["train_mse"],fit["construction_mse"]]).all():
            continue
        nodes = [FeatureNode("mul",(FeatureNode.variable(i),FeatureNode.variable(j))) for i,j in pairs] if fit["include_pairs"] else []
        shape = None
        if fit["spec"] is not None:
            family,col,side = fit["spec"]
            if family == "exp":
                slope,intercept = fit["parameter"]/scale[col],-fit["parameter"]*center[col]/scale[col]
            else:
                shift = (lower[col] if side < 0 else upper[col])+side*np.exp(fit["parameter"])
                slope,intercept = 1./scale[col],-center[col]/scale[col]-shift
            applied_gauge = 0.
            if family == "log_abs":
                report["log_gauge_attempts"] = report.get("log_gauge_attempts", 0) + 1
                changed = aligned_scale(float(slope), float(intercept), fit.get("gauge_raw", 0.), fit.get("gauge_curve", 0.))
                if changed is not None:
                    with np.errstate(all="ignore"):
                        old_values = [np.log(np.abs(slope*V[:, col] + intercept)) for V in (TX, CX)]
                        new_values = [np.log(np.abs(changed["slope"]*V[:, col] + changed["intercept"])) for V in (TX, CX)]
                    report["log_gauge_identity_elements"] = report.get("log_gauge_identity_elements", 0) + len(TX) + len(CX)
                    if all(np.isfinite(v).all() for v in [*old_values, *new_values]) and all(
                        np.allclose(b, a + changed["shift"], rtol=2e-12, atol=2e-13)
                        for a, b in zip(old_values, new_values)):
                        slope, intercept = changed["slope"], changed["intercept"]
                        applied_gauge = changed["shift"]
                        report["log_gauge_alignments"] = report.get("log_gauge_alignments", 0) + 1
            argument = FeatureNode("add",(FeatureNode("mul",(FeatureNode.constant(float(slope)),FeatureNode.variable(col))),FeatureNode.constant(float(intercept))))
            atom = FeatureNode(family,(argument,))
            nodes.append(atom)
            if fit["modulator"] is not None:
                nodes.append(FeatureNode("mul",(FeatureNode.variable(fit["modulator"]),atom)))
            shape = dict(family=family,column=col,slope=float(slope),intercept=float(intercept),modulator=fit["modulator"])
            if family == "log_abs":
                shape["log_gauge_shift"] = applied_gauge
        try:
            with np.errstate(all="ignore"):
                A = np.column_stack([TX,*[node.evaluate(TX) for node in nodes]])
                B = np.column_stack([CX,*[node.evaluate(CX) for node in nodes]])
            groups = None
            if shape is not None and shape["modulator"] is not None and max_features >= 2:
                core = (n+len(nodes)-2, n+len(nodes)-1)
                groups = (core,)
                if max_features >= 3:
                    groups += tuple(core+(n+i,) for i in range(min(len(nodes)-2, 31)))
            head = sparse_head(A,ty,B,cy,preferred_groups=groups,
                complexities=[costs.variable_cost(i) for i in range(n)]+[node.ast_complexity(costs) for node in nodes],
                max_terms=max_terms,max_complexity=max_complexity,
                constant_cost=costs.constant_complexity,
                mul_cost=costs.operator_cost("mul"),add_cost=costs.operator_cost("add"))
        except (ValueError,FloatingPointError,np.linalg.LinAlgError):
            report["failed_sparse_heads"] += 1
            continue
        sparse_solves += head["linear_solve_calls"]
        _add_preferred_group_work(report, head)
        if head["selected"] is not None:
            selected = head["selected"]
            proposed = [nodes[i-n] for i in selected["indices"] if i>=n][:max_features]
            choices.append((selected["construction_scaled_mse"],selected["complexity"],proposed,fit,shape))
    if not choices:
        return [],dict(report,reason="no_sparse_projection",separate_sparse_head_solves=sparse_solves)
    selected_sparse_error,_,proposed,best,shape = min(choices,key=lambda item:item[:2])
    if shape is not None:
        report["selected_shape"] = shape
    report.update(status="completed", raw_pairs=len(pairs), projected_basis_limit=max_basis,
        chosen_pair_background=best["include_pairs"], sparse_structures_scored=len(candidates),
        final_train_mse=best["train_mse"], final_construction_mse=best["construction_mse"],
        selected_sparse_construction_scaled_mse=float(selected_sparse_error),
        separate_sparse_head_solves=sparse_solves, retained_nodes=len(proposed))
    return proposed,report



def aligned_scale(slope, intercept, raw_modulator_coefficient, log_modulator_coefficient):
    values = (slope, intercept, raw_modulator_coefficient, log_modulator_coefficient)
    if not all((math.isfinite(v) for v in values)) or log_modulator_coefficient == 0:
        return None
    shift = raw_modulator_coefficient / log_modulator_coefficient
    try:
        factor = math.exp(shift)
    except OverflowError:
        return None
    new_slope, new_intercept = (slope * factor, intercept * factor)
    if not math.isfinite(factor) or factor <= 0 or (not all((math.isfinite(v) for v in (new_slope, new_intercept)))) or (new_slope == 0):
        return None
    return dict(shift=shift, factor=factor, slope=new_slope, intercept=new_intercept)
