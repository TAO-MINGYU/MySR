"""Extend sparse native guesses with a fitted multivariate nonlinear residual."""

import ast
from fractions import Fraction
from functools import reduce
from math import gcd, lcm

import numpy as np
from scipy.optimize import least_squares

from .profile_seed_guesses import _UNARY
from .profile_sparse_guesses import (
    _catalog, _forward, _inverse, _join, _limits, _linear, plan_profile_sparse_guesses,
)


def _rounded(value, tolerance=2e-8):
    nearby = float(Fraction(float(value)).limit_denominator(128))
    return nearby if abs(value-nearby) <= tolerance * max(1., abs(value)) else float(value)


def _calc(text, x, names):
    # Only internally generated expressions enter this evaluator.
    return eval(text, {"__builtins__": {}}, {**_UNARY, **dict(zip(names, x.T))})


def _integer_ratio(text):
    """Convert a single additive numerator/denominator to proportional integers."""
    root = ast.parse(text, mode="eval")
    divs = [n for n in ast.walk(root) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div)]
    if len(divs) != 1:
        return None
    div = divs[0]
    def collect(n):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return collect(n.left) + collect(n.right)
        weight, remainder = 1., n
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            try:
                weight, remainder = float(ast.literal_eval(n.left)), n.right
            except (TypeError, ValueError):
                pass
        else:
            try:
                weight, remainder = float(ast.literal_eval(n)), None
            except (TypeError, ValueError):
                pass
        return [(weight, ast.unparse(remainder) if remainder is not None else None)]
    numerator, denominator = collect(div.left), collect(div.right)
    terms = numerator + denominator
    rationals = [Fraction(v).limit_denominator(256) for v,_ in terms]
    if not all(abs(float(r)-v) < 1e-9*max(1., abs(v)) for r,(v,_) in zip(rationals,terms)):
        return None
    factor = lcm(*(r.denominator for r in rationals))
    if factor > 100000:
        return None
    coeffs = [int(r*factor) for r in rationals]
    divisor = reduce(gcd, coeffs)
    def side(part, weights):
        pieces = [str(c//divisor) if t is None else
                  (t if c == divisor else f"({c//divisor} * ({t}))")
                  for c, (_,t) in zip(weights,part) if c]
        return ast.parse(_join(pieces, "+") if pieces else "0", mode="eval").body
    div.left = side(numerator, coeffs[:len(numerator)])
    div.right = side(denominator, coeffs[len(numerator):])
    return ast.unparse(root)


def _center_columns(cols, rows):
    center, scale = cols[rows].mean(axis=0), cols[rows].std(axis=0)
    return (cols-center) / np.where(scale > 1e-12, scale, 1.), center, np.where(scale > 1e-12, scale, 1.)


def _background(poly, y, rows, raw):
    all_cols = np.column_stack([a.values for a in poly])
    z, _, _ = _center_columns(all_cols, rows)
    yz = y[rows] - y[rows].mean()
    chosen = list(raw)
    # Allow a jointly fitted polynomial nuisance so its strong terms need not
    # be approximated by the nonlinear component.
    for _ in range(3):
        base = z[rows][:, chosen]
        resid = yz - base @ np.linalg.lstsq(base, yz, rcond=1e-9)[0]
        corr = abs(z[rows].T @ resid)
        corr[chosen] = -1
        i = int(corr.argmax())
        if corr[i] <= 1e-8 * np.linalg.norm(yz):
            break
        chosen.append(i)
    return chosen


def _projector(block):
    u, singular, _ = np.linalg.svd(block, full_matrices=False)
    rank = np.count_nonzero(singular > singular[0]*1e-9)
    return u[:, :rank]


def _directions(z, y, residual):
    """Coordinate, pair, gradient and residual second-moment discovery directions."""
    width = z.shape[1]
    vectors = [*np.eye(width)]
    for i in range(width):
        for j in range(i+1, width):
            for sign in (-1., 1.):
                v = np.zeros(width)
                v[i], v[j] = 1., sign
                vectors.append(v)
    vectors.append(z.T @ (y-y.mean()))
    for weight in (residual, residual * (y - y.mean())):
        moment = z.T @ (weight[:,None] * z)
        vals, eig = np.linalg.eigh(moment)
        vectors.extend(eig[:, i] for i in np.argsort(-abs(vals))[:2])
    result = []
    for d in vectors:
        norm = np.linalg.norm(d)
        if norm > 1e-12:
            v = d/norm
            if v[np.argmax(abs(v))] < 0:
                v = -v
            result.append(v)
    return np.stack(result)


def _screen(z, target, background, rows, operators):
    Q = _projector(background[rows])
    y = target[rows]
    r = y - Q @ (Q.T @ y)
    energy = r @ r
    if energy < 1e-12 * max(np.sum((y-y.mean())**2), np.finfo(float).tiny):
        return []
    directions = _directions(z[rows], y, r)
    projected = z[rows] @ directions.T
    candidates = []
    for op in operators:
        starts = []
        for scale in (.6, 1.4, 2.8):
            for phase in ((0., .8) if op == "tanh" else (0.,)):
                v = _UNARY[op](np.clip(scale*projected + phase, -40, 40))
                v -= Q @ (Q.T @ v)
                norm = np.sum(v*v, axis=0)
                scores = (r @ v)**2 / np.maximum(norm * energy, 1e-30)
                best = int(np.argmax(scores))
                starts.append((float(scores[best]), scale * directions[best], phase))
        starts.sort(key=lambda s: -s[0])
        if starts[0][0] > .015:
            candidates.append((op, *starts[0]))
    return candidates


def _direction_fit(z, background, target, rows, op, initial, phase):
    """Variable projection with an analytic residual Jacobian for one unary atom."""
    block = background[rows]
    Q = _projector(block)
    y = target[rows]
    scale = y.std()
    if scale <= 0:
        return None
    r = (y-Q @ (Q.T @ y)) / scale
    # exp(k*x+shift) has redundant amplitude and shift; fix the latter to zero.
    inputs = z[rows] if op == "exp" else np.column_stack((z[rows], np.ones(len(rows))))
    theta = initial if op == "exp" else np.r_[initial,phase]
    cached = [None,None,None]

    def calculate(v):
        if cached[0] is not None and np.array_equal(v,cached[0]):
            return
        arg = inputs @ v
        if op == "exp":
            g = np.exp(np.clip(arg,-40,40))
            slope = g * (abs(arg) < 40)
        elif op == "sin":
            g, slope = np.sin(arg), np.cos(arg)
        elif op == "cos":
            g, slope = np.cos(arg), -np.sin(arg)
        else:
            g = np.tanh(arg)
            slope = 1-g*g
        g -= Q @ (Q.T @ g)
        dg = slope[:,None] * inputs
        dg -= Q @ (Q.T @ dg)
        gg = max(g @ g, 1e-24)
        amp = (g @ r) / gg
        derivative = amp*dg + g[:,None]*(((r-2*amp*g) @ dg)/gg)
        cached[:] = [v.copy(), amp*g-r, derivative]
    def fun(v):
        calculate(v)
        return cached[1]
    def jac(v):
        calculate(v)
        return cached[2]
    fit = least_squares(fun, np.clip(theta,-9.9,9.9), jac=jac, bounds=(-10.,10.),
                        max_nfev=55, ftol=1e-10, gtol=1e-10, xtol=1e-10)
    k = fit.x if op == "exp" else fit.x[:-1]
    shift = 0. if op == "exp" else fit.x[-1]
    arg = z @ k + shift
    if op == "exp" and np.max(arg) > 40:
        return None
    g = _UNARY[op](arg)
    D = np.column_stack((block,g[rows]))
    coeffs = np.linalg.lstsq(D,y,rcond=1e-10)[0]
    return k, shift, coeffs, background @ coeffs[:-1] + coeffs[-1]*g


def _render(fit, inner_atoms, outer_atoms, direction_center, direction_scale,
            background_center, background_scale, scale_y, op, link, unary):
    k, shift, w, _ = fit
    k = np.where(abs(k) < 2e-7*max(1.,max(abs(k))), 0., k)
    k = k/direction_scale
    phase = shift - k @ direction_center
    amp = w[-1]
    if not np.any(k):
        return None
    if op == "exp":
        amp *= np.exp(phase)
        phase = 0.
    else:
        if k[np.flatnonzero(k)[0]] < 0:
            k, phase = -k, -phase
            if op in ("sin","tanh"):
                amp = -amp
        if op in ("sin","cos"):
            phase = (phase + np.pi) % (2*np.pi) - np.pi
            if phase > np.pi/2:
                phase, amp = phase-np.pi, -amp
            elif phase < -np.pi/2:
                phase, amp = phase+np.pi, -amp
            if abs(phase) > np.pi/4 and {"sin","cos"} <= unary:
                if op == "sin":
                    op, phase, amp = "cos", phase - np.sign(phase)*np.pi/2, np.sign(phase)*amp
                else:
                    op, phase, amp = "sin", phase - np.sign(phase)*np.pi/2, -np.sign(phase)*amp
    def nonzero_round(v):
        nearest = _rounded(v)
        return nearest if nearest != 0 else float(v)
    if abs(phase) < 2e-7:
        phase = 0.
    inner = _linear(_rounded(phase), [a.text for a in inner_atoms], [nonzero_round(v) for v in k])
    weights = np.where(abs(w[1:-1]) < 2e-7*scale_y, 0., w[1:-1]) / background_scale
    offset = w[0] - weights @ background_center
    if abs(offset) < 2e-7*scale_y:
        offset = 0.
    outer = _linear(nonzero_round(offset), [a.text for a in outer_atoms] + [f"{op}({inner})"],
                    [nonzero_round(v) for v in weights] + [nonzero_round(amp)])
    if link in ("exp","neg_exp","tanh"):
        outer = f"{'exp' if link=='neg_exp' else link}({outer})"
        if link == "neg_exp":
            outer = f"(-1.0 * {outer})"
    return outer


def plan_profile_directional_guesses(X, y, feature_names, *, groups, unary_operators,
                                     binary_operators, grouped, max_guesses=6, maxsize=38, maxdepth=13):
    """Add a jointly fitted unary of a multivariate affine or quadratic direction.

    A polynomial background and the amplitude of the nonlinear term are fitted
    by linear least squares at each nonlinear step. The direction coefficients
    and phase are refined independently on each training fold. Identity, log
    and atanh target coordinates are considered only on their valid domains.
    All reported errors are checked on the original target. Both arms share
    the fitting budget, and only the final role reservations depend on grouping.
    Near-exact existing sparse candidates are preserved (including a checked
    integer-normalized rational variant when it fits the native complexity cap).
    """
    kwargs = dict(groups=groups, unary_operators=unary_operators, binary_operators=binary_operators,
                  grouped=grouped, max_guesses=max_guesses, maxsize=maxsize, maxdepth=maxdepth)
    guesses, base = plan_profile_sparse_guesses(X,y,feature_names,**kwargs)
    unary,binary = set(unary_operators),set(binary_operators)
    report = dict(base, directional_fits=0, directional_supports=0, rational_variants=0)
    if not base["rows_used"] or not unary.intersection(_UNARY):
        return guesses, report
    full_x, full_y = np.asarray(X,dtype=float), np.asarray(y,dtype=float)
    all_names = list(feature_names)
    rows = np.random.default_rng(0).choice(len(full_y), min(len(full_y),512), replace=False)
    # Keep discovery feature ordering identical to the base planner.
    ind = np.linspace(0,len(all_names)-1,min(8,len(all_names)),dtype=int)
    names = [all_names[i] for i in ind]
    x, target = full_x[rows][:,ind],full_y[rows]
    left,right = np.array_split(np.arange(len(target)),2)
    folds = [(left,right),(right,left)]
    norms = [np.mean((target[v]-target[t].mean())**2) for t,v in folds]
    candidates = {r["equation"]:r for r in base["selected"] if isinstance(r,dict)}
    exact = [r for r in candidates.values() if r["cv_relative_mse"] < 1e-12]
    for original in exact:
        if "rational" not in original["family"]:
            continue
        text = _integer_ratio(original["equation"])
        if text is None or text == original["equation"]:
            continue
        size, depth = _limits(text,unary,binary)
        if size > maxsize or depth > maxdepth:
            continue
        with np.errstate(all="ignore"):
            pred = _calc(text, x, names)
            err = max(np.mean((pred[v]-target[v])**2)/n for (_,v),n in zip(folds,norms))
        if np.isfinite(err) and err < 1e-12:
            candidates[text] = dict(original,equation=text,complexity=size,depth=depth,
                                    cv_relative_mse=max(original["cv_relative_mse"],float(err)),
                                    representation="integer_ratio")
            report["rational_variants"] += 1

    if not exact:
        with np.errstate(over="ignore",invalid="ignore",divide="ignore",under="ignore"):
            poly = _catalog(x,names,set())
            raw = [i for i,a in enumerate(poly) if a.degree==1]
            links = ["identity"]
            if "exp" in unary:
                links.extend(["exp","neg_exp"])
            if "tanh" in unary:
                links.append("tanh")
            for link in links:
                latent = _inverse(target,link)
                if latent is None or not raw or not np.isfinite(latent).all():
                    continue
                bidx = _background(poly,latent,left,raw)
                # Jointly project onto low-degree backgrounds: a strong curved
                # component can hide a weak interaction from marginal screening.
                complete = [i for i,a in enumerate(poly) if a.degree <= 2]
                bgidx = list(dict.fromkeys([*complete, *bidx])) if len(complete) < len(left)//3 else bidx
                outer_atoms = [poly[i] for i in bgidx]
                b, bc, bs = _center_columns(np.column_stack([a.values for a in outer_atoms]),left)
                background = np.column_stack((np.ones(len(x)),b))
                # The raw basis handles unrestricted multivariate directions.
                # One extra nominated polynomial term can capture a curved argument.
                directions = [raw]
                if len(bidx)>len(raw):
                    directions.append(raw + [bidx[len(raw)]])
                for didx in directions:
                    inner_atoms = [poly[i] for i in didx]
                    z, dc, ds = _center_columns(np.column_stack([a.values for a in inner_atoms]),left)
                    trials = _screen(z,latent,background,left,sorted(unary.intersection(_UNARY)))
                    for op, _, init, phase in trials:
                        report["directional_supports"] += 1
                        error, text = 0., None
                        for j,(tr,va) in enumerate([*folds,(np.arange(len(x)),None)]):
                            fitted = _direction_fit(z,background,latent,tr,op,init,phase)
                            report["directional_fits"] += 1
                            if fitted is None:
                                break
                            text = _render(fitted,inner_atoms,outer_atoms,dc,ds,bc,bs,
                                           latent[tr].std(),op,link,unary)
                            if not text:
                                break
                            size, depth = _limits(text,unary,binary)
                            if size > maxsize or depth > maxdepth:
                                break
                            if va is None:
                                involved = {n.id for n in ast.walk(ast.parse(text,mode="eval"))
                                            if isinstance(n,ast.Name)}
                                roles = sorted(name for name,g in groups.items() if
                                               set(g.get("features") or ()) & involved or
                                               set(g.get("operators") or ()) & involved)
                                candidate = dict(equation=text,cv_relative_mse=float(error),
                                                 complexity=size,depth=depth,family=f"{link}_directional_{op}",
                                                 roles=roles,refined=True)
                                if text not in candidates or error < candidates[text]["cv_relative_mse"]:
                                    candidates[text] = candidate
                                break
                            pred = _calc(text,x[va],names)
                            loss = np.mean((pred-target[va])**2)/norms[j]
                            if not np.isfinite(loss) or loss > .5:
                                break
                            error = max(error,loss)

    if not candidates:
        return guesses,report
    def rank(r):
        err = r["cv_relative_mse"]
        return (max(err,1e-12),r["complexity"],
                r.get("representation")!="integer_ratio",err,r["equation"])
    ranked = sorted(candidates.values(),key=rank)
    chosen = {ranked[0]["equation"]:ranked[0]}
    if grouped and max_guesses>1:
        reserved = set()
        for r in ranked:
            signature = tuple(r["roles"])
            if signature and signature not in reserved and len(chosen)<max_guesses//2:
                reserved.add(signature)
                chosen.setdefault(r["equation"],r)
    for r in ranked:
        if len(chosen)>=max_guesses:
            break
        chosen.setdefault(r["equation"],r)
    report.update(selected=list(chosen.values()),reason="planned",candidate_count=len(candidates))
    return list(chosen),report
