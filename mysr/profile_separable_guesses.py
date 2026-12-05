"""Signed, input-dependent amplitudes for sparse native profile guesses."""

import ast
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .profile_directional_guesses import (
    _calc, _center_columns, _directions, _projector, _rounded,
    plan_profile_directional_guesses,
)
from .profile_sparse_guesses import _catalog, _limits, _linear, _weighted


def _activation(z, name):
    if name == "sin":
        return np.sin(z), np.cos(z)
    if name == "cos":
        return np.cos(z), -np.sin(z)
    if name == "exp":
        value = np.exp(np.clip(z,-35,35))
        return value, value*(abs(z)<35)
    if name == "tanh":
        value = np.tanh(z)
        return value, 1-value*value
    if name == "gaussian":
        value = np.exp(-np.minimum(z*z, 750))
        return value, -2*z*value
    value = 1/(1+z*z)
    return value, -2*z*value*value


def _wrapped(name,arg):
    if name == "gaussian":
        return f"exp((-1.0 * ({arg} * {arg})))"
    if name == "reciprocal_square":
        return f"(1.0 / (1.0 + ({arg} * {arg})))"
    return f"{name}({arg})"


@dataclass
class _Gate:
    label: str
    values: np.ndarray
    name: str = ""
    argument: str = ""
    inputs: object = None
    scale: float = 1.
    frequency: float = 1.


def _gates(poly, ops):
    gates = [_Gate(a.text,a.values) for a in poly if a.degree <= 2]
    for a in poly:
        if a.degree != 1:
            continue
        scale = a.values.std()
        if scale < 1e-12:
            continue
        inputs = a.values / scale
        for op in ops:
            for freq in (.7, 1.6):
                value, _ = _activation(freq*inputs,op)
                gates.append(_Gate(_wrapped(op,_weighted(freq/scale,a.text)), value, op,
                                   a.text, inputs, scale, freq))
    return gates


def _screen(z, gates, background, y, discovery, ops):
    q = _projector(background[discovery])
    values = y[discovery]
    residual = values - q @ (q.T @ values)
    energy = residual @ residual
    if energy <= 1e-12 * np.sum((values-values.mean())**2):
        return []
    dirs = _directions(z[discovery],values,residual)
    grid = np.vstack([s*dirs for s in (.6, 1.35, 2.65)])
    projection = z[discovery] @ grid.T
    # Scale columns for screening to avoid placing very large exp() values
    # above linear amplitudes just because of their units.
    h = np.column_stack([g.values[discovery] for g in gates])
    h = h / np.maximum(np.linalg.norm(h,axis=0),1e-100)
    candidates = []
    for op in ops:
        best = []
        for phase in ((0., .75) if op in ("tanh","gaussian","reciprocal_square") else (0.,)):
            g,_ = _activation(projection+phase,op)
            g /= np.maximum(np.linalg.norm(g,axis=0),1e-100)
            dot = (residual[:,None]*h).T @ g
            norm2 = (h*h).T @ (g*g)
            scores = dot*dot / np.maximum(energy*norm2,1e-100)
            # Score products on the common grid, then evaluate a few nominees
            # after projecting out the actual fitted background.
            for flat in np.argsort(-scores.ravel(),kind="stable")[:20]:
                j,k = np.unravel_index(flat,scores.shape)
                term = np.column_stack((g[:,k], h[:,j]*g[:,k]))
                term -= q @ (q.T @ term)
                gain = np.linalg.norm(_projector(term).T @ residual)**2 / energy
                best.append((float(gain),int(j),int(k),phase))
        used = set()
        for gain,j,k,phase in sorted(best,key=lambda r:-r[0]):
            # Two distinct amplitude hypotheses per outer operation.
            signature = (gates[j].name,gates[j].argument or gates[j].label)
            if signature in used or gain < .04:
                continue
            candidates.append((gain,op,j,grid[k],phase))
            used.add(signature)
            if len(used)==2:
                break
    return sorted(candidates,key=lambda r:-r[0])[:10]


def _fit(z, background, y, rows, gate, op, initial, phase):
    B = background[rows]
    q = _projector(B)
    scale = y[rows].std()
    yn = (y[rows]-q@(q.T@y[rows]))/scale
    shift = op != "exp"
    inner = np.column_stack((z[rows],np.ones(len(rows)))) if shift else z[rows]
    start = np.r_[initial,phase] if shift else initial.copy()
    p = len(start)
    if gate.name:
        extra = np.column_stack((gate.inputs[rows],np.ones(len(rows)))) if gate.name != "exp" else gate.inputs[rows,None]
        start = np.r_[start,gate.frequency,np.zeros(extra.shape[1]-1)]
    cache = [None,None,None]

    def evaluate(params):
        if cache[0] is not None and np.array_equal(params,cache[0]):
            return
        g,slope = _activation(inner@params[:p],op)
        dg = slope[:,None]*inner
        if gate.name:
            h,slope_h = _activation(extra@params[p:],gate.name)
            dh = slope_h[:,None]*extra
        else:
            h,dh = gate.values[rows],None
        W = np.column_stack((g,g*h))
        W -= q@(q.T@W)
        inv = np.linalg.pinv(W,rcond=1e-9)
        w = inv@yn
        err = W@w-yn
        # The derivative for the fitted amplitudes is obtained from their
        # normal equations; no finite differencing of the linear solve.
        force = dg*(w[0]+w[1]*h)[:,None]
        correction = np.stack((err@dg,(err*h)@dg))
        if dh is not None:
            force = np.column_stack((force,w[1]*g[:,None]*dh))
            correction = np.column_stack((correction,np.stack((
                np.zeros(dh.shape[1]),(err*g)@dh))))
        force -= q@(q.T@force)
        derivative = force-W@(inv@force)-inv.T@correction
        cache[:] = [params.copy(),err,derivative]
    def fn(v):
        evaluate(v)
        return cache[1]
    def jac(v):
        evaluate(v)
        return cache[2]
    fit = least_squares(fn,np.clip(start,-9.9,9.9),jac=jac,bounds=(-10.,10.),
                        max_nfev=65,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    v = fit.x
    g,_ = _activation(inner@v[:p],op)
    h = _activation(extra@v[p:],gate.name)[0] if gate.name else gate.values[rows]
    D = np.column_stack((B,g,g*h))
    w = np.linalg.lstsq(D,y[rows],rcond=1e-10)[0]
    return v[:z.shape[1]], v[z.shape[1]] if shift else 0., v[p:], w


def _parameter(v):
    out = _rounded(v)
    return float(v) if out == 0 and v != 0 else out


def _argument(k, shift, center, scale, names):
    k = np.where(abs(k)<1e-6*max(1.,max(abs(k))),0.,k)/scale
    if not k.any():
        return None
    off = shift-k@center
    if abs(off)<1e-6:
        off=0.
    return _linear(_parameter(off),names,[_parameter(v) for v in k])


def _render(fit, op, gate, dc, ds, inner_names, bc, bs, background_names, y_scale):
    k,shift,v,w = fit
    arg = _argument(k,shift,dc,ds,inner_names)
    if arg is None:
        return None
    g = _wrapped(op,arg)
    if gate.name:
        a = _argument(v[:1], v[1] if len(v)>1 else 0., np.array([0.]),
                      np.array([gate.scale]), [gate.argument])
        if a is None:
            return None
        h = _wrapped(gate.name,a)
    else:
        h = gate.label
    # Ignore contributions at numerical precision in standardized background
    # coordinates. Re-evaluate the emitted text on each validation fold.
    coeff = np.where(abs(w[1:-2]) < 1e-6*y_scale,0.,w[1:-2])/bs
    offset = w[0]-coeff@bc
    if abs(offset)<1e-6*y_scale:
        offset=0.
    a,b = w[-2:]
    if abs(a)<1e-6*y_scale:
        a=0.
    if abs(b)*gate.values.std()<1e-7*y_scale:
        return None
    envelope = _linear(_parameter(a),[h],[_parameter(b)])
    product = f"({envelope} * {g})"
    return _linear(_parameter(offset),background_names+[product],[_parameter(v) for v in coeff]+[1.])


def plan_profile_separable_guesses(X,y,feature_names,*,groups,unary_operators,
                                   binary_operators,grouped,max_guesses=6,maxsize=38,maxdepth=13):
    """Nominate B(x)+(a+b*h(x))*g(k·x+phase) and retain strong earlier guesses.

    B is a training-fitted low-order polynomial. A raw variable, low-order
    product or simple unary envelope provides h. Unary functions use configured
    operators; Gaussian and soft reciprocal atoms expand to ordinary arithmetic.
    Data-dependent parameters are fitted independently on each training fold.
    The same private training-data budget and candidate grammar apply to both
    group modes. All final guesses are ordinary native expression strings.
    """
    args = dict(groups=groups,unary_operators=unary_operators,binary_operators=binary_operators,
                grouped=grouped,max_guesses=max_guesses,maxsize=maxsize,maxdepth=maxdepth)
    guesses,base = plan_profile_directional_guesses(X,y,feature_names,**args)
    report = dict(base,separable_supports=0,separable_fits=0)
    candidates = {r["equation"]:r for r in base["selected"] if isinstance(r,dict)}
    if (not base["rows_used"] or any(r["cv_relative_mse"]<1e-12 for r in candidates.values())):
        return guesses,report
    unary,binary = set(unary_operators),set(binary_operators)
    ops = sorted(unary & {"sin","cos","exp","tanh"})
    if "exp" in unary:
        ops.append("gaussian")
    if "/" in binary:
        ops.append("reciprocal_square")
    if not ops:
        return guesses, report
    data, target = np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    rows = np.random.default_rng(0).choice(len(target),min(len(target),512),replace=False)
    ind = np.linspace(0,len(feature_names)-1,min(8,len(feature_names)),dtype=int)
    names = [feature_names[i] for i in ind]
    x,target = data[rows][:,ind],target[rows]
    left,right = np.array_split(np.arange(len(x)),2)
    folds = [(left,right),(right,left)]
    norms = [np.mean((target[v]-target[t].mean())**2) for t,v in folds]
    with np.errstate(all="ignore"):
        poly = _catalog(x,names,set())
        inner_atoms = [a for a in poly if a.degree==1]
        outer_atoms = [a for a in poly if a.degree<=2]
        if not inner_atoms or len(outer_atoms)>len(left)//3:
            outer_atoms = inner_atoms
        if not inner_atoms:
            return guesses,report
        z,dc,ds = _center_columns(np.column_stack([a.values for a in inner_atoms]),left)
        bg,bc,bs = _center_columns(np.column_stack([a.values for a in outer_atoms]),left)
        B = np.column_stack((np.ones(len(x)),bg))
        gates = _gates(poly,ops)
        trials = _screen(z,gates,B,target,left,ops)
        report["separable_supports"] = len(trials)
        for _,op,j,init,phase in trials:
            gate = gates[j]
            err=0.
            for k,(tr,va) in enumerate([*folds,(np.arange(len(x)),None)]):
                fit = _fit(z,B,target,tr,gate,op,init,phase)
                report["separable_fits"] += 1
                text = _render(fit,op,gate,dc,ds,[a.text for a in inner_atoms],
                               bc,bs,[a.text for a in outer_atoms],target[tr].std())
                if text is None:
                    break
                size,depth = _limits(text,unary,binary)
                if size>maxsize or depth>maxdepth:
                    break
                if va is None:
                    involved={n.id for n in ast.walk(ast.parse(text,mode="eval")) if isinstance(n,ast.Name)}
                    roles=sorted(name for name,g in groups.items() if
                                 set(g.get("features") or ()) & involved or set(g.get("operators") or ()) & involved)
                    candidates[text]=dict(equation=text,cv_relative_mse=float(err),complexity=size,
                                          depth=depth,family=f"separable_{op}",roles=roles,refined=True)
                    break
                pred=_calc(text,x[va],names)
                loss=np.mean((pred-target[va])**2)/norms[k]
                if not np.isfinite(loss) or loss>.5:
                    break
                err=max(err,loss)
    if not candidates:
        return guesses,report
    def rank(r):
        return max(r["cv_relative_mse"],1e-12),r["complexity"],r["cv_relative_mse"],r["equation"]
    ranked=sorted(candidates.values(),key=rank)
    chosen={ranked[0]["equation"]:ranked[0]}
    if grouped:
        seen=set()
        for r in ranked:
            roles=tuple(r["roles"])
            if roles and roles not in seen and len(chosen)<max_guesses//2:
                chosen.setdefault(r["equation"],r)
                seen.add(roles)
    for r in ranked:
        if len(chosen)>=max_guesses:
            break
        chosen.setdefault(r["equation"],r)
    report.update(reason="planned",selected=list(chosen.values()))
    return list(chosen),report
