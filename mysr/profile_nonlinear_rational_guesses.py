"""Variable-projection native guesses containing a nonlinear term and a denominator."""

import ast

import numpy as np
from scipy.optimize import least_squares

from .profile_directional_guesses import _calc, _center_columns, _integer_ratio, _projector, _rounded
from .profile_sparse_guesses import _catalog, _limits, _linear, _weighted
from .profile_two_component_guesses import (
    _canonical_term, _nominate, _take, _value, plan_profile_two_component_guesses,
)


def _solve(z, target, rows, pidx, qidx, proposal, gate=None):
    """For each direction solve P + g*(a+b*q) - target*Q = target."""
    t = target[rows]
    base = np.column_stack((np.ones(len(rows)),z[rows][:,pidx],-t[:,None]*z[rows][:,qidx]))
    U = _projector(base)
    r = t-U@(U.T@t)
    residual_scale = np.sqrt(np.mean(r*r))
    if residual_scale <= 1e-13 * t.std():
        return None
    r /= residual_scale
    direction = z[rows][:,proposal.columns]
    initial = proposal.direction
    if proposal.op != "exp":
        direction = np.column_stack((direction,np.ones(len(rows))))
        initial = np.r_[initial,proposal.phase]
    H = np.ones((len(rows),1)) if gate is None else np.column_stack((np.ones(len(rows)),z[rows,gate]))
    cache=[None,None,None]
    def evaluate(v):
        if cache[0] is not None and np.array_equal(v,cache[0]):
            return
        values,slope=_value(direction@v,proposal.op)
        W=values[:,None]*H
        W-=U@(U.T@W)
        inv=np.linalg.pinv(W,rcond=1e-10)
        weights=inv@r
        err=W@weights-r
        dg=slope[:,None]*direction
        force=dg*(H@weights)[:,None]
        force-=U@(U.T@force)
        jac=force-W@(inv@force)-inv.T@((err[:,None]*H).T@dg)
        cache[:]=[v.copy(),err,jac]
    def fn(v):
        evaluate(v)
        return cache[1]
    def jac(v):
        evaluate(v)
        return cache[2]
    opt=least_squares(fn,np.clip(initial,-11.9,11.9),jac=jac,bounds=(-12.,12.),
                      max_nfev=65,ftol=1e-11,xtol=1e-11,gtol=1e-11)
    g,_=_value(direction@opt.x,proposal.op)
    all_terms=np.column_stack((base,g[:,None]*H))
    coeff=np.linalg.lstsq(all_terms,t,rcond=1e-11)[0]
    return opt.x,coeff


def _simple(v):
    nearest=_rounded(v)
    return nearest if nearest or not v else float(v)


def _expression(solution, proposal, atoms, center, scale, pidx, qidx, gate, unary,
                target_scale, reciprocal):
    v,w=solution
    p_end=1+len(pidx)
    q_end=p_end+len(qidx)
    # Fitted polynomial coordinates are standardized; remove only tiny
    # contributions before restoring the original coordinate system.
    pw=w[1:p_end].copy()
    pw[abs(pw)<2e-7*target_scale]=0
    pw/=scale[pidx]
    qw=w[p_end:q_end].copy()
    qw[abs(qw)<2e-7]=0
    qw/=scale[qidx]
    p0=w[0]-pw@center[pidx]
    q0=1.-qw@center[qidx]
    if not qw.any() and not reciprocal:
        return None
    if abs(p0)<2e-7*target_scale:
        p0=0.
    if abs(q0)<2e-7:
        q0=0.
    canon=_canonical_term(proposal.op,v,proposal.columns,atoms,center,scale,1.,unary)
    if canon is None:
        return None
    g,gscale=canon
    amp=w[q_end]*gscale
    bw=0.
    if gate is not None:
        bw=w[q_end+1]*gscale/scale[gate]
        amp-=bw*center[gate]
        if abs(bw)*scale[gate]<2e-7*target_scale:
            bw=0.
    normal=q0 if abs(q0)>1e-5 else np.max(abs(qw))
    if not np.isfinite(normal) or normal==0:
        return None
    q0,p0,amp,bw=q0/normal,p0/normal,amp/normal,bw/normal
    pw,qw=pw/normal,qw/normal
    denom=_linear(_simple(q0),[atoms[i].text for i in qidx],[_simple(v) for v in qw])
    polys=[atoms[i].text for i in pidx]
    coeffs=[_simple(v) for v in pw]
    # If the affine amplitude is proportional to the entire denominator,
    # move this nonlinear term outside the division to preserve its short form.
    outside=None
    if gate is not None and q0!=0 and amp!=0:
        mult=np.zeros(len(qidx))
        mult[qidx.index(gate)]=bw
        if np.allclose(mult,amp/q0*qw,rtol=1e-6,atol=2e-7*max(abs(amp),1.e-12)):
            outside=_weighted(_simple(amp/q0),g)
    if outside is None:
        if bw!=0:
            nonlinear=f"({_linear(_simple(amp),[atoms[gate].text],[_simple(bw)])} * {g})"
            polys.append(nonlinear)
            coeffs.append(1.)
        elif amp!=0:
            polys.append(g)
            coeffs.append(_simple(amp))
        else:
            return None
    numer=_linear(_simple(p0),polys,coeffs)
    if reciprocal and outside is None:
        return f"({denom} / {numer})"
    quotient=f"({numer} / {denom})"
    if outside is not None:
        quotient=f"({quotient} + {outside})"
    return f"(1.0 / {quotient})" if reciprocal else quotient


def _denominator_sets(z,t,left,pidx,raw,quadratics):
    p=np.column_stack((np.ones(len(left)),z[left][:,pidx]))
    q=_projector(p)
    r=t[left]-q@(q.T@t[left])
    # Choose one small denominator independently of the wider linear and
    # quadratic denominator fits. Broad fits can develop algebraic redundancies.
    basis=t[left,None]*z[left][:,quadratics]
    basis-=q@(q.T@basis)
    corr=abs(r@basis)/np.maximum(np.linalg.norm(basis,axis=0),1e-100)
    top=int(np.argmax(corr))
    sets=[[quadratics[top]],raw,quadratics]
    result=[]
    for cols in sets:
        if cols and cols not in result:
            result.append(cols)
    return result


def plan_profile_nonlinear_rational_guesses(X,y,feature_names,*,groups,unary_operators,
                                            binary_operators,grouped,max_guesses=6,
                                            maxsize=38,maxdepth=13):
    """Add a training-fitted nonlinear numerator to a low-order rational model.

    For each eligible direction, estimate polynomial numerator, amplitude and
    denominator by linear projection of the training target. A single factor
    q*g allows a separate additive nonlinear term when its amplitude cancels
    the denominator. The same solve in inverse response coordinates can place
    the nonlinear component in the denominator. Held-out predictions use only
    the features, the folded fitted parameters and the original target units.
    """
    args=dict(groups=groups,unary_operators=unary_operators,binary_operators=binary_operators,
              grouped=grouped,max_guesses=max_guesses,maxsize=maxsize,maxdepth=maxdepth)
    guesses,base=plan_profile_two_component_guesses(X,y,feature_names,**args)
    report=dict(base,nonlinear_ratio_supports=0,nonlinear_ratio_fits=0)
    old={r["equation"]:r for r in base["selected"] if isinstance(r,dict)}
    unary,binary=set(unary_operators),set(binary_operators)
    ops=sorted(unary & {"sin","cos","exp","tanh"})
    if (not base["rows_used"] or "/" not in binary or not ops or
            any(r["cv_relative_mse"]<1e-12 for r in old.values())):
        return guesses,report
    candidates=dict(old)
    data,truth=np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    rows=np.random.default_rng(0).choice(len(truth),min(len(truth),512),replace=False)
    ids=np.linspace(0,len(feature_names)-1,min(8,len(feature_names)),dtype=int)
    names=[feature_names[i] for i in ids]
    x,y=data[rows][:,ids],truth[rows]
    left,right=np.array_split(np.arange(len(x)),2)
    folds=[(left,right),(right,left)]
    norms=[np.mean((y[v]-y[t].mean())**2) for t,v in folds]
    with np.errstate(all="ignore"):
        atoms=_catalog(x,names,set())
        raw=[i for i,a in enumerate(atoms) if a.degree==1]
        quad=[i for i,a in enumerate(atoms) if a.degree<=2]
        if not raw:
            return guesses,report
        z,center,scale=_center_columns(np.column_stack([a.values for a in atoms]),left)
        if 2*len(quad)+4>len(left)*.75:
            quad=raw
        contexts={tuple(raw),*((i,) for i in quad)}
        for group in groups.values():
            cols=tuple(i for i in raw if atoms[i].text in (group.get("features") or ()))
            if cols:
                contexts.add(cols)
        contexts=sorted(contexts,key=lambda s:(len(s),s))
        targets=[(False,y)]
        if np.min(abs(y))>1e-4*max(y.std(),np.finfo(float).tiny):
            targets.append((True,1/y))
        for reciprocal,target in targets:
            pidx=quad
            for qidx in _denominator_sets(z,target,left,pidx,raw,quad):
                h=np.column_stack((np.ones(len(left)),z[left][:,pidx],-target[left,None]*z[left][:,qidx]))
                projector=_projector(h)
                starts=_nominate(z,target,left,contexts,atoms,groups,projector,ops)
                for p in _take(starts,4,grouped):
                    phase=p.phase if p.op!="exp" else 0.
                    g=_value(z[left][:,p.columns]@p.direction+phase,p.op)[0]
                    q=_projector(np.column_stack((h,g)))
                    residual=target[left]-q@(q.T@target[left])
                    interactions=z[left][:,qidx]*g[:,None]
                    interactions-=q@(q.T@interactions)
                    gain=abs(residual@interactions)/np.maximum(np.linalg.norm(interactions,axis=0),1e-100)
                    gates=[None]
                    if gain.max()>.05*max(np.linalg.norm(residual),1e-12):
                        gates.append(qidx[int(gain.argmax())])
                    for gate in gates:
                        report["nonlinear_ratio_supports"]+=1
                        error=0.
                        for k,(tr,va) in enumerate([*folds,(np.arange(len(x)),None)]):
                            sol=_solve(z,target,tr,pidx,qidx,p,gate)
                            report["nonlinear_ratio_fits"]+=1
                            if sol is None:
                                break
                            valid_rows=slice(None) if va is None else va
                            q_start=1+len(pidx)
                            denominator=1+z[valid_rows][:,qidx]@sol[1][q_start:q_start+len(qidx)]
                            if (not np.isfinite(denominator).all() or
                                    np.min(abs(denominator))<1e-9*max(np.max(abs(denominator)),1.)):
                                break
                            if reciprocal:
                                v,w=sol
                                arg=z[valid_rows][:,p.columns]@v[:len(p.columns)]
                                if p.op!="exp":
                                    arg+=v[-1]
                                g=_value(arg,p.op)[0]
                                amp=w[q_start+len(qidx)]
                                if gate is not None:
                                    amp=amp+w[-1]*z[valid_rows,gate]
                                num=w[0]+z[valid_rows][:,pidx]@w[1:q_start]+amp*g
                                if (not np.isfinite(num).all() or
                                        np.min(abs(num))<1e-9*max(np.max(abs(num)),1e-100)):
                                    break
                            text=_expression(sol,p,atoms,center,scale,pidx,qidx,gate,unary,
                                             target[tr].std(),reciprocal)
                            if not text:
                                break
                            size,depth=_limits(text,unary,binary)
                            if size>maxsize or depth>maxdepth:
                                break
                            if va is not None:
                                pred=_calc(text,x[va],names)
                                loss=np.mean((pred-y[va])**2)/norms[k]
                                if not np.isfinite(loss) or loss>.5:
                                    break
                                error=max(error,loss)
                                continue
                            pred=_calc(text,x,names)
                            if not np.isfinite(pred).all():
                                break
                            if error<1e-12:
                                variant=_integer_ratio(text)
                                if variant is not None:
                                    vs,vd=_limits(variant,unary,binary)
                                    if vs<=size and vd<=maxdepth:
                                        verify=_calc(variant,x,names)
                                        if np.mean((verify-y)**2)/y.var()<1e-12:
                                            text,size,depth=variant,vs,vd
                            involved={n.id for n in ast.walk(ast.parse(text,mode="eval")) if isinstance(n,ast.Name)}
                            roles=sorted(name for name,cfg in groups.items() if
                                         set(cfg.get("features") or ())&involved or
                                         set(cfg.get("operators") or ())&involved)
                            item=dict(equation=text,cv_relative_mse=float(error),complexity=size,depth=depth,
                                      family="inverse_nonlinear_ratio" if reciprocal else "nonlinear_ratio",
                                      roles=roles,refined=True,nominated_roles=sorted(p.roles))
                            if text not in candidates or error<candidates[text]["cv_relative_mse"]:
                                candidates[text]=item
    if not candidates:
        return guesses,report
    ranked=sorted(candidates.values(),key=lambda r:(
        max(r["cv_relative_mse"],1e-12),r["complexity"],r["cv_relative_mse"],r["equation"]))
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
    report.update(selected=list(chosen.values()),reason="planned")
    return list(chosen),report
