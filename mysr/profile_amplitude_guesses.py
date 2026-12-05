"""Verified training proposals with a freely fitted multivariate amplitude."""

import numpy as np
from scipy.optimize import least_squares

from .profile_directional_guesses import _calc, _center_columns, _directions, _projector, _rounded
from .profile_separable_guesses import _activation, _wrapped
from .profile_sparse_guesses import _catalog, _limits, _linear
from .profile_verified_guesses import plan_profile_verified_guesses


def _starts(z, raw, basis, target, train, operators, groups, names, grouped):
    """Screen using simultaneous amplitude columns before refining any direction."""
    q=_projector(basis[train])
    H=basis[train]
    y=target[train]
    residual=y-q@(q.T@y)
    energy=residual@residual
    if energy<=1e-12*max(np.sum((y-y.mean())**2),1e-30):
        return []
    Z=z[train][:,raw]
    dirs=_directions(Z,y,residual)
    grid=np.vstack([.65*dirs,1.5*dirs,2.7*dirs])
    projection=Z@grid.T
    ranked=[]
    for op in operators:
        candidates=[]
        for phase in ((0.,.65) if op!="exp" else (0.,)):
            G=_activation(projection+phase,op)[0]
            G-=G.mean(axis=0)
            dots=(residual[:,None]*H).T@G
            norms=(H*H).T@(G*G)
            score_cols=dots*dots/np.maximum(energy*norms,1e-100)
            # A dispersed amplitude can have weak marginal correlation with
            # every individual column. Combine its leading contributions.
            score=np.sort(score_cols,axis=0)[-min(4,H.shape[1]):].sum(axis=0)
            for i in np.argsort(-score,kind="stable")[:12]:
                D=G[:,i,None]*H
                D-=q@(q.T@D)
                gain=np.linalg.norm(_projector(D).T@residual)**2/energy
                direction=grid[i]
                active=tuple(np.flatnonzero(abs(direction)>1e-9))
                fields={names[raw[j]] for j in active}
                roles=tuple(sorted(name for name,g in groups.items()
                                   if g.get("features") and fields<=set(g["features"])))
                candidates.append((float(gain),active,direction,phase,roles))
        candidates.sort(key=lambda row:(-row[0],len(row[1]),row[1]))
        keep=[]
        for candidate in candidates:
            if candidate[0]<.05 or any(candidate[1]==old[1] for old in keep):
                continue
            keep.append(candidate)
        if keep:
            first=keep[0]
            ranked.append((op,first,False))
            second=next((s for s in keep[1:] if grouped and s[-1] and s[-1]!=first[-1]),None)
            if second is None and len(keep)>1:
                second=keep[1]
            # Allow one unconstrained direction refit per operation; the other
            # only adjusts features already nominated by the training screen.
            ranked.append((op,second if second is not None else first,True))
    return ranked


def _fit(z, common, target, train, op, direction_cols, init, phase, amplitude_cols):
    B=common[train]
    H=B[:,amplitude_cols]
    y=target[train]
    q=_projector(B)
    residual=y-q@(q.T@y)
    scale=max(np.sqrt(np.mean(residual**2)),np.finfo(float).tiny)
    r=residual/scale
    design=z[train][:,direction_cols]
    if op!="exp":
        design=np.column_stack((design,np.ones(len(train))))
        init=np.r_[init,phase]
    cache=[None,None,None]
    def evaluate(v):
        if cache[0] is not None and np.array_equal(cache[0],v):
            return
        g,slope=_activation(design@v,op)
        W=g[:,None]*H
        W-=q@(q.T@W)
        inv=np.linalg.pinv(W,rcond=1e-10)
        a=inv@r
        err=W@a-r
        dg=slope[:,None]*design
        force=(H@a)[:,None]*dg
        force-=q@(q.T@force)
        jac=force-W@(inv@force)-inv.T@((err[:,None]*H).T@dg)
        cache[:]=[v.copy(),err,jac]
    def fun(v):
        evaluate(v)
        return cache[1]
    def jac(v):
        evaluate(v)
        return cache[2]
    sol=least_squares(fun,np.clip(init,-11.9,11.9),jac=jac,bounds=(-12.,12.),
                      max_nfev=75,ftol=1e-11,xtol=1e-11,gtol=1e-11)
    g=_activation(design@sol.x,op)[0]
    D=np.column_stack((B,g[:,None]*H))
    w=np.linalg.lstsq(D,y,rcond=1e-10)[0]
    amp=np.zeros(B.shape[1])
    amp[amplitude_cols]=w[B.shape[1]:]
    return sol.x,w[:B.shape[1]],amp


def _formula(fit,op,cols,atoms,center,scale,y_std):
    params,bg,amp=fit
    def snap(v):
        near=_rounded(v)
        return near if near or not v else float(v)
    k=params[:len(cols)].copy()
    k[abs(k)<2e-7*max(1.,max(abs(k)))]=0
    if not k.any():
        return None
    slopes=k/scale[cols]
    phase=(params[-1] if op!="exp" else 0.)-slopes@center[cols]
    if op=="exp":
        amp=amp*np.exp(phase)
        phase=0.
    elif slopes[np.flatnonzero(slopes)[0]]<0:
        phase,slopes=-phase,-slopes
    argument=_linear(0. if abs(phase)<2e-7 else snap(phase),
                     [atoms[i].text for i in cols],[snap(v) for v in slopes])
    gate=_wrapped(op,argument)
    def linear(w):
        coeff=w[1:].copy()
        coeff[abs(coeff)<2e-7*max(y_std,np.max(abs(coeff)))]=0
        coeff/=scale
        intercept=w[0]-coeff@center
        intercept=0. if abs(intercept)<2e-7*max(y_std,abs(w[0])) else snap(intercept)
        return intercept,[snap(v) for v in coeff]
    a0,aw=linear(amp)
    if np.count_nonzero(aw)<2:
        return None  # V7 specifically tests multi-column amplitudes.
    terms=[a.text for a in atoms]
    atext=_linear(a0,terms,aw)
    b0,bw=linear(bg)
    return _linear(b0,[*terms,f"({atext} * {gate})"],[*bw,1.])


def plan_profile_amplitude_guesses(X,y,feature_names,*,groups,unary_operators,
                                   binary_operators,grouped,max_guesses=6,maxsize=38,maxdepth=13):
    """Keep V6 unchanged unless a genuinely multicolumn envelope passes both folds.

    For a fixed nonlinear direction solve the polynomial background and all
    amplitude coefficients jointly. At most two directions per configured
    envelope (Gaussian, soft reciprocal or exponential) receive nonlinear
    fits. Validate the emitted expression on each held-out original target
    fold at relative MSE <= 1e-10. No extra GPSR invocation is made.
    """
    args=dict(groups=groups,unary_operators=unary_operators,binary_operators=binary_operators,
              grouped=grouped,max_guesses=max_guesses,maxsize=maxsize,maxdepth=maxdepth)
    base_guesses,base=plan_profile_verified_guesses(X,y,feature_names,**args)
    report=dict(base,amplitude_supports=0,amplitude_fits=0,verified_amplitudes=0)
    if base.get("verified_count",0)>0 or not base.get("rows_used",0):
        return base_guesses,report
    unary,binary=set(unary_operators),set(binary_operators)
    operators=(["gaussian","exp"] if "exp" in unary else [])+(["reciprocal_square"] if "/" in binary else [])
    if not operators or not {"+","*"}<=binary:
        return base_guesses,report
    x_all,y_all=np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    rows=np.random.default_rng(0).choice(len(y_all),min(512,len(y_all)),replace=False)
    ids=np.linspace(0,len(feature_names)-1,min(8,len(feature_names)),dtype=int)
    x,y=x_all[rows][:,ids],y_all[rows]
    names=[feature_names[i] for i in ids]
    left,right=np.array_split(np.arange(len(x)),2)
    folds=[(left,right),(right,left)]
    norms=[np.mean((y[v]-y[t].mean())**2) for t,v in folds]
    verified={}
    with np.errstate(all="ignore"):
        atoms=[a for a in _catalog(x,names,set()) if a.degree<=2]
        if len(atoms)>len(left)//4:
            atoms=[a for a in atoms if a.degree==1]
        raw=[i for i,a in enumerate(atoms) if a.degree==1]
        if not raw or min(norms)<=0:
            return base_guesses,report
        z,center,scale=_center_columns(np.column_stack([a.values for a in atoms]),left)
        B=np.column_stack((np.ones(len(x)),z))
        starts=_starts(z,raw,B,y,left,operators,groups,[a.text for a in atoms],grouped)
        # Try a freely fitted affine amplitude first. A full quadratic
        # amplitude can absorb a small shift of a Gaussian and obscure a
        # shorter exact expression despite predictions at machine precision.
        trials=[(start,False) for start in starts]
        if len(atoms)>len(raw):
            trials.extend((start,True) for start in starts)
        for (op,(_,active,direction,phase,roles),allow_extra),quadratic in trials:
            if quadratic and verified:
                break
            report["amplitude_supports"]+=1
            cols=raw if allow_extra else [raw[i] for i in active]
            init=direction if allow_extra else direction[list(active)]
            # Use all linear amplitude terms. Select the most supported
            # interaction columns when the full quadratic block is wide.
            acols=list(range(B.shape[1])) if quadratic else [0,*[i+1 for i in raw]]
            if len(acols)>18:
                g=_activation(z[left][:,cols]@init+phase,op)[0]
                q=_projector(B[left])
                residual=y[left]-q@(q.T@y[left])
                H=B[left]*g[:,None]
                H-=q@(q.T@H)
                scores=abs(residual@H)/np.maximum(np.linalg.norm(H,axis=0),1e-100)
                acols=list(dict.fromkeys([0,*[i+1 for i in raw],*np.argsort(-scores)[:8]]))
            error=0.
            for j,(tr,va) in enumerate([*folds,(np.arange(len(y)),None)]):
                fit=_fit(z,B,y,tr,op,cols,init,phase,acols)
                report["amplitude_fits"]+=1
                text=_formula(fit,op,cols,atoms,center,scale,y[tr].std())
                if not text:
                    break
                size,depth=_limits(text,unary,binary)
                if size>maxsize or depth>maxdepth:
                    break
                pred=_calc(text,x if va is None else x[va],names)
                error=max(error,float(np.mean((pred-(y if va is None else y[va]))**2)/
                                      (y.var() if va is None else norms[j])))
                if not np.isfinite(pred).all() or error>1e-10:
                    break
                if va is None:
                    verified[text]=dict(equation=text,cv_relative_mse=error,complexity=size,
                                        depth=depth,family=f"multicolumn_{op}",roles=list(roles),
                                        source="verified_amplitude",refined=True)
    if not verified:
        return base_guesses,report
    ranked=sorted(verified.values(),key=lambda r:(r["complexity"],r["cv_relative_mse"],r["equation"]))
    chosen={r["equation"]:r for r in ranked[:max(1,max_guesses//2)]}
    for r in base["selected"]:
        if len(chosen)>=max_guesses:
            break
        chosen.setdefault(r["equation"],r)
    report.update(selected=list(chosen.values()),reason="verified_amplitude_with_exploration",
                  verified_amplitudes=len(verified))
    return list(chosen),report
