"""Propose at most two nonlinear components by a bounded training-residual search."""

import ast
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .profile_directional_guesses import (
    _calc, _center_columns, _direction_fit, _directions, _projector, _rounded,
    plan_profile_directional_guesses,
)
from .profile_sparse_guesses import _catalog, _inverse, _limits, _linear


@dataclass
class _Proposal:
    op: str
    columns: tuple
    direction: np.ndarray
    phase: float
    gain: float
    roles: frozenset


def _value(z, op):
    if op == "exp":
        v = np.exp(np.clip(z,-40,40))
        return v,v*(abs(z)<40)
    if op == "sin":
        return np.sin(z),np.cos(z)
    if op == "cos":
        return np.cos(z),-np.sin(z)
    v=np.tanh(z)
    return v,1-v*v


def _roles(columns, op, atoms, groups):
    fields=set().union(*(atoms[i].features for i in columns))
    matched=set()
    for name, group in groups.items():
        features=set(group.get("features") or ())
        ops=set(group.get("operators") or ())
        if (features or ops) and (not features or fields<=features) and (not ops or op in ops):
            matched.add(name)
    return frozenset(matched)


def _nominate(z, y, rows, contexts, atoms, groups, q, ops):
    """Rank individual directions by gain after projecting out earlier fitted terms."""
    target=y[rows]
    resid=target-q@(q.T@target)
    energy=resid@resid
    if energy<1e-12*max(np.sum((target-target.mean())**2),1e-30):
        return []
    proposals=[]
    for columns in contexts:
        block=z[rows][:,columns]
        dirs=_directions(block,target,resid) if len(columns)>1 else np.ones((1,1))
        p=block@dirs.T
        for op in ops:
            best=None
            for freq in (.65,1.5,2.75):
                for shift in ((0.,.75) if op=="tanh" else (0.,)):
                    pred=_value(freq*p+shift,op)[0]
                    pred-=q@(q.T@pred)
                    gains=(resid@pred)**2/np.maximum(1e-30,energy*np.sum(pred*pred,axis=0))
                    j=int(np.argmax(gains))
                    gain=float(gains[j])
                    if best is None or gain>best.gain:
                        best=_Proposal(op,columns,freq*dirs[j],shift,gain,
                                       _roles(columns,op,atoms,groups))
            if best.gain>.01:
                proposals.append(best)
    return sorted(proposals,key=lambda p:(-p.gain,len(p.columns),p.op,p.columns))


def _take(proposals, count, grouped, previous=None):
    """Use the same candidate count with optional prior-based reservations."""
    def eligible(p):
        return previous is None or p.columns!=previous.columns or p.op!=previous.op
    pool=[p for p in proposals if eligible(p)]
    if not pool:
        return []
    chosen=[pool[0]]
    if grouped and count>1:
        reserved=next((p for p in pool[1:] if p.roles and
                       (previous is None or not (p.roles & previous.roles))),None)
        if reserved is not None:
            chosen.append(reserved)
    for p in pool:
        if len(chosen)>=count:
            break
        if all(p is not existing for existing in chosen):
            chosen.append(p)
    return chosen


def _joint(z, background, y, rows, pair, start_first):
    """Optimize both directions while fitting the background and amplitudes exactly."""
    B=background[rows]
    q=_projector(B)
    yn=(y[rows]-q@(q.T@y[rows]))/y[rows].std()
    blocks,starts=[],[]
    for i,p in enumerate(pair):
        sub=z[rows][:,p.columns]
        direction,phase=(start_first[0],start_first[1]) if i==0 else (p.direction,p.phase)
        if p.op!="exp":
            sub=np.column_stack((sub,np.ones(len(rows))))
            direction=np.r_[direction,phase]
        blocks.append(sub)
        starts.append(direction)
    pivot=len(starts[0])
    cache=[None,None,None]
    def calculate(params):
        if cache[0] is not None and np.array_equal(cache[0],params):
            return
        pieces=(params[:pivot],params[pivot:])
        G=[]; derivatives=[]
        for p,b,v in zip(pair,blocks,pieces):
            value,slope=_value(b@v,p.op)
            G.append(value)
            dg=slope[:,None]*b
            derivatives.append(dg-q@(q.T@dg))
        W=np.column_stack(G)
        W-=q@(q.T@W)
        inverse=np.linalg.pinv(W,rcond=1e-9)
        amplitudes=inverse@yn
        err=W@amplitudes-yn
        jj=[]
        for i,dg in enumerate(derivatives):
            force=amplitudes[i]*dg
            jj.append(force-W@(inverse@force)-inverse.T[:,i,None]*(err@dg))
        cache[:]=[params.copy(),err,np.column_stack(jj)]
    def fun(v):
        calculate(v)
        return cache[1]
    def jac(v):
        calculate(v)
        return cache[2]
    fit=least_squares(fun,np.clip(np.concatenate(starts),-9.9,9.9),jac=jac,
                      bounds=(-10.,10.),max_nfev=75,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    pieces=(fit.x[:pivot],fit.x[pivot:])
    F=np.column_stack([B,*[_value(b@v,p.op)[0] for b,v,p in zip(blocks,pieces,pair)]])
    return pieces,np.linalg.lstsq(F,y[rows],rcond=1e-10)[0]


def _canonical_term(op, params, cols, atoms, center, scale, amplitude, unary):
    k=params[:len(cols)].copy()
    k[abs(k)<2e-7*max(1.,max(abs(k)))]=0
    if not k.any():
        return None
    k/=scale[list(cols)]
    phase=(params[-1] if op!="exp" else 0.)-k@center[list(cols)]
    if op=="exp":
        amplitude*=np.exp(phase)
        phase=0.
    else:
        if k[np.flatnonzero(k)[0]]<0:
            k,phase=-k,-phase
            if op in ("sin","tanh"):
                amplitude=-amplitude
        if op in ("sin","cos"):
            phase=(phase+np.pi)%(2*np.pi)-np.pi
            if abs(phase)>np.pi/2:
                phase-=np.sign(phase)*np.pi
                amplitude=-amplitude
            if abs(phase)>np.pi/4 and {"sin","cos"}<=unary:
                sign=np.sign(phase)
                amplitude*=sign if op=="sin" else -sign
                op="cos" if op=="sin" else "sin"
                phase-=sign*np.pi/2
    def retain(v):
        snap=_rounded(v)
        return snap if snap or not v else float(v)
    arg=_linear(0. if abs(phase)<2e-7 else retain(phase),
                [atoms[i].text for i in cols],[retain(v) for v in k])
    return f"{op}({arg})",retain(amplitude)


def _render(pair, fitted, atoms, center, scale, bg, ystd, unary, link):
    pieces,w=fitted
    weights=np.where(abs(w[1:-2])<2e-7*ystd,0.,w[1:-2])/scale[bg]
    offset=w[0]-weights@center[bg]
    names=[atoms[i].text for i in bg]
    weights=[_rounded(v) if abs(v)>2e-8 else float(v) for v in weights]
    for p,params,amp in zip(pair,pieces,w[-2:]):
        term=_canonical_term(p.op,params,p.columns,atoms,center,scale,amp,unary)
        if term is None or amp==0:
            return None
        name,coef=term
        names.append(name)
        weights.append(coef)
    text=_linear(0. if abs(offset)<2e-7*ystd else _rounded(offset),names,weights)
    if link=="neg_exp":
        return f"(-1.0 * exp({text}))"
    return f"{link}({text})" if link!="identity" else text


def plan_profile_two_component_guesses(X,y,feature_names,*,groups,unary_operators,
                                       binary_operators,grouped,max_guesses=6,maxsize=38,maxdepth=13):
    """Add a nonlinear term against the fitted residual, then jointly refit two.

    The first term is fitted on a discovery fold. Its fitted predictions and
    the polynomial background are projected out before screening second terms.
    Coefficients and directions of both terms are re-estimated for each scoring
    fold. At most three first directions and two residual partners per first
    direction are tested for each valid target link. Grouping can reserve one
    of these nominations for a hinted role. All error comparisons use the
    original target and the ordinary native grammar and limits.
    """
    args=dict(groups=groups,unary_operators=unary_operators,binary_operators=binary_operators,
              grouped=grouped,max_guesses=max_guesses,maxsize=maxsize,maxdepth=maxdepth)
    guesses,base=plan_profile_directional_guesses(X,y,feature_names,**args)
    report=dict(base,pair_supports=0,pair_fits=0)
    old={r["equation"]:r for r in base["selected"] if isinstance(r,dict)}
    if not base["rows_used"] or any(r["cv_relative_mse"]<1e-12 for r in old.values()):
        return guesses,report
    candidates=dict(old)
    unary,binary=set(unary_operators),set(binary_operators)
    ops=sorted(unary & {"sin","cos","exp","tanh"})
    if not ops:
        return guesses,report
    data,target=np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    rows=np.random.default_rng(0).choice(len(target),min(512,len(target)),replace=False)
    ids=np.linspace(0,len(feature_names)-1,min(8,len(feature_names)),dtype=int)
    names=[feature_names[i] for i in ids]
    x,target=data[rows][:,ids],target[rows]
    left,right=np.array_split(np.arange(len(x)),2)
    folds=[(left,right),(right,left)]
    norms=[np.mean((target[v]-target[t].mean())**2) for t,v in folds]
    with np.errstate(all="ignore"):
        atoms=[a for a in _catalog(x,names,set()) if a.degree<=2]
        raw=[i for i,a in enumerate(atoms) if a.degree==1]
        if not raw:
            return guesses,report
        z,center,scale=_center_columns(np.column_stack([a.values for a in atoms]),left)
        bg=list(range(len(atoms))) if len(atoms)<len(left)//3 else raw
        B=np.column_stack((np.ones(len(x)),z[:,bg]))
        contexts={tuple(raw)}
        for i in range(len(atoms)):
            contexts.add((i,))
        for group in groups.values():
            cols=tuple(i for i in raw if atoms[i].text in (group.get("features") or ()))
            if cols:
                contexts.add(cols)
        contexts=sorted(contexts,key=lambda s:(len(s),s))
        links=["identity"]+(["tanh"] if "tanh" in unary else [])+(["exp","neg_exp"] if "exp" in unary else [])
        for link in links:
            latent=_inverse(target,link)
            if latent is None or not np.isfinite(latent).all():
                continue
            first_pool=_nominate(z,latent,left,contexts,atoms,groups,_projector(B[left]),ops)
            for a in _take(first_pool,3,grouped):
                def fit_first(train):
                    return _direction_fit(z[:,a.columns],B,latent,train,a.op,a.direction,a.phase)
                first=fit_first(left)
                if first is None:
                    continue
                raw_pred=_value(z[left][:,a.columns]@first[0]+first[1],a.op)[0]
                Q=_projector(np.column_stack((B[left],raw_pred)))
                second_pool=_nominate(z,latent,left,contexts,atoms,groups,Q,ops)
                first_fits=[first,None,None]
                for b in _take(second_pool,2,grouped,a):
                    pair=(a,b)
                    report["pair_supports"]+=1
                    error=0.
                    for j,(tr,va) in enumerate([*folds,(np.arange(len(x)),None)]):
                        if first_fits[j] is None:
                            first_fits[j]=fit_first(tr)
                        if first_fits[j] is None:
                            break
                        result=_joint(z,B,latent,tr,pair,first_fits[j])
                        report["pair_fits"]+=1
                        text=_render(pair,result,atoms,center,scale,bg,latent[tr].std(),unary,link)
                        if not text:
                            break
                        size,depth=_limits(text,unary,binary)
                        if size>maxsize or depth>maxdepth:
                            break
                        if va is None:
                            involved={n.id for n in ast.walk(ast.parse(text,mode="eval"))
                                      if isinstance(n,ast.Name)}
                            roles=sorted(name for name,g in groups.items() if
                                         set(g.get("features") or ())&involved or
                                         set(g.get("operators") or ())&involved)
                            item=dict(equation=text,cv_relative_mse=float(error),complexity=size,
                                      depth=depth,family=f"{link}_two_component",roles=roles,refined=True,
                                      nominated_roles=[sorted(a.roles),sorted(b.roles)])
                            if text not in candidates or error<candidates[text]["cv_relative_mse"]:
                                candidates[text]=item
                            break
                        pred=_calc(text,x[va],names)
                        loss=np.mean((pred-target[va])**2)/norms[j]
                        if not np.isfinite(loss) or loss>.5:
                            break
                        error=max(error,loss)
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
