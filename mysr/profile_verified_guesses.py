"""Keep ordinary exploratory guesses unless a short form has strong training evidence."""

import ast

import numpy as np

from .profile_directional_guesses import _calc, _integer_ratio, _rounded
from .profile_nonlinear_rational_guesses import plan_profile_nonlinear_rational_guesses
from .profile_seed_guesses import plan_profile_guesses
from .profile_sparse_guesses import _limits, _linear, _weighted


def _polynomial(node):
    """Coefficients of degree-at-most-two subtrees in the native grammar."""
    if isinstance(node,ast.Name):
        return {(node.id,):1.}
    if isinstance(node,ast.Constant) and isinstance(node.value,(int,float)):
        return {():float(node.value)}
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        p=_polynomial(node.operand)
        return {m:-v for m,v in p.items()} if p is not None else None
    if not isinstance(node,ast.BinOp) or not isinstance(node.op,(ast.Add,ast.Sub,ast.Mult)):
        return None
    a,b=_polynomial(node.left),_polynomial(node.right)
    if a is None or b is None:
        return None
    if isinstance(node.op,ast.Mult):
        result={}
        for m,v in a.items():
            for n,w in b.items():
                term=tuple(sorted(m+n))
                if len(term)>2:
                    return None
                result[term]=result.get(term,0.)+v*w
        return result
    result=a.copy()
    sign=-1 if isinstance(node.op,ast.Sub) else 1
    for m,v in b.items():
        result[m]=result.get(m,0.)+sign*v
    return result


def _square(p):
    """Factor a signed rank-one quadratic with any leftover linear background."""
    names=sorted({name for powers in p for name in powers})
    if not names:
        return None
    Q=np.array([[(p.get(tuple(sorted((a,b))),0.) / (1 if a==b else 2))
                 for b in names] for a in names])
    i=int(abs(Q.diagonal()).argmax())
    weight=Q[i,i]
    if not weight:
        return None
    vector=Q[i]/weight
    if np.max(abs(Q-weight*np.outer(vector,vector)))>2e-9*np.max(abs(Q)):
        return None
    linear=np.array([p.get((name,),0.) for name in names])
    shift=linear[i]/(2*weight)
    # A bare square of one variable would only permute an existing product.
    if np.count_nonzero(vector)==1 and shift==0:
        return None
    remainder=linear-2*weight*shift*vector
    constant=p.get((),0.)-weight*shift**2
    scale=max(abs(p.get((),0.)),abs(weight*shift**2),max(abs(linear)),abs(weight))
    tol=2e-10*scale
    if abs(constant)<tol:
        constant=0.
    remainder[abs(remainder)<tol]=0
    def snap(v):
        return _rounded(v) if abs(v)>1e-8 else float(v)
    arg=_linear(snap(shift),names,[snap(v) for v in vector])
    square=_weighted(snap(weight),f"({arg} * {arg})")
    return _linear(snap(constant),names+[square],[snap(v) for v in remainder]+[1.])


def _compact(text):
    """Replace maximal rank-one polynomial regions without rewriting other operators."""
    tree=ast.parse(text,mode="eval")
    changed=False
    class Factor(ast.NodeTransformer):
        def visit_BinOp(self,node):
            nonlocal changed
            if isinstance(node.op,(ast.Add,ast.Sub)):
                p=_polynomial(node)
                candidate=_square(p) if p is not None else None
                if candidate is not None:
                    changed=True
                    return ast.parse(candidate,mode="eval").body
            return self.generic_visit(node)
    factored=Factor().visit(tree)
    return ast.unparse(factored) if changed else None


def _validated(text, original, X, y, names, unary, binary, maxsize, maxdepth):
    size,depth=_limits(text,unary,binary)
    if size>maxsize or depth>maxdepth:
        return None
    # No fitted parameters are introduced. Check the algebraic rewrite on the
    # original scale, in addition to its parent's independently fitted CV score.
    sample=np.random.default_rng(0).choice(len(y),min(512,len(y)),replace=False)
    rows=np.array_split(sample,2)
    with np.errstate(all="ignore"):
        variance=np.var(y)
        for valid in rows:
            before=_calc(original,X[valid],names)
            after=_calc(text,X[valid],names)
            diff=np.mean((after-before)**2)/variance
            error=np.mean((after-y[valid])**2)/variance
            if not np.isfinite([diff,error]).all() or diff>1e-16 or error>1e-10:
                return None
    return size,depth


def plan_profile_verified_guesses(X,y,feature_names,*,groups,unary_operators,
                                  binary_operators,grouped,max_guesses=6,maxsize=38,maxdepth=13):
    """Replace up to half the simple guesses using verified sparse candidates.

    A sparse candidate needs maximum original-scale held-out relative MSE at
    most 1e-10 across the two fitting folds. With no such candidate the simple
    workflow retains its queue, order, and smaller count if its library is
    short. When admissible, verified forms get at most half the slots (one
    for a budget of one). Raw and compact representations may both be retained.
    The remaining slots are filled first from the original simple queue, then
    from other previously validated strong forms if that queue is exhausted.
    All emitted expressions satisfy the supplied ordinary tree limits.
    """
    shared=dict(groups=groups,unary_operators=unary_operators,
                binary_operators=binary_operators,grouped=grouped,max_guesses=max_guesses)
    _,report=plan_profile_nonlinear_rational_guesses(
        X,y,feature_names,maxsize=maxsize,maxdepth=maxdepth,**shared)
    simple,simple_report=plan_profile_guesses(X,y,feature_names,**shared)
    unary,binary=set(unary_operators),set(binary_operators)
    ordinary=[]
    for text in simple:
        size,depth=_limits(text,unary,binary)
        if size<=maxsize and depth<=maxdepth:
            provenance=next(r for r in simple_report["selected"] if r["equation"]==text)
            ordinary.append(dict(provenance,cv_relative_mse=1-provenance["skill"],complexity=size,
                                 depth=depth,source="simple"))
    strong=[dict(r,source="verified") for r in report["selected"] if isinstance(r,dict)
            and "cv_relative_mse" in r and r["cv_relative_mse"]<=1e-10]
    report=dict(report,verified_count=len(strong),simple_count=len(ordinary),
                simple_library_sha256=simple_report.get("library_sha256"),rewrites_checked=0)
    if not strong:
        report.update(reason="simple_without_verified_candidate",selected=ordinary)
        return [r["equation"] for r in ordinary],report

    names=list(feature_names)
    x,target=np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    variants=[]
    seen={ast.dump(ast.parse(r["equation"],mode="eval")) for r in strong}
    for r in strong:
        text=r["equation"]
        compact=_compact(text)
        for candidate in (compact,_integer_ratio(text),_integer_ratio(compact) if compact else None):
            if candidate is None:
                continue
            key=ast.dump(ast.parse(candidate,mode="eval"))
            if key in seen:
                continue
            seen.add(key)
            report["rewrites_checked"]+=1
            verified=_validated(candidate,text,x,target,names,unary,binary,maxsize,maxdepth)
            if verified is not None:
                size,depth=verified
                variants.append(dict(r,equation=candidate,complexity=size,depth=depth,
                                     source="verified_rewrite",parent_equation=text))
    variants.sort(key=lambda r:(r["complexity"],r["depth"],r["equation"]))
    # Preserve the strongest original representation, then admit a checked
    # rewrite before filling remaining verified slots from the original list.
    quality=[strong[0],*variants,*strong[1:]]
    chosen={}
    cap=max(1,max_guesses//2)
    for source,limit in ((quality,cap),(ordinary,max_guesses),(quality,max_guesses)):
        for row in source:
            if len(chosen)>=limit:
                break
            chosen.setdefault(row["equation"],row)
    report.update(reason="verified_with_exploration",selected=list(chosen.values()))
    return list(chosen),report
