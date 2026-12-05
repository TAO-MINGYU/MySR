"""Training-only sparse expression proposals for the native MySR guesses pool."""

import ast
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations_with_replacement
from numbers import Integral

import numpy as np
from scipy.optimize import least_squares

from .profile_seed_guesses import _UNARY, plan_profile_guesses


def _join(parts, op):
    if len(parts) == 1:
        return parts[0]
    mid = len(parts) // 2
    return f"({_join(parts[:mid], op)} {op} {_join(parts[mid:], op)})"


def _weighted(coef, text):
    return text if abs(coef - 1) < 1e-12 else f"({float(coef)!r} * {text})"


def _linear(intercept, terms, coefs):
    parts = [repr(float(intercept))] if intercept else []
    parts.extend(_weighted(w, term) for w, term in zip(coefs, terms) if w)
    return _join(parts, "+") if parts else "0.0"


def _limits(text, unary, binary):
    """Count the actual emitted binary tree and enforce the frozen trig nesting rule."""
    ops = {ast.Add: "+", ast.Mult: "*", ast.Div: "/", ast.Sub: "-"}
    def walk(node, in_trig=False):
        if isinstance(node, (ast.Name, ast.Constant)):
            return 1, 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            return 1, 1  # Native signed constant.
        if isinstance(node, ast.BinOp) and ops.get(type(node.op)) in binary:
            ls, ld = walk(node.left, in_trig)
            rs, rd = walk(node.right, in_trig)
            return 1 + ls + rs, 1 + max(ld, rd)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in unary:
            trig = node.func.id in {"sin", "cos"}
            if not (trig and in_trig) and len(node.args) == 1:
                size, depth = walk(node.args[0], trig or in_trig)
                return 1 + size, 1 + depth
        return 10_000, 10_000
    return walk(ast.parse(text, mode="eval").body)


@dataclass
class _Atom:
    text: str
    values: np.ndarray
    features: frozenset
    degree: int = 0
    op: str = ""
    argument: str = ""
    inputs: object = None
    frequency: float = 1.0

    def render(self, frequency=None):
        if frequency is None:
            return self.text
        return f"{self.op}({_weighted(frequency, self.argument)})"


def _catalog(x, names, unary):
    atoms = []
    for degree in (1, 2, 3):
        for indices in combinations_with_replacement(range(len(names)), degree):
            text = _join([names[i] for i in indices], "*")
            atoms.append(_Atom(text, np.prod(x[:, indices], axis=1),
                               frozenset(names[i] for i in indices), degree))
    linear = [a for a in atoms if a.degree == 1]
    # Nonlinear and polynomial bases can compete side by side in an additive fit.
    for a in linear:
        scale = a.values.std()
        if scale == 0:
            continue
        for op in sorted(unary & _UNARY.keys()):
            for frequency in sorted({1., .5 / scale, 1 / scale, 2 / scale}):
                arg = _weighted(frequency, a.text)
                values = _UNARY[op](frequency * a.values)
                atoms.append(_Atom(f"{op}({arg})", values, a.features, op=op,
                                   argument=a.text, inputs=a.values, frequency=frequency))
    return [a for a in atoms if np.isfinite(a.values).all() and
            1e-100 < a.values.std() < 1e100]


def _regress(matrix, target):
    if matrix.shape[1] == 0:
        return float(target.mean()), np.empty(0)
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        return None
    w, _, rank, _ = np.linalg.lstsq((matrix-center)/scale, target-target.mean(), rcond=1e-10)
    if rank < len(w):
        return None
    w /= scale
    return float(target.mean() - w @ center), w


def _supports(matrix, target, dense=False, width=3):
    """Nominate small supports on discovery rows, before scoring on the other fold."""
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    valid = np.isfinite(scale) & (scale > 0)
    if not valid.any():
        return set()
    z = (matrix - center) / np.where(valid, scale, 1)
    t = target - target.mean()
    proposed = set()
    if dense and matrix.shape[1] < len(t) - 4:
        # Overcomplete rational bases may be rank deficient. Their sparse
        # subsets are independently refitted and checked on original-y folds.
        w = np.linalg.lstsq(z, t, rcond=1e-10)[0]
        order = np.argsort(-abs(w), kind="stable")
        active = order[abs(w[order]) > 1e-9 * max(abs(w).max(), np.finfo(float).tiny)]
        if 0 < len(active) <= 10:
            proposed.add(tuple(sorted(map(int, active))))
        for n in (2, 3, 4, 5, 6):
            proposed.add(tuple(sorted(map(int, order[:min(n, len(active))]))))
    beam = [((), t)]
    for _ in range(4):
        next_beam = {}
        for support, residual in beam:
            corr = abs(z.T @ residual)
            corr[~valid] = -1
            corr[list(support)] = -1
            for col in np.argsort(-corr, kind="stable")[:width]:
                if corr[col] <= 0:
                    continue
                new = tuple(sorted((*support, int(col))))
                if new in next_beam:
                    continue
                sub = z[:, new]
                r = t - sub @ np.linalg.lstsq(sub, t, rcond=1e-10)[0]
                next_beam[new] = (float(r @ r), r)
        if not next_beam:
            break
        best = sorted(next_beam, key=lambda s: (next_beam[s][0], s))[:width]
        proposed.update(best)
        beam = [(s, next_beam[s][1]) for s in best]
    proposed.discard(())
    return proposed


def _denominator_text(terms, w):
    return _linear(1, terms, w)


def _inverse(y, kind):
    if kind == "exp":
        return np.log(y) if np.all(y > 0) else None
    if kind == "neg_exp":
        return np.log(-y) if np.all(y < 0) else None
    if kind == "tanh":
        return np.arctanh(y) if np.all(abs(y) < 1) else None
    return y


def _forward(v, kind):
    if kind == "exp":
        return np.exp(v)
    if kind == "neg_exp":
        return -np.exp(v)
    if kind == "tanh":
        return np.tanh(v)
    return v


def _model(atoms, den, kind, y, train, valid, *, refine=False):
    """Fit parameters on train and predict valid without using any valid labels."""
    atoms, den = list(atoms), list(den)
    target = _inverse(y[train], kind)
    if target is None:
        return None
    cols = np.column_stack([a.values for a in atoms + den])
    p = len(atoms)
    design = cols[train].copy()
    if den:
        design[:, p:] *= -target[:, None]
    if design.shape[1] and np.any(design.std(axis=0) == 0):
        return None
    fitted = _regress(design, target)
    if fitted is None:
        return None
    intercept, w = fitted
    params = [i for i, a in enumerate(atoms) if a.op] if refine else []
    frequencies = np.array([atoms[i].frequency for i in params])
    if params:
        def with_frequencies(rows, freq):
            block = cols[rows].copy()
            for col, k in zip(params, freq):
                a = atoms[col]
                block[:, col] = _UNARY[a.op](k * a.inputs[rows])
            return block

        scale_y = max(target.std(), np.finfo(float).tiny)
        def objective(freq):
            block = with_frequencies(train, freq)
            if np.isfinite(block).all():
                fit = _regress(block, target)
                if fit is not None:
                    err = (fit[0] + block @ fit[1] - target) / scale_y
                    if np.isfinite(err).all():
                        return err
            return np.full(len(target), 1e8)

        # Bound the local change around each nomination; zero is a singular
        # constant for all four unary families.
        res = least_squares(objective, frequencies, bounds=(frequencies*.15, frequencies*5),
                            max_nfev=35, ftol=1e-11, xtol=1e-11, gtol=1e-11)
        frequencies = res.x
        train_block = with_frequencies(train, frequencies)
        fitted = _regress(train_block, target)
        if fitted is None:
            return None
        intercept, w = fitted
        val = with_frequencies(valid, frequencies)
    else:
        val = cols[valid]
    # Delete roundoff-only fitted contributions in the actual emitted formula.
    contribution = abs(w) * design.std(axis=0)
    w = np.where(contribution <= 1e-11 * target.std(), 0, w)
    if abs(intercept) <= 1e-11 * max(abs(target.mean()), target.std()):
        intercept = 0.
    arg = intercept + val[:, :p] @ w[:p]
    if den:
        denominator = 1 + val[:, p:] @ w[p:]
        if not np.all(np.isfinite(denominator)) or np.any(abs(denominator) < 1e-12):
            return None
        arg = arg / denominator
    prediction = _forward(arg, kind)
    if not np.isfinite(prediction).all():
        return None
    overrides = dict(zip(params, frequencies))
    terms = [a.render(overrides.get(i)) for i, a in enumerate(atoms)]
    text = _linear(intercept, terms, w[:p])
    if den and np.any(w[p:]):
        text = f"({text} / {_denominator_text([d.text for d in den], w[p:])})"
    if kind in ("exp", "tanh", "neg_exp"):
        text = f"{'exp' if kind == 'neg_exp' else kind}({text})"
        if kind == "neg_exp":
            text = f"(-1.0 * {text})"
    return prediction, text


def plan_profile_sparse_guesses(X, y, feature_names, *, groups, unary_operators,
                                binary_operators, grouped, max_guesses=6, maxsize=38,
                                maxdepth=13):
    """Plan a sparse polynomial, additive, inverse-link or rational native guess.

    Both arms share a deterministic training sample, discovery dictionaries,
    support-search budgets and out-of-fold scoring on the original target scale.
    The grouped arm reserves at most half its output slots for distinct supported
    roles. A near-exact discovery is always retained first in both arms. Uses
    ordinary unit complexity and forbids sine/cosine nested inside sine/cosine.
    Candidates enter the ordinary shared guesses pool for a single estimator fit.
    """
    if any(not isinstance(k, Integral) or k < 1 for k in (maxsize, maxdepth, max_guesses)):
        raise ValueError("maxsize, maxdepth and max_guesses must be positive integers")
    names = list(feature_names)
    unary, binary = set(unary_operators), set(binary_operators)
    report = dict(grouped=bool(grouped), rows_used=0, primitive_sha256=None,
                  primitive_count=0, supports_scored=0, refined_supports=0, selected=[])
    if not {"+", "*"} <= binary:
        return [], dict(report, reason="missing_operators")
    if len(names) != len(set(names)) or any(not n.isidentifier() for n in names):
        raise ValueError("feature names must be distinct native expression identifiers")
    x, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(names) or y.shape != (len(x),):
        raise ValueError("expected row-by-feature X and a one-dimensional target")
    if not names or len(y) < 32 or not np.isfinite(y).all() or y.std() == 0:
        return [], dict(report, reason="insufficient_data")
    original_y = y
    sample = np.random.default_rng(0).choice(len(y), min(512, len(y)), replace=False)
    # Retain at most eight ordered features, independently of the target and arm.
    indices = np.linspace(0, len(names)-1, min(8, len(names)), dtype=int)
    x, y = x[sample][:, indices], y[sample]
    sampled_names = [names[i] for i in indices]
    n = len(y)
    left, right = np.array_split(np.arange(n), 2)
    folds = [(left, right), (right, left)]
    report["rows_used"] = n
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        atoms = _catalog(x, sampled_names, unary)
        report["primitive_count"] = len(atoms)
        report["primitive_sha256"] = sha256("\n".join(a.text for a in atoms).encode()).hexdigest()
        losses = [np.mean((y[v]-y[t].mean())**2) for t, v in folds]
        if not atoms or min(losses) <= 0:
            return [], dict(report, reason="constant_sample")
        proposals = {}
        ranking = []
        def score(terms, den, kind, refine=False):
            atoms_used = [atoms[i] for i in terms]
            divisors = [atoms[i] for i in den]
            error = 0.
            for k, (t, v) in enumerate(folds):
                fitted = _model(atoms_used, divisors, kind, y, t, v, refine=refine)
                if fitted is None:
                    return None
                error = max(error, np.mean((fitted[0] - y[v])**2) / losses[k])
            if not np.isfinite(error) or error >= 0.95:
                return None
            fitted = _model(atoms_used, divisors, kind, y, slice(None), slice(None), refine=refine)
            if fitted is None:
                return None
            text = fitted[1]
            size, depth = _limits(text, unary, binary)
            if size > maxsize or depth > maxdepth:
                return None
            report_features = set().union(*(a.features for a in atoms_used + divisors))
            report_ops = {a.op for a in atoms_used + divisors if a.op}
            if kind != "identity":
                report_ops.add("exp" if kind == "neg_exp" else kind)
            if den:
                report_ops.add("/")
            roles = sorted(name for name, group in groups.items()
                           if (set(group.get("features") or ()) & report_features or
                               set(group.get("operators") or ()) & report_ops))
            candidate = dict(equation=text, cv_relative_mse=float(error), complexity=size,
                             depth=depth, family=(kind + "_rational") if den else kind,
                             roles=roles, refined=refine)
            if text not in proposals or error < proposals[text]["cv_relative_mse"]:
                proposals[text] = candidate
            return error

        seen = set()
        matrix = np.column_stack([a.values for a in atoms])
        def search(num, den, kind, dense):
            target = _inverse(y[left], kind)
            if not num or target is None:
                return
            block = matrix[left][:, num]
            if den:
                block = np.column_stack((block, -target[:, None]*matrix[left][:, den]))
            for support in sorted(_supports(block, target, dense=dense)):
                terms = tuple(num[i] for i in support if i < len(num))
                div = tuple(den[i-len(num)] for i in support if i >= len(num))
                key = terms, div, kind
                if not terms and not div or key in seen:
                    continue
                seen.add(key)
                report["supports_scored"] += 1
                error = score(*key)
                if error is not None and not div and kind == "identity" and any(atoms[i].op for i in terms):
                    ranking.append((error, terms))
        polys = {d: [i for i,a in enumerate(atoms) if 0 < a.degree <= d] for d in (1,2,3)}
        for d in (1,2,3):
            search(polys[d], (), "identity", True)
        search(list(range(len(atoms))), (), "identity", False)
        for kind in ("exp", "neg_exp", "tanh"):
            if ("exp" if kind == "neg_exp" else kind) in unary:
                for d in (1,2):
                    search(polys[d], (), kind, True)
        if "/" in binary:
            links = ["identity"] + (["tanh"] if "tanh" in unary else [])
            for kind in links:
                for d, q in ((1,1),(2,1),(1,2),(2,2),(3,1),(3,2)):
                    search(polys[d], polys[q], kind, True)
        for error, terms in sorted(ranking)[:4]:
            if error > 1e-16:
                score(terms, (), "identity", True)
                report["refined_supports"] += 1

    def priority(candidate):
        # Once predictive error is at floating point precision, prefer the
        # simpler representation; keep genuine differences above the floor.
        loss = candidate["cv_relative_mse"]
        return max(loss, 1e-12), candidate["complexity"], loss, candidate["equation"]
    ranked = sorted(proposals.values(), key=priority)
    if not ranked or ranked[0]["cv_relative_mse"] > .5:
        guesses, fallback = plan_profile_guesses(X, original_y,
            names, groups=groups, unary_operators=unary_operators, binary_operators=binary_operators,
            grouped=grouped, max_guesses=max_guesses)
        legal = [g for g in guesses if all(a <= b for a,b in zip(_limits(g, unary, binary), (maxsize,maxdepth)))]
        report.update(reason="simple_fallback", fallback=fallback, selected=legal)
        return legal, report
    chosen = {ranked[0]["equation"]: ranked[0]}
    if grouped and max_guesses > 1:
        represented = set()
        for r in ranked:
            roles = tuple(r["roles"])
            if roles and roles not in represented and r["cv_relative_mse"] <= .5:
                chosen.setdefault(r["equation"], r)
                represented.add(roles)
                if len(chosen) >= max(1, max_guesses // 2):
                    break
    for r in ranked:
        if len(chosen) >= max_guesses:
            break
        chosen.setdefault(r["equation"], r)
    report.update(reason="planned", selected=list(chosen.values()), candidate_count=len(ranked))
    return list(chosen), report
