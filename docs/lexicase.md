# Epsilon-lexicase parent selection

`MySRRegressor(parent_selection="epsilon_lexicase")` selects parents by filtering
the population against individual training cases in a random order. Selection
ends when one candidate remains or all cases have been visited. This is separate
from child acceptance and population survival.

```python
model = MySRRegressor(
    parent_selection="epsilon_lexicase",
    epsilon_mode="mad",  # the default
    batching="auto",
)
model.fit(X, y)
print(model.parent_selection_diagnostic_)
```

The available threshold modes are:

| `epsilon_mode` | Threshold above the best surviving case loss |
| --- | --- |
| `"mad"` | Median absolute deviation (MAD) among current surviving candidates |
| `"mad_population"` | MAD among the entire population at the start of this parent draw |
| `"absolute"` | `epsilon` |
| `"relative"` | `epsilon * max(abs(best), MAD(surviving case losses))` |

For either MAD mode, `epsilon=None` uses only the measured MAD; a numeric
`epsilon` sets its minimum. Absolute and relative modes require a finite,
nonnegative `epsilon`. The relative mode has no fixed scale of one, so changing
the units of every case loss does not change its intended tolerance proportion.
The two MAD modes differ when earlier cases have removed candidates. The
default remains dynamic `"mad"`; the alternative is not a claim of better
search quality.

Case filters use the underlying per-observation loss. Built-in uncertainty
presets retain their sigma-dependent residuals and likelihood terms, including
negative likelihood losses. Positive sample weights determine a weighted random
case order without replacement; a case with weight nine is nine times as likely
to be first as one with weight one. Zero-weight cases are skipped. Equal positive
weights behave like unweighted cases. Weights are not multiplied into case
losses again. Aggregate fitting, optimization and survival still use their
existing weighted objectives.

Adaptive parsimony does not multiply these case errors. If multiple candidates
remain after filtering, it favors them with probabilities proportional to the
inverse penalty multiplier, computed stably in log space. With no preference,
the tie is resolved uniformly. This prevents floating overflow from excluding a
perfect parent and prevents multiplying a negative likelihood by a penalty
from making it appear better.

`batching=True` and `batching="auto"` use the actual iteration batch for
lexicase with built-in losses. The existing `batch_size` controls its size;
the supported lexicase path samples without replacement. All parent draws and
mutation evaluations in that iteration share the batch; the next iteration
refreshes it. A weighted batch always contains at least one positive-weight
observation. Per-member loss vectors are cached within that iteration, removed
when a member leaves the population, and invalidated when its expression changes.
The cache is discarded before cross-iteration optimization and migration.
The coefficient-fitting stage draws its own batch using the same sampling
rules and the population's explicit random generator. Threaded coefficient
fits receive separate random streams; they do not share one mutable generator.
This does not promise bitwise reproducibility for asynchronous parallel search.

Parent-case evaluations count toward reported evaluations using the fraction
of full training rows evaluated. This changes evaluation-budget accounting
relative to versions that omitted parent selection work. The search still
checks its stopping budget at its existing iteration boundaries; `max_evals`
does not promise an exact per-case cutoff.

Custom aggregate losses, expression losses and custom elementwise functions
retain safe tournament fallback because the engine cannot infer their case
semantics. A draw with no finite case loss also falls back. Nonfinite candidate
losses never pass a finite-case filter, even if its tolerance overflows.

After fitting, `parent_selection_diagnostic_` records `requested`, `effective`,
`reason`, `case_count`, `full_case_count`, `subset`, `epsilon_mode` and `weighted`.
It describes the configuration used by the latest completed fit, shared across
outputs. It is not a runtime counter and does not report the number of transient
invalid-case fallbacks. An old checkpoint may have `None` until fitted again.

Tournament selection also uses a stable penalty comparison: for a nonnegative
cost `c`, the score remains `c*m`; for a negative cost it is
`c/m`. Thus increasing a penalty never rewards a negative cost, and equal
penalties preserve the original ordering.
Existing nonnegative custom plugin multipliers remain supported.
