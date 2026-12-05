# Search statistics

Set `return_statistics=True` to collect a report for one backend search call.
The default is `False`, and `fit` continues to return the estimator.

```python
model = MySRRegressor(return_statistics=True)
model.fit(X, y)
print(model.search_stats_status_)
if model.search_stats_ is not None:
    print(model.search_stats_["stop_reason"])
    print(model.search_stats_["elapsed_seconds"])
```

The report separates validation, worker setup, initialization, real initial
population search, the main search loop, final refinement, teardown and output.
These are wall intervals on the controller; concurrent worker activity can
overlap them. The existing timeout applies to the main loop. Initial population
search performs real search work before that timer starts.

`stop_flags` records the existing loss, user-quit, timeout and evaluation-budget
checks in their original order. Several flags can be true; `stop_reason` uses
the first true flag. Iteration exhaustion is recorded separately.

In serial mode, a configured loss callback is also checked before the first
initial dispatch and after completed initial population searches, once every
output has a known full-data frontier. An initial loss stop adds
`stop_scope="initial_population_search"`. Its secondary timeout flag uses the
initial-search entry time. Its evaluation-budget flag uses the same native
evaluation count as the main loop. These secondary flags are observed only when
that loss check stops the search.

Every initialized island retains an independent checkpoint, including islands
whose search cycle never started. Completed initial results can remain
unreceived while their already-known frontier is preserved. Such a stop can
therefore report zero received evaluations despite having performed real work;
this is not a physical-work or zero-cost claim. No head cycle, migration donor
or plugin feedback is fabricated for an unreceived result.

Loss callbacks can now run earlier and more often in a serial invocation.
Their side effects and callback/RNG/birth timing are not guaranteed identical
to earlier versions. No callback, zero requested iterations and concurrent
initial dispatches retain their previous stopping path.

Dispatch counts distinguish submitted, received and uncollected search cycles.
At ordinary iteration exhaustion, the scheduler drains results already assigned
to other populations and does not submit cycles beyond the remaining iteration
budget. Early loss, user-quit, timeout or evaluation-budget stops can still leave
uncollected cycles. Such a cycle can already have finished, and its work is
unmeasured. The report does not incorporate additional results after stopping.
Removing unused work also removes its plugin invocations and birth-counter/RNG
side effects; this is not a promise of identical global state after the search.

`reported_evaluations_by_output_population` includes evaluations from received
search cycles. In a fresh single-output search, the controller also credits
evaluations for built-in initialization proposals, such as a sparse polynomial
fit, to the first population. Its count can therefore be positive before the
first search cycle is submitted.
`evaluation_accounting["optimizer_budget_basis"]` records the optimizer's
effective call-budget convention:

| Optimizer | Budget entries |
| --- | --- |
| Ordinary optimizers, including BFGS | Scalar loss calls and an AD-request proxy. |
| `LinearBFGS` | Scalar loss calls, linear-basis tree evaluations and an AD-request proxy. |
| `LeastSquaresBFGS` and `FrontierLeastSquaresBFGS` | Scalar loss calls, linear-basis and residual tree evaluations, and an AD-request proxy. |

The report preserves the native convention; these entries have different costs.
Initialization, custom-objective internals and uncollected work are not
complete physical accounting: `evaluation_accounting["physical_work_complete"]`
is always `False`.

The report is a plain Python dictionary stored independently of the existing
Julia checkpoint stream. Each successful warm continuation replaces it with
that invocation's report. A failed warm continuation preserves the previous
successful report. Pickle and deepcopy preserve available reports.

| `search_stats_status_` | Meaning |
| --- | --- |
| `available` | The supported backend returned schema version 1. |
| `disabled` | Statistics were not requested. |
| `backend_unavailable` | The older backend lacks the capability; the usual search ran once. |
| `legacy_checkpoint` | The loaded checkpoint predates the statistics fields. |
| `csv_recovery` | The model was recovered from frontier CSV files without a report. |

With an older backend, requesting statistics issues one warning and retains
normal search behavior. Unsupported schemas and search errors propagate;
MySR never retries a failed search with a different statistics setting.
Enabling observation has some overhead and can affect a wall-budget boundary.
These timings cannot reconstruct missing statistics from earlier runs.
