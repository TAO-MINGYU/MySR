# Search surrogate

Search surrogate is disabled by default. Enabling it with the default
`("offspring",)` stage uses a KNN gate before candidate fitness evaluation.
It is separate from automatic feature engineering's `surrogate_engine`.
Only real evaluations may enter the population, Hall of Fame, or surrogate
training data.

```python
model = MySRRegressor(
    binary_operators=["+", "-", "*", "/"],
    search_surrogate_enabled=True,
    search_surrogate_true_eval_fraction=0.25,
    search_surrogate_exploration_fraction=0.15,
    search_surrogate_probe_size=64,
)
```

## Existing parameters

| Parameter (prefix `search_surrogate_`) | Default | Meaning |
| --- | --- | --- |
| `enabled` | `False` | Enable the selected search stages. |
| `model` | `"knn"` | The supported model family. |
| `warmup_evals` | `32` | Minimum retained true observations before prediction. Rejection also needs between 8 and 32 fresh prediction/true-outcome pairs, bounded by this value. |
| `true_eval_fraction` | `0.25` | Minimum fraction of gate proposals scored with a true label at a completed mutation/crossover boundary. Each admitted child with a new or reused exact score pays the quota once. `1.0` bypasses the gate. |
| `exploration_fraction` | `0.15` | Probability of evaluating an otherwise rejected candidate. |
| `uncertainty_scale` | `0.25` | Relative uncertainty above which a candidate is evaluated. |
| `reject_margin` | `0.05` | Additive tolerance `margin * abs(parent_cost)` above the current-data parent cost. This also handles negative objectives. |
| `probe_size` | `64` | Maximum deterministic probe rows. Weighted data use positive-weight quantiles. Full-current-data probes bypass the gate. |
| `neighbors` | `8` | KNN neighbors. All exact phenotype matches contribute to exact-match disagreement. |
| `max_samples` | `2048` | Bound on each local training cache and the shared snapshot. |

Sizes are positive integers; fractions are in `[0, 1]`; uncertainty and margin
are finite nonnegative values. A warmup larger than the cache prevents model
predictions.

## Exact child refinement

Set `search_surrogate_enabled=True` and `search_surrogate_stages=("refinement",)`
to reuse a completed safe refinement when a child with the same expression,
raw scores, complexity and size limit reappears in the same population dispatch.
This standalone stage preserves native candidate scoring, selection, feature
mutations and crossover. It makes zero predictions and rejects zero candidates.
It supports ordinary real-valued expressions with built-in operators and losses
and the default safe constant optimizer. Other refinements run normally.
The cache is private to each dispatch and bounded by `search_surrogate_max_samples`.
A hit counts the original refinement work toward `max_evals`. Worker report
fields `refinement_cache_hits` and `refinement_saved_evals` count the repeats
and the corresponding evaluation work avoided.

## Parent scoring

Four additional constructor parameters control an independent parent stage:

| Parameter (prefix `search_surrogate_`) | Default | Meaning |
| --- | --- | --- |
| `stages` | `("offspring",)` | Nonempty sequence containing `"offspring"`, `"parent"`, or both, or the standalone `"refinement"` stage. `enabled` is the master switch. |
| `parent_mode` | `"current_surrogate"` | Approximate current-data parent scoring; `"current_exact"` evaluates its comparison policy exactly. |
| `parent_max_samples` | `128` | Maximum samples in the training FIFO and, separately, requests in the scoring FIFO. |
| `parent_max_bytes` | `67108864` | Total retained dense array payload for parent training features/labels and pending prediction features/vectors, in bytes. |

```python
model = MySRRegressor(
    parent_selection="epsilon_lexicase",  # or "tournament"
    search_surrogate_enabled=True,
    search_surrogate_stages=("parent",),
    search_surrogate_parent_mode="current_surrogate",
    search_surrogate_parent_max_samples=128,
    search_surrogate_parent_max_bytes=64 * 1024**2,
)
```

`("parent",)` leaves offspring fitness evaluation ungated. Both stages can be
enabled together with `("offspring", "parent")`. Valid parent settings remain
inactive when the master switch is off or the parent stage is absent. The
original offspring-only bridge retains its original ten backend keywords.

Tournament normally ranks already stored member costs. Its parent stage instead
scores the actual current dataset and profile objective. It reuses certified
current true values before considering a prediction; full-data engine scores
need no extra probe. A member's full-data score is not a label for a different
batch. Compare this approximate mode with `"current_exact"` to measure savings
from current-data scoring. The historical stored-cost tournament is a separate
baseline and can be faster because it performs no new scoring.

Epsilon-lexicase learns complete per-observation loss vectors from real full
current-context `eval_case_losses` calls. It never substitutes scalar cost for
a case loss. KNN predicts each case separately; MAD and population MAD thresholds
use these approximate case values. This can change which parent is chosen.
The selected parent receives complete true case verification and a separate
true scalar evaluation when needed. Invalid winners are removed from that draw
with a bounded retry, then ordinary scalar selection provides the fallback.
If that scope-legal sample has no finite scalar value, its real nonfinite
scores remain eligible for ordinary mutation recovery, as in the original search.
Returned parents carry real cost/loss. Population, Hall of Fame, prediction and
export never receive a proxy score.

The parent quota is independent of the offspring quota. Its denominator counts
new unknown expression-scoring requests in the bounded request cache. Repeated
hits do not increase it; a request evicted and later scored again can count
again. This is a scoring-request fraction, not a fraction of historical unique
formulas or parent draws. Lexicase pays this quota only with complete real case
vectors; a scalar child evaluation cannot pay it. Certified child scalars are
reused for tournament ranking and selected-parent verification without being
counted as new parent evaluations or retrospective calibration pairs.

Parent calibration uses the 90th percentile of up to 128 pre-label prediction
errors. Each error is the maximum normalized absolute error over all cases;
nonfinite true outcomes record infinite error. Cached predictions are checked
again against the current error band. Inadequate calibration, distant neighbors,
failed probes and unsupported objectives force real evaluation. Custom mutable
objectives use current exact evaluation without persistent score/model reuse.
`true_eval_fraction=1` performs exact work without parent probes or KNN.

There is one scalar or case-vector model per dispatch, with one shared byte
budget. FIFO replacement permits continued learning after capacity is reached.
An insufficient sample/byte budget falls back to exact evaluation. The byte
limit excludes live-population exact case caches, tree keys, object headers and
temporary evaluation arrays, fixed probe indices/weights and the separately
bounded 128-value calibration window; it is not an RSS or whole-context memory limit.
Exact caches are pruned to live members, pending request counts are bounded,
and dead exact vectors are released. Parent models and calibration remain local
to the current dataset/profile dispatch and are never shared or checkpointed.

Both survival strategies already read real stored costs and need no surrogate
loss evaluation. Regularized evolution scans once for its usual one/two oldest
replacement slots. Age-fitness Pareto computes dominance counts once and updates
them after each removal. These preserve survivor and tie semantics; they do not
establish an improvement in search quality.

## Decisions and observations

1. Normalize probe predictions by the target's scale and complexity by `maxsize`.
   Complex predictions retain real and imaginary components. Invalid probe
   results cause a real evaluation.
2. Compare the candidate with compatible, real training observations. An
   unfamiliar phenotype more than one normalized distance unit from its closest
   observation is evaluated. KNN uses partial neighbor selection.
3. Combine neighbor disagreement with the 90th percentile of the last 128
   overprediction errors. Each error compares a prediction made before seeing
   the label with the final true outcome, including child refinement. This
   empirical band is a heuristic, not a statistical confidence guarantee.
4. Reject only when there is enough calibration, uncertainty is small, and the
   lower estimated cost remains worse than the parent's allowed margin. The
   real-evaluation quota and random exploration can override rejection.
5. A crossover pair is evaluated if either child is admitted. Record raw and
   refined tree/cost pairs separately; a changed tree never inherits the old
   tree's features merely because feature extraction failed.

Parents are scored and cached under the actual current data/options. Probe and
reference-parent evaluations count toward the search's reported evaluation
work. This can make the same `max_evals` reach a different amount of evolution
than in older versions. The engine still checks its budget at its existing
iteration boundaries; the setting is not a strict per-candidate stop.

Shared observations carry a content fingerprint of their dataset and options.
Different batches, targets, weights, uncertainty metadata or profiles do not
mix labels. Each dispatch can still learn locally; frequent batch changes may
reduce cross-dispatch reuse. Custom objectives are learned locally because
hidden mutable objective state cannot safely be identified across workers.
Training and reports remain bounded after capacity is reached, and merging
worker reports is deterministic for the same reports and base snapshot.
This does not promise bitwise determinism for asynchronous parallel searches.

## Costs and diagnostics

Gating helps only if avoided fitness evaluations outweigh probe, neighbor,
calibration, reference-score and synchronization work. Small/cheap datasets
can be slower with it enabled. Keep the default off unless an appropriate
complete-search comparison supports enabling it for your workload.

Backend `surrogate_stats(state)` and worker `SurrogateReport.diagnostics`
separate proposals, candidates scored with true labels, suggested rejections,
actually skipped candidates, pair overrides, quota/exploration/distant/bypass
admissions, probe/reference work, model failures and observed false rejections.
When an admitted child has a finite true loss cached for its exact tree in the
current dispatch, supported standard objectives reuse that loss and recompute
cost with the child's current complexity. Each reuse increments
`candidate_cache_hits`. Physical candidate scoring calls equal
`candidate_evaluations - candidate_cache_hits`. The search evaluation budget
charges only the physical scoring work.

`true_evaluations` counts observed true labels (including extra refined
observations); it is not the candidate-quota counter. Sample/calibration counts
are local occupancy. Summing them across reports does not count unique global
observations. Rejection audits cover evaluated candidates only; they cannot
establish the true outcomes of candidates that were skipped. These are backend
diagnostics; no new fitted frontend attribute is added in this change.

With the parent stage active, the separate `diagnostics.parent` record reports
scoring requests, real scalar/case calls, prediction attempts and
`used_predictions` (proxy values actually returned for selection), selected
checks, invalid outcomes, cache hits/evictions, array bytes and fallback reason.
Warmup, calibration, uncertainty and distant-neighbor counters explain true
evaluations when no proxy was used. Its `extra_evals` includes both true scalar
and case-vector work plus probes; selected scalar verification does not pay a
case-vector quota. The existing fitted `parent_selection_diagnostic_` adds only
configured stages/mode/objective support, never these runtime counts.

Existing input defaults, the serialized `Options` layout and the search's
population/HOF return structure are preserved. A legacy checkpoint can resume
with its original options; enabling a previously disabled surrogate remains an
incompatible warm-start configuration change under the existing guard.
