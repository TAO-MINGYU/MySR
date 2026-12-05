# Selecting a feature budget

```python
model = MySRRegressor(select_k_features=8, random_state=17)
model.fit(X, y)
print(model.feature_selection_report_)
```

`select_k_features=k` selects exactly k input columns for evolution, preserving
their original order and values. With AFE enabled, the budget applies after
augmentation. `None` disables selection; k must be a positive integer and cannot
exceed the available columns. Zero and boolean values are rejected. Selecting
all available columns skips proxy model fitting.

The selector uses at most4096 training rows internally to rank columns. All rows,
original targets and observation metadata still reach the symbolic search.
It screens with64 randomized trees (depth10, at most32 features per split), then
refines a bounded candidate set with64 trees (depth12). For at least128 ranking
rows it uses a75/25 train/validation split and two group permutations. The
candidate budget is `min(p, max(k, min(128, 8*k + 16)))`.
For k>128, refinement and per-group validation are skipped; screening uses all
ranking rows. Thus a large requested k does not create an unbounded permutation
loop. The report identifies this path as `large_feature_budget`.

Training-only target scaling balances output magnitudes in the ranking proxy.
Weights and symmetric/asymmetric uncertainty provide squared-error proxy weights;
multiple outputs use the mean of normalized output weights. Actual search losses,
weights and uncertainty arrays are unchanged. Arbitrary custom objectives still
use this generic squared-error relevance proxy for selecting features.

Exactly identical sampled raw columns share a permutation group. The selector
chooses one representative per group before filling any remaining slots, reducing
duplicate columns consuming the budget. Scores blend75% positive held-out group
permutation importance and25% impurity relevance; small or uninformative samples
use finite, deterministic fallbacks. Selection is heuristic and can discard an
important interaction if k is too small; it does not prove global optimality.

`feature_selection_report_` records selected indices/names, row and tree budgets,
group scores, proxy details and whether a saved mask was reused. Group scores
describe the screening proxy. `selection_mask_` remains the boolean prediction
mask; pass the original input columns to `predict`, with normal DataFrame name
handling. Dimensions and complexity metadata are reduced using that same mask.

During `warm_start=True` continuation, the saved mask is reused. Changing k or
the input names/order requires a fresh fit; rejected changes retain the fitted
predictions, mask and diagnostic report. Old selected checkpoints keep their
saved masks for prediction and continuation, without adopting a new ranking.

Selection is global across Profiles. Existing feature bans, AFE receiver scope
and affinity contracts are applied to the selected columns. If a selected budget
leaves a Profile with no legal input, fitting raises a clear error; increase k
or adjust the Profile configuration. This never silently exceeds k or restores
dropped columns to evolution.
