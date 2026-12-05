## 0.3.1 — 2026-12-04

- Supply `feature_affinity` and `complexity_of_variables` to `fit` with
  the input column metadata. Both options are removed from the constructor.
- Pair MySR with MySRCore 0.3.1 for expanded GPSR initialization.
- When omitted, let the Core choose `ncycles_per_iteration` for the search
  time limit. Explicit cycle counts continue to take precedence.

## 0.2.1 — 2026-11-30

- Add opt-in training-data formula proposals and precision selection for
  symbolic regression with global or per-population priors.
- Add optional feature affinity planning for the existing `feature_affinity`
  and `population_profiles` settings.
- Keep the package pinned to the MySRCore 0.1.4 revision used in evaluation.

On the 16 independently held-out tasks, the grouped workflow recovered 8
formulas versus 7 with MySR 0.1.4. Its engineering-equivalent coverage was
10 versus 13. With the same priors applied globally, formula recovery was
9 versus 8. These counts use one point per task with at least one of five
seeds recovering the formula under the same structural review.

## 0.1.4 — 2026-11-26

Pin the Python package to the MySRCore 0.1.4 release, which improves offspring
selection during subtree crossover.

## 0.1.3 — 2026-11-25

Pin the Python package to the exact MySRCore 0.1.3 commit. The backend can compare two variable replacements on a small training sample during mutation.

## 0.1.2 — 2026-11-21

Release the frontend paired with MySRCore 0.1.2 and the broodcopy1 search
snapshot.

- Pin JuliaPkg to the exact MySRCore 0.1.2 release commit.
- Expose the retained Core search and initialization behavior through the
  existing MySR API without changing the public fit contract.
- Record the benchmark-scoped release evidence of 16 wins, 7 ties, and 1 loss
  against PySR on the preserved 24-task recovery-first comparison.

The benchmark result is task-bank evidence and does not establish universal
performance superiority.

# Changelog

## 0.1.1 — 2026-10-27

Record the retained G116 cumulative enhancements, paired with MySRCore 0.1.1.

- Expanded AFE proposals and training-only relevance sampling, including weighted
  and dimensional workflows.
- Loss-tolerant simplicity selection and inspectable search statistics.
- More consistent prediction/checkpoint replay and initialized population state.
- Exact backend revision pin, synchronized API references, and bounded checkpoint
  test fixtures with unchanged recovery assertions.

Validation covers all 2,201 frontend cases: 2,188 passed and 13 explicit skips,
including one corrected metadata recheck. Installed-wheel fit/predict and
checkpoint replay passed. These are correctness and scoped development results;
they do not establish whole-bank search-quality superiority.

## 0.1.0 — 2026-10-16

First official version of the completed MySR codebase, paired with MySRCore
0.1.0. Earlier development tags and GitHub releases are retired; Git history
and development evidence are retained.

- MySRRegressor configuration, data validation, Julia bridging and checkpoint
  prediction/continuation.
- Expression search, dimensional metadata, profiles, feature selection,
  optional automated feature engineering and RNN-GPSR seeding.
- Formula exports, optional parent/offspring surrogate controls and the
  source-matched Agent handbook/skill.

The version reset introduces no new search algorithm or performance claim.
