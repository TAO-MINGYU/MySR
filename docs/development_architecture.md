# Development architecture and extension boundaries

This document describes the release candidate's source at the time of writing.
The Python frontend and Julia Core are separate packages. The public
`MySRRegressor` path, checkpoint schema 3, and search statistics schema 1 remain
unchanged.

| Location | Responsibilities and boundaries |
| --- | --- |
| `mysr/sr.py` | Estimator parameters, fit and predict orchestration, Julia calls, and result presentation. |
| `mysr/_checkpoint.py` | State encoding and migration of legacy fields. The estimator updates only after successful decoding. The expression reducer remains in `_sympy_pickle.py`. |
| `mysr/afe_profile.py`, `_profile_options.py` | The first validates and normalizes profiles. The second compiles Julia groups and local search controls. Normalized results are shared only within the current `_run`. |
| `MySRCore.jl/src/OptionsStruct.jl` and the options views | Base configuration, local overrides, and the warm-start contract. Specific views retain their own compatibility checks. |
| `MySRCore.jl/src/SymbolicRegression.jl` | Search-stage orchestration, worker state, result collection, and the search lifecycle. `SearchStatistics.jl` defines the observer within the same module. |

## Data flow and lifecycle

The frontend validates and transforms training data, constructs native options,
serializes state, and calls Core. It assembles profiles in this order: scope,
semantic settings, search controls, migration, operator generation, and feature
sampling. Each fit reads the current parameters and compiles its own list. The
backend may omit local overrides that equal global values, so inspect the
configuration passed in and the effective set of overrides separately.

Resources change hands at three points.

- `configure_workers` owns the processes it creates from the time `addprocs`
  returns their IDs until import and setup succeed. The caller retains ownership
  of any processes it supplies.
- `_create_workers` owns the input reader and the configured processes it
  creates until `SearchState` is constructed successfully. It stays in the main
  entry file to preserve the semantics of `file=@__FILE__` when loading local
  source on remote workers.
- `_equation_search` takes ownership of the state. On normal completion, it
  waits and calls `on_search_end!`. On failure, it only cleans up resources.
  If an error has already occurred, any cleanup failure is a secondary
  diagnostic and the original error is preserved.

The statistics observer records existing job submission and result receipt
events, along with time spent in each stage. Cleanup neither collects
additional results nor updates the HOF or result counters. The layouts of
Options, RuntimeOptions, and SearchState remain unchanged.

## Where to make extensions

- Before adding a profile field, define frontend normalization, inheritance,
  and the effective backend value, then integrate it into a clear compilation
  step. For features that default to disabled, continue omitting optional
  kwargs to preserve the legacy backend path.
- When adding an options view, check that local controls are compatible with
  the underlying configuration. Use the existing dispatch to preserve the
  inner policies and retain the wrappers. Add one counterexample that
  exercises the policy.
- When adding a checkpoint migration, preserve input state, the order of
  migration and rejection, and the existing expression encoding path. Review
  changes to atomic disk writes or Julia loss alignment at their respective
  implementation boundaries.
- When adding a lifecycle callback, define whether it belongs to normal
  completion or failure cleanup, and identify the resource owner. See
  `test/search_lifecycle.jl` for failure paths with owned and external workers.

Favor existing checkpoint, profile bridge, warm-start, statistics, and
concurrency tests. Add only the contract cases needed for the actual risks.
When running checks, point to the frontend and backend source for the same
session.
