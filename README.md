<div align="center">
  <img src="https://raw.githubusercontent.com/TAO-MINGYU/MySR/0.3.1/assets/mysr-lockup.svg" alt="MySR" width="560">
  <p><strong>A Python interface for interpretable symbolic regression.</strong><br>
  Powered by a dedicated search core for discovering compact, inspectable equations.</p>
  <p>
    <a href="https://github.com/TAO-MINGYU/MySR/releases"><img src="https://img.shields.io/github/v/release/TAO-MINGYU/MySR?display_name=tag&style=flat-square&label=release" alt="Latest release"></a>
    <a href="https://github.com/TAO-MINGYU/MySR/blob/main/LICENSE"><img src="https://img.shields.io/github/license/TAO-MINGYU/MySR?style=flat-square" alt="Apache 2.0 license"></a>
    <a href="https://github.com/TAO-MINGYU/MySR"><img src="https://img.shields.io/github/stars/TAO-MINGYU/MySR?style=flat-square&label=stars" alt="GitHub stars"></a>
  </p>
  <p>
    <a href="#quickstart">Quickstart</a>&nbsp;&middot;&nbsp;
    <a href="#result-preview">Result preview</a>&nbsp;&middot;&nbsp;
    <a href="#capabilities">Capabilities</a>&nbsp;&middot;&nbsp;
    <a href="#architecture">Architecture</a>&nbsp;&middot;&nbsp;
    <a href="#development">Development</a>
  </p>
</div>

> MySR is an independent research software project derived from PySR. It is not an official PySR distribution.

## Overview

MySR is a general-purpose symbolic regression package for Python. It learns mathematical expressions from numerical data and returns equations that can be inspected, compared, and reused instead of treating the model as a black box.

The public interface follows the familiar scikit-learn workflow:

```python
model.fit(X, y)
predictions = model.predict(X)
```

The Python frontend is backed by [MySRCore](https://github.com/TAO-MINGYU/MySRCore.jl), a search core responsible for expression evolution, evaluation, constraints, constant optimization, and the Hall of Fame (HOF) / Pareto frontier.

> [MySR 0.3.1](https://github.com/TAO-MINGYU/MySR/releases/tag/0.3.1)
> pins the exact commit of [MySRCore 0.3.1](https://github.com/TAO-MINGYU/MySRCore.jl/releases/tag/v0.3.1)
> through JuliaPkg. This release expands GPSR initialization for nested,
> rational, and compositional expressions.
> Use [MySRCore](https://github.com/TAO-MINGYU/MySRCore.jl) directly when you need
> low-level Julia search control.

| Choose MySR when you want | Choose MySRCore when you want |
| --- | --- |
| A Python and scikit-learn-style workflow | Direct access to the search engine |
| Data preparation, prediction replay, and exports | Expression trees, custom search options, and HOF/Pareto results |

## Why MySR?

- **Readable results**: search for equations that expose structure, not only predictive scores.
- **A familiar interface**: use a Python API that fits naturally into scientific and scikit-learn workflows.
- **Optional physical constraints**: use formula types and dimensional metadata when the problem requires them.
- **A research-ready foundation**: extend the search with automated feature engineering, user guesses, and optional RNN-GPSR seeding.

## Installation

MySR requires Python 3.10 or later. Install the published release from PyPI:

```bash
python -m pip install "mysr==0.3.1"
```

To install the tagged source directly from GitHub:

```bash
python -m pip install "git+https://github.com/TAO-MINGYU/MySR.git@0.3.1"
```

Backend dependencies are resolved automatically through JuliaPkg on first import. The released configuration pins the compatible `MySRCore` version, so users do not need to check out the backend repository separately.

Verify the Python entry point:

```bash
python -c "from mysr import MySRRegressor; print(MySRRegressor)"
```

## Quickstart

The following example recovers a compact expression from synthetic data:

```python
import numpy as np

from mysr import MySRRegressor

rng = np.random.default_rng(7)
X = 2.0 * rng.normal(size=(200, 3))
y = 2.4 * np.cos(X[:, 2]) + X[:, 0] ** 2 - 0.5

model = MySRRegressor(
    niterations=40,
    binary_operators=["+", "-", "*"],
    unary_operators=["cos"],
)

model.fit(X, y, variable_names=["x0", "x1", "x2"])

print(model)
predictions = model.predict(X)
```

After fitting, `model.equations_` exposes the discovered equation frontier, while `predict`, `sympy`, `jax`, and `pytorch` provide practical ways to reuse the selected or indexed expressions.

## Result preview

<div align="center">
  <img src="https://raw.githubusercontent.com/TAO-MINGYU/MySR/0.3.1/assets/result-preview.svg" alt="Illustrative MySR equation frontier with complexity, loss, equations, and a Pareto view" width="960">
</div>

The figure shows the shape of an inspectable result: equations remain visible
alongside loss and complexity so a user can choose a point on the frontier.
The values are synthetic and are not benchmark evidence.

<div align="center">
  <img src="https://raw.githubusercontent.com/TAO-MINGYU/MySR/0.3.1/assets/mysr-icon-data.svg" alt="MySR data intake" width="108">
  <img src="https://raw.githubusercontent.com/TAO-MINGYU/MySR/0.3.1/assets/mysr-icon-equation.svg" alt="MySR equation inspection" width="108">
  <img src="https://raw.githubusercontent.com/TAO-MINGYU/MySR/0.3.1/assets/mysr-icon-pipeline.svg" alt="MySR reproducible pipeline" width="108">
</div>

<p align="center"><sub>Data intake&nbsp;&nbsp;·&nbsp;&nbsp;Equation inspection&nbsp;&nbsp;·&nbsp;&nbsp;Reproducible workflow</sub></p>

## Capabilities

| Area | What MySR provides |
| --- | --- |
| Symbolic regression | Evolutionary search for compact expressions with an inspectable HOF / Pareto frontier. |
| Python workflow | A `MySRRegressor` interface designed around NumPy arrays and the scikit-learn style `fit` / `predict` pattern. |
| Formula types | `empirical`, `semi_theoretical`, and `theoretical` modes for progressively stronger dimensional contracts. |
| Dimensional analysis | Fit-time `X_dimensions` and `y_dimensions` metadata for `formula_type`, required in both constrained modes. |
| Automated feature engineering | An opt-in AI-Feynman-inspired surrogate branch and an opt-in FEAT-like feature-bundle branch. |
| Search-surrogate evaluation | Optional KNN offspring gating and current-data parent scoring for tournament or epsilon-lexicase, with true selected-parent verification. Disabled by default and separate from `surrogate_engine`. |
| Initialization | User `guesses` plus optional RNN-GPSR proposals before the formal MySRCore search. |
| Export | Callable, SymPy, NumPy, JAX, and PyTorch representations where supported by the configured expression. |

The extension layers are opt-in.

### Formula types and dimensions

Use `empirical` when the task is intentionally unconstrained by physical dimensions. For dimension-aware workflows, declare the formula type and pass dimension metadata during fitting:

```python
model = MySRRegressor(formula_type="theoretical", niterations=100)
model.fit(
    X,
    y,
    variable_names=["x1", "x2"],
    X_dimensions=[[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0]],
    y_dimensions=[1, 0, 0, 0, 0, 0, 0],
)
```

For `semi_theoretical` and `theoretical` modes, MySRCore performs the authoritative dimensional validation. The Python feature-engineering layer preserves candidate expressions, dimensions, and expanded complexity so that engineered variables do not become opaque free terminals.

Both constrained modes require `X_dimensions` and `y_dimensions` at fit time.
The metadata describes dimensions, accepts exponent vectors or mappings, and
does not perform unit conversion. The old unit-string and soft-penalty options
are removed; see [dimension formats and checkpoint behavior](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/dimensions.md).

### Automated feature engineering

When explicitly enabled, MySR proposes structured combinations such as differences, ratios, products, normalized differences, powers, symmetry bases, and other bounded compositions. Selected validated candidates are always added to the search input while the original features are retained; the feature-engineering configuration has no separate suggest/augment mode.

```python
model = MySRRegressor(
    formula_type="empirical",
    auto_feature_engineering=True,
    feature_engineering_config={
        "surrogate_engine": {"enabled": True},
    },
)
```

The current evidence for these extensions comes from focused synthetic tests. This README does not claim that MySR outperforms PySR.

### Search selection and child refinement

MySR exposes the corresponding MySRCore controls for epsilon-lexicase
selection and bounded refinement of newly generated children. The defaults are
adaptive MAD epsilon handling and `child_refinement="safe"`; use
`child_refinement="none"` to preserve the historical timing or
`"thorough"` when the configured optimizer budget should be used. Absolute and
relative epsilon thresholds require an explicit `epsilon` value:

```python
model = MySRRegressor(
    parent_selection="epsilon_lexicase",
    epsilon=0.1,
    epsilon_mode="absolute",
    child_refinement="safe",
)
```

### Complete frontend configuration reference

[MySRRegressor_frontend_API.py](examples/MySRRegressor_frontend_API.py) lists all
constructor options, fit inputs, public methods and nested configurations in an
editable Python file. It includes less common settings and compatibility aliases.
Importing or running the reference does not start a search.

Profiles use user-defined names and local operator/feature replacement priors.
Configure search operators with `binary_operators` and `unary_operators`.
`expression_spec` supports ordinary expressions and structured templates.
Each `population_profiles` entry defines a named group with a `share` of all
populations; mark its dedicated generated-feature receiver with `afe=True`.
The Python frontend searches numeric values. Custom value types remain a Julia
backend capability.

See the [frontend migration guide](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/frontend_api_migration.md),
[loss functions](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/loss_functions.md), [population profiles](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/population_profiles.md),
[automatic feature engineering](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/automatic_feature_engineering.md), [AFE receiving profiles](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/afe_profiles.md),
[feature budgets](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/feature_selection.md),
[training variable sampling](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/feature_sampling.md),
[constant exponent domains](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/exponent_policy.md), [lexicase selection](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/lexicase.md)
and [search-surrogate evaluation](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/search_surrogate.md) for their contracts.
Optional [search statistics](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/search_statistics.md) report phase times,
stopping information and received evaluation bookkeeping.
The frontend source pins its matching MySRCore commit in `mysr/juliapkg.json`.

See the [formula recovery workflow](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/population_profiles.md#optional-formula-proposals-and-precision-selection)
for using formula proposals and precision selection with global or per-population priors.

### Optional RNN-GPSR seeding

RNN-GPSR is an optional initial-population proposal mechanism. It does not replace the formal MySRCore search, and every sampled expression is checked again by MySRCore before it can enter the search:

```bash
python -m pip install "mysr[rnn]==0.3.1"
```

The experimental, opt-in `profile_diverse` seed strategy divides the total budget among active
Profiles, retains evaluated expressions with their constants, and balances seed
quality with structural variety. Profile overrides can disable seeding or change
the seed/diversity fractions. The default `legacy` strategy preserves the former shared
pool and rotating-copy behavior. The experimental strategy did not pass the
registered quality, cost and strict-reproducibility acceptance gates. See [RNN-GPSR initialization](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/docs/rnn_gpsr.md)
for reception rules, budget accounting, diagnostics and checkpoint compatibility.

The lightweight GPSR stage has its own bounded budget. When RNN-GPSR is enabled
without overrides it uses one population of eight members, one iteration, and
four evolution cycles per iteration. These settings are independent of the
formal search budget; they can be changed with
`rnn_gpsr_populations`, `rnn_gpsr_population_size`, `rnn_gpsr_niterations`, and
`rnn_gpsr_ncycles_per_iteration`. The older `rnn_gpsr_cycles` name remains a
compatibility alias for the last parameter.

```python
model = MySRRegressor(
    rnn_gpsr_seeding=True,
    rnn_gpsr_seed_strategy="profile_diverse",
    rnn_gpsr_populations=2,
    rnn_gpsr_population_size=12,
    rnn_gpsr_niterations=2,
    rnn_gpsr_ncycles_per_iteration=6,
)
```

## Architecture

<div align="center">
  <img src="https://raw.githubusercontent.com/TAO-MINGYU/MySR/0.3.1/diagrams/mysr-stack.svg" alt="MySR architecture: Python frontend, search core, and equation results" width="900">
</div>

MySR keeps the user-facing orchestration in Python and the search authority in MySRCore:

- **MySR** handles input validation, configuration, feature proposals, prediction replay, and exports.
- **MySRCore** handles expression generation, evolution, loss evaluation, dimensional legality, constant optimization, and HOF maintenance.
- **Results** are exposed as equations, predictions, and exportable representations for downstream analysis.

## Relationship to PySR

MySR is built from a fixed PySR 2.0.0-beta.3 source snapshot and continues to preserve upstream provenance in [NOTICE](https://github.com/TAO-MINGYU/MySR/blob/main/NOTICE), [VENDORING](https://github.com/TAO-MINGYU/MySR/blob/main/VENDORING.md), and [FORK_CHANGES](https://github.com/TAO-MINGYU/MySR/blob/main/FORK_CHANGES.md).

The project keeps the strengths of the PySR workflow while developing an independent package identity, backend boundary, dimensional contracts, feature-engineering extensions, and optional RNN-GPSR initialization.

For the upstream project and its algorithmic background, see [PySR](https://github.com/astroautomata/PySR) and the [PySR paper](https://arxiv.org/abs/2305.01582).

## Development

The development workspace contains two independently released repositories:

```text
MySR/
|-- MySR/          # Python frontend
|-- MySRCore.jl/   # search core
`-- Benchmark_mysr/
```

Clone the repository and install the Python package in editable mode:

```bash
git clone https://github.com/TAO-MINGYU/MySR.git
cd MySR
python -m pip install --editable .
```

The matched PySR/MySR benchmark suite lives in the independent [Benchmark_mysr](https://github.com/TAO-MINGYU/Benchmark_mysr) repository.

## Status

MySR is research software under active development. Evaluate optional workflows against the intended dataset and search budget before drawing scientific conclusions.

## Citation

For software citations, use the metadata in [CITATION.cff](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/CITATION.cff).
MySR preserves upstream attribution and explains the relationship to PySR in
[NOTICE](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/NOTICE), [VENDORING.md](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/VENDORING.md), and [FORK_CHANGES.md](https://github.com/TAO-MINGYU/MySR/blob/0.3.1/FORK_CHANGES.md).

## License

MySR is released under the [Apache License 2.0](https://github.com/TAO-MINGYU/MySR/blob/main/LICENSE). It is an independent project and is not an official release of PySR or SymbolicRegression.jl.
