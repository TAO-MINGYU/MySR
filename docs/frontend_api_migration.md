# Numeric frontend API

`select_k_features` keeps its optional integer interface with bounded nonlinear
ranking, output balancing and saved-mask continuation. See
[feature selection](feature_selection.md) for budgets, diagnostics and validation.

Custom objectives now use only `loss_function`; built-in choices remain in
`loss_preset`. See [loss functions](loss_functions.md) for examples and migration
from the removed pointwise/expression-specific entries.

The Python frontend configures ordinary numeric symbolic regression.
`expression_spec` continues to support both `ExpressionSpec()` and
`TemplateExpressionSpec(...)`, including learned template parameters.

## Operators

Use `unary_operators` and `binary_operators`. The former generic `operators`
argument is removed from the constructor and `from_file`, including explicit
`operators=None`. For example, replace `{1: ["sin"], 2: ["+", "*"]}` with
`unary_operators=["sin"], binary_operators=["+", "*"]`. For unary-only search,
also set `binary_operators=[]` to suppress the default arithmetic operators.
Operators with more than two arguments remain available through Julia.

The custom-value `type_spec` option, `TypeSpec` export and Python custom-value
runtime are removed. Ordinary `precision` settings remain available; custom
value types remain a backend capability.

## Profiles

```python
from mysr import MySRRegressor

model = MySRRegressor(
    populations=10,
    binary_operators=["+", "*"],
    unary_operators=[],
    population_profiles=[
        {"name": "raw", "share": 0.6},
        {"name": "generated", "share": 0.4, "afe": True},
    ],
    auto_feature_engineering=True,
)
```

The example allocates six raw-input populations and four populations that may
use legal raw inputs and accepted generated features. Every group needs a unique
`name` and a positive `share`; shares cover all populations and sum to one.
Largest-remainder rounding must give every group at least one population.
Local operator/feature affinity and original-feature bans remain supported.

`population_profile_groups` and top-level `afe_profile` are removed. Move the
group list into `population_profiles`, and put `afe=True` on the receiving
entry. The old list containing one entry per population must be rewritten with
explicit group shares. With AFE and profiles enabled, exactly one entry must
mark a receiver; with AFE disabled, every `afe` flag must be false or omitted.
AFE without profiles remains supported. The flag does not enable generation or
change generation budgets.

## Saved models

Existing numeric checkpoints with unary/binary operators can still replay
predictions. Former share-based groups and their AFE receiver are translated
privately when loading. Former per-population configurations can replay but
cannot resume search: provide the new profile configuration and start a fresh
fit with `warm_start=False`. Custom-value and higher-arity checkpoints are
unsupported by this numeric frontend. These loading rules do not restore any
removed public argument.

## Mutation and plugin controls

The frontend removes `default_mutations`, `mutations`, `default_plugins` and
`plugins`, including explicit `None` and `from_file` overrides. Use the retained
individual controls:

```python
model = MySRRegressor(
    weight_add_node=0.8,
    weight_mutate_operator=0.4,
    perturbation_factor=0.2,
    probability_negate_constant=0.01,
    annealing=True,
    alpha=3.17,
    use_frequency=True,
    use_frequency_in_tournament=True,
    adaptive_parsimony_scaling=1040.0,
)
```

All `weight_*` parameters remain available. Weights are relative base weights;
they do not need to sum to one. Unspecified values retain the automatic search
defaults. Internal mutation/plugin mechanisms continue to run; this change
removes object-based frontend configuration. The frontend no longer accepts
custom mutation/plugin objects or their advanced per-object settings. Julia
capabilities remain available through the backend.

Older default-configured checkpoints strip the obsolete attributes and can
continue search with the retained controls. Models saved with object
configuration retain prediction/export replay, but `warm_start=True` rejects
continuation before changing fitted state or creating output. Set the desired
individual parameters and use `warm_start=False` for a new search. Empty
`mutations={}` or `plugins=[]` overrides preserve the old defaults; explicit
`default_mutations` or `default_plugins`, including empty values, replace them
and therefore require a fresh search. Compatibility classes remain importable
for old pickle files; they do not restore removed constructor options.

## Caller-provided training data

`denoise` and its dedicated `fit(..., Xresampled=...)` input are removed.
The constructor and loading overrides reject these names even when passed as
`None` or `False`; sklearn parameter setting and metadata routing do not expose
them. The Gaussian-process preprocessing module has also been removed.

Clean, denoise or resample the dataset before calling `model.fit(X, y)`.
The search uses the supplied target values and sample count. Existing input
feature engineering and feature selection remain available; they preserve the
target values and associated weights or uncertainty arrays within their existing
supported configurations.

Older checkpoints discard the obsolete `denoise` attribute when loading.
Their stored formulas can still predict and export; subsequent fitting uses the
newly supplied `X` and `y`, including when continuing a supported warm start.

## Dimension-only formula contracts

`X_dimensions` and `y_dimensions` remain fit arguments and supply dimension
metadata to the constructor's `formula_type`. Both are required in
`semi_theoretical` and `theoretical`; empirical mode permits omitting them.
Use dimension mappings or seven-component exponent vectors, not unit strings.
See [the dimensional interface](dimensions.md) for formats and examples.

`X_units`, `y_units`, `dimensional_constraint_penalty` and
`dimensionless_constants_only` are removed. The corresponding unit-string,
soft-penalty and wildcard dimensional-constant behavior is unavailable.
Passing these names to constructors, loading overrides, parameter setting or
fitting is rejected, including `None` and `False` values.

For otherwise supported checkpoints, obsolete unit settings and fitted unit metadata are discarded. Stored
formulas remain available for prediction/export; a non-`None` legacy
dimensional setting prevents warm continuation rather than silently changing
the search contract. Start a fresh fit with the modern formula type and
dimension metadata to clear that restriction. The unused legacy dimensional
checker and its template bypass are also removed; current search validation
uses the formula-type static checker.

## RNN-GPSR initialization strategies

`rnn_gpsr_seed_strategy="profile_diverse"` enables budget-sharing across Profiles,
constant-preserving candidate archives and distinct seed injection. Configure
`rnn_gpsr_diversity_fraction` globally or in a Profile; Profiles can also override
`rnn_gpsr_seeding` and `rnn_gpsr_seed_fraction` with ordinary `None` inheritance.
The global seeding switch defaults to `False`, and the strategy defaults to
`"legacy"`. `"profile_diverse"` is an experimental opt-in that did not pass the
registered optimization acceptance gates, including strict reproducibility.

Use `rnn_gpsr_seed_strategy="legacy"` to reproduce the former shared-pool and
rotating-copy behavior. Legacy rejects the new local RNN overrides rather than
silently ignoring them. Old checkpoints without a strategy field use legacy
semantics; continuation does not initialize their populations again.
The new strategy's seed fraction is a maximum: insufficient distinct legal
candidates leave random members in place. See [the full contract](rnn_gpsr.md).
# Optional loss-constrained formula selection

The enhanced frontend adds `model_selection="simplicity"` and
`model_selection_loss_tolerance=0.0`. This selects the lowest declared complexity
among stored candidates whose finite native training loss is within the given
absolute gap from the best finite loss. Equal complexity prefers lower loss,
then the existing row order. It also supports signed likelihood losses and
`loss_scale="linear"`; a score column is unnecessary.

Choose the tolerance in the units of the configured loss using the scientific
accuracy requirement or training uncertainty. It is not a relative error or
NRMSE target, and the same scalar applies to every output. The default tolerance
is zero. Existing `best`, `accuracy` and `score` behavior and the default `best`
are unchanged. Old checkpoints receive the zero default when loaded.

```python
model.set_params(
    model_selection="simplicity",
    model_selection_loss_tolerance=allowed_training_loss_gap,
)
equation = model.get_best()
prediction = model.predict(X_new)
```

This only chooses an existing frontier member. It does not train, change search
budgets, read validation/test arrays or alter the complete frontier. Explicit
`index` arguments still override selection. Fixed benchmark and staged-runner
selection rules remain authoritative; do not retrospectively replace their
reported winners using this setting.
