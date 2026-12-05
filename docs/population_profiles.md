# User-defined population profiles

`operator_generation_weights` optionally maps arities to nonnegative vectors in
configured operator order. These priors affect stochastic operator births in
initialization and structural mutations. They are independent of operator
replacement affinity. Each nonempty vector must have positive total weight;
omitted arities remain uniform. `operator_generation_exploration` mixes uniform
draws with the prior, with default `0.2`. Both settings can be global or local to
a profile. Missing or `None` local values inherit the global setting; an empty
local weight mapping clears the global prior for that profile. In theoretical
mode, random combinations sample operators using the effective profile weights.
The fallback enumerates short legal expressions in configured operator order and
can use an operator with zero birth weight.
Changing effective birth controls requires a fresh search (`warm_start=False`).

Profiles assign user-selected replacement priors and input visibility to groups
of populations solving one shared regression task. Names have no built-in
meaning. Loss, dimensions and expression constraints remain global.
Mutation/crossover settings and exploration can be overridden independently
per profile.

```python
import numpy as np
from mysr import MySRRegressor

model = MySRRegressor(
    populations=10,
    binary_operators=["+", "*", "/"],
    unary_operators=[],
    population_profiles=[
        {
            "name": "my_first_group",
            "share": 0.3,
            "operator_affinity": {
                1: np.zeros((0, 0)),
                2: [[1, 1, 1], [1, 1, 5], [1, 5, 1]],
            },
            "feature_affinity": [[1, 7], [2, 1]],
        },
        {"name": "my_second_group", "share": 0.7},
    ],
)
```

Fit this example to two input features. The two groups receive
3 and 7 populations. Positive shares must sum to one. Largest-remainder rounding
must give every group at least one population; very small positive shares can
therefore require a larger `populations` setting.

## Public configuration

`population_profiles` accepts dictionaries with these fields:

| Field | Default | Contract |
| --- | --- | --- |
| `name` | Required | A nonempty string, unique among groups. |
| `share` | Required | A finite positive fraction of all populations; all shares sum to one. |
| `afe` | `False` | Mark the sole generated-feature receiving profile when AFE is enabled. |
| `operator_affinity` | `None` | Local operator replacement matrices, overriding the global matrices. |
| `feature_affinity` | `None` | A local feature replacement matrix or a function returning one. |
| `forbidden_features` | `[]` | Original input names excluded from this profile. |
| `rnn_gpsr_seeding` | Global | Whether this group receives RNN-GPSR seeds; the global switch remains the master switch. |
| `rnn_gpsr_seed_fraction` | Global | Maximum seed fraction of each population's full capacity. |
| `rnn_gpsr_diversity_fraction` | Global | Structural-diversity share of the selected seed quota. |
| The 13 `weight_*` fields | Global effective weight | Nonnegative relative mutation weights. |
| `crossover_probability` | Global | Probability in `[0, 1]`. |
| `annealing`, `skip_mutation_failures` | Global | Boolean switches. |
| `alpha` | Global | Finite positive annealing scale. |
| `perturbation_factor` | Global | Finite nonnegative constant perturbation scale. |
| `probability_negate_constant` | Global | Constant sign-flip probability in `[0, 1]`. |
| `mutation_affinity` | Global | `"family"` or `"none"`. |
| `mutation_affinity_strength` | Global | Finite positive same-family operator weight. |
| `mutation_affinity_exploration` | Global | Uniform exploration mixture in `[0, 1]`. |

Each scalar override is independent: omitting it or setting it to `None` inherits
the already resolved global value. Explicit `0` and `False` remain effective.
Unspecified weights retain the global defaults, even when only one local weight
is supplied. Overrides do not modify global settings or sibling profiles.

The weight fields are `weight_add_node`, `weight_insert_node`,
`weight_delete_node`, `weight_do_nothing`, `weight_mutate_constant`,
`weight_mutate_operator`, `weight_mutate_feature`, `weight_swap_operands`,
`weight_rotate_tree`, `weight_randomize`, `weight_simplify`, `weight_optimize`
and `weight_backsolve`. Relative weights are still conditioned on legal
operations and the internal adaptive mechanism. If none remain available,
the attempt fails; `skip_mutation_failures` decides whether it replaces a member.
`TemplateExpression` does not support backsolve: its backsolve weight is
conditioned to zero, including when a profile supplies a positive value. A
weight cannot enable an operation unsupported by the expression representation.
`perturbation_factor=0` preserves the existing fixed minimum perturbation term;
use `weight_mutate_constant=0` to disable that mutation. The constant sign-flip
probability now follows its stated meaning: zero never flips and one always
flips, correcting the former reversed comparison in both global and local use.

```python
population_profiles = [
    {"name": "local", "share": 0.5, "weight_add_node": 0.0,
     "crossover_probability": 0.1, "annealing": False},
    {"name": "inherited", "share": 0.5},
]
```

Each entry defines a group, rather than one individual population. Group names
must be unique. `population_profiles=None` uses the global search configuration.
RNN overrides require `rnn_gpsr_seed_strategy="profile_diverse"`; see
[RNN-GPSR initialization](rnn_gpsr.md). Its global candidate and lightweight
evolution budgets are divided among active groups, not repeated for every group.
With AFE and profiles enabled, exactly one group must set `afe=True`; marking a
group while AFE is disabled is rejected.

The former top-level `population_profile_groups` and `afe_profile` parameters
have been removed. Rename the group list to `population_profiles` and put
`afe=True` on the former receiving group. A former per-population list must be
rewritten as groups with explicit shares; there is no implicit remainder group.

Removed profile fields are rejected: `id`, `role`,
`operator_preference_strength`, `mutation_weights`, `crossover_weights` and
`exploration_floor`. There are no algebraic, rational, periodic or other built-in
profile presets. To migrate old configuration, replace `id` with `name`, remove
the obsolete fields and supply the desired matrices explicitly. Changing a
profile requires a new search unless its effective configuration is unchanged.
Old Python checkpoints can replay predictions, but obsolete profile dictionaries
cannot resume search. Direct Julia serialized profiles from the old schema are
not supported by the new three-field `IslandProfile` schema.

## Affinity semantics

Rows identify the current source operator/feature; columns identify replacement
targets. Weights are relative, finite and nonnegative. Operator matrices match
configured operator order and must include every arity through the configured
maximum, including a `0 x 0` matrix for an empty arity. Each nonempty operator
row must retain a positive destination. Feature matrices are nonempty and square;
an all-zero legal feature row uses uniform fallback.

An explicit local matrix enables its corresponding replacement prior even when
`mutation_affinity="none"`. A feature override does not enable operator affinity,
and an operator override does not enable feature affinity. Missing ordinary
profile priors inherit the matching global matrix. The effective profile
`mutation_affinity` chooses its mode; a local strength rebuilds family weights
while preserving explicit global matrices. An explicit local operator matrix
has precedence over both.

The uniform exploration mixture uses the effective profile
`mutation_affinity_exploration`. Matrix priors do not themselves change genetic
operation weights. Zero affinity
weights are soft sampling preferences and do not forbid operators or migrants.
Use `forbidden_features` for hard input exclusion.

Without AFE, local feature matrices address the final search column order,
including any feature selection. With AFE, ordinary-profile matrices address
original input names/order before augmentation and selection, then project by
original identity. The selected AFE receiver's local matrix addresses final
search columns, including generated inputs.

A callable makes this practical when the final columns are not known in advance:

```python
import numpy as np

def choose_feature_prior(names):
    # names is an immutable tuple in the matrix's actual column order.
    weights = np.ones((len(names), len(names)))
    weights[:, names.index("x2")] = 5.0
    return weights
```

The callable is evaluated once per configured entry after preprocessing and must
return a valid matrix of the indicated size. Constructor parameters remain intact
for `get_params`, `set_params` and scikit-learn cloning. Use a top-level function
if the estimator must be pickled.

## AFE and migration

See [AFE profiles](afe_profiles.md). AFE requires exactly one receiving entry with
`afe=True`; this flag does not activate AFE by itself.

Ordinary `migration` has two channels: another population in the same Profile and
a population in a different Profile. `migration_intra_profile_weight=0.6` and
`migration_inter_profile_weight=0.4` select the channel by relative weight first,
then select a source population uniformly inside it. With A=3 and B=7 populations,
an A destination chooses its two A peers with total probability0.6 and the seven
B populations with total probability0.4. Group size does not multiply channel
weight. These are selection weights, not guaranteed fractions of copied members.

Both weights accept finite nonnegative numbers and support Profile overrides.
Missing/`None` inherits the global value; explicit zero disables that channel.
An enabled nonempty channel receives all selection probability if its alternative
is disabled or empty. Both zero means no ordinary migration. A singleton Profile
can receive through its inter channel. Without Profiles all peers are intra;
one population in total has no source. Both channels use the existing shared
`fraction_replaced` budget and candidate `migration_policy`.
An eligible source that has not yet published real candidates supplies no migrants;
temporary initialization/storage populations never act as donors.
Both `migration_policy` choices filter hard destination feature visibility;
`best_plus_novelty` additionally removes duplicate structures and prefers lower
cost representatives. HOF migration remains global and applies the same feature
visibility. A migrated individual subsequently follows the destination's priors.
The independent `hof_migration` switch still permits compatible global HOF
discoveries to enter any Profile. User/RNN seed injection is also separate from
ordinary population migration. Disable these separate channels when testing
ordinary migration isolation.

```python
model = MySRRegressor(
    populations=10,
    migration_intra_profile_weight=0.6,
    migration_inter_profile_weight=0.4,
    population_profiles=[
        {"name": "A", "share": 0.3, "migration_inter_profile_weight": 0.0},
        {"name": "B", "share": 0.7},
    ],
)
```

A receives ordinary migrants only from A; B inherits the global60/40 selection.
HOF migration keeps its independent global semantics and replacement fraction.
Changing resolved migration settings requires a new search (`warm_start=False`).
Omitted/`None` and explicit equal inherited values retain the same configuration
and can continue an existing search.

Global objectives, dimensional validity, complexity bounds and other expression
constraints still apply. Profile priors and additional migration paths do not
guarantee higher search quality.

## Semantic replacement overrides

Profiles also accept `semantic_backprop`, `weight_semantic_backprop` and
`weight_semantic_crossover`. The configuration mapping merges field by field
with global settings; omitted/None fields inherit and explicit zero weights
disable the corresponding operation. See [semantic backpropagation](semantic_backprop.md)
for library preparation, custom callbacks, defaults and supported representations.

## Optional formula proposals and precision selection

MySR 0.2.1 can propose formulas from the current training data and insert them
through `guesses`. Use this workflow with an ordinary scalar expression and
unweighted mean squared error. Pass numeric training arrays and the exact search
column names, in the same order. Specify the operator set and complexity bounds
used by the estimator. The planner's report shows the proposed formulas and their
training-fold checks.

The example uses two input columns named `phase` and `drive`, applies the
feature hints globally, and explicitly chooses the formula used for prediction.

```python
from mysr import MySRRegressor
from mysr.profile_compact_gaussian_guesses import plan_profile_compact_gaussian_guesses
from mysr.profile_feature_affinity import plan_profile_feature_affinity
from mysr.profile_selection import select_precise_profile_row

names = ["phase", "drive"]
unary = ["sin", "cos", "tanh", "exp"]
binary = ["+", "-", "*", "/"]
hints = {"oscillation": {"features": ["phase"], "operators": ["sin", "cos"]}}
groups = [
    {"name": "oscillation", "share": 0.5, "features": ["phase"]},
    {"name": "general", "share": 0.5},
]
pooled, local, affinity_report = plan_profile_feature_affinity(names, groups=groups)
guesses, proposal_report = plan_profile_compact_gaussian_guesses(
    X_train, y_train, names, groups=hints, unary_operators=unary,
    binary_operators=binary, grouped=False, maxsize=38, maxdepth=13,
)
model = MySRRegressor(
    binary_operators=binary, unary_operators=unary, maxsize=38, maxdepth=13,
    guesses=guesses,
)
model.fit(X_train, y_train, variable_names=names, feature_affinity=pooled.tolist())

equations = model.equations_
label = select_precise_profile_row(equations, y_train, selected_row=model.get_best().name)
position = equations.index.get_loc(label)
formula = model.get_best(index=position)["equation"]
prediction = model.predict(X_new, index=position)
```

For a grouped run, call the planner with `grouped=True` and supply
`population_profiles` in the estimator. Use each group's `name`, `share`, and
`feature_affinity=local[name].tolist()` as its profile fields. Other priors can
use the same global or per-profile options described above. When adding
dimensional rules or nested constraints, pass only guesses that satisfy those
rules. MySR raises an error if a supplied guess violates the search constraints.

Precision selection uses the archived training losses. When candidates reach
MSE at most `1e-18 * var(y_train)`, it chooses the simplest among them,
breaking ties by loss. Otherwise it uses the profile selector's ordinary
training-loss tolerance. Pass the returned position explicitly to subsequent
calls that need that same equation.
