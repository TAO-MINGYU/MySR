# AFE and user-defined profiles

The FEAT-like engine's `max_seed_nodes` limits generated-feature seeds. Raw
variables remain in every downstream regression and search input; they do not
consume the generated singleton proposal budget. Tight budgets can therefore
evaluate nonlinear features even when the raw input has more columns than
the seed limit. This does not guarantee that the bounded proposal set covers
every useful expression or input column.

`FEATEngineConfig.seed_layout="balanced"` explicitly mixes raw/unary products
such as `sin(x0)*x1` into that bounded library. It keeps atomic seeds and
interleaves two such products with one legacy compound. The default is
`"legacy"`, preserving the existing library and random draws. An unavailable
multiplication/unary grammar, insufficient depth, or unsupported products use
the legacy library; the FEAT report's `seed_layout` record describes the actual
policy and mixed seed counts. This heuristic uses only input columns and the
configured vocabulary. Both layouts now stream base candidates in the original order and preserve
random-padding draws, avoiding construction of unused quadratic pools. Extra
products are also generated lazily. Candidate evaluation can still grow with
input width or rejected nodes. Selection, domain,
dimension and expanded-complexity checks remain in force. Compare policies on
independent validation data within the full preparation and search budget.

`seed_layout="round_robin"` is a separate explicit policy for tight libraries
with more input columns. It visits all eligible unary inputs at one cyclic
raw-partner offset before moving to the next offset, using the same atomic
seeds and two-products/one-compound schedule as `balanced`. This improves input
coverage in a short prefix; it does not cover every pair at a fixed small cap.
Both policies exclude deterministic same-column raw/unary products; mutation
can still construct them. Check the actual seed-layout report and generation
counts, and compare policies on independent validation problems. The default
and existing `balanced` ordering are unchanged.

`FEATEngineConfig.evolution_reserve` can explicitly reserve candidate evaluations
for evolution within the existing `max_evaluations` budget. Its default is 0,
preserving the old allocation and reports. For example, reserve 16 out of 64 to
limit all initialization, including residual beam work, to 48. The reserve must
be a nonnegative integer leaving at least `population_size` initial evaluations.
Evolution may also use unused initialization budget; the reserve is not a cap on
its work or a guarantee of useful new offspring or a requested generation count.
Check the optional `evaluation_allocation` record: initialization/evolution
counts, unused reserve and remaining budget count unique FEAT candidates, not
all physical work or CPU time. A nonzero reserve can trade useful initial
combinations for mutations, so compare the complete fit and validation outcome.

Raw variables remain available as operands inside a generated-feature mutation.
For example, a `sin(x0)` subtree can combine with raw `x1`; noncommutative
operators can use the raw operand on either side. These operands are created on
demand and do not occupy generated seed slots or become duplicate standalone
feature proposals. Existing depth, domain and dimensional checks still apply.

FEAT can also prepare one sparse initial expression with `seed_search=True`
and a positive `seed_max_terms` budget (default 3) in `FEATEngineConfig`. Both
automatic feature engineering and its FEAT engine must be enabled. The option
defaults to `False`; it adds no seed preparation to the ordinary AFE workflow.
The formula uses raw inputs and selected generated columns at their expanded
complexities. It is selected using the engine's private training/construction
rows, checked against its independent internal validation threshold, and then
refitted on the full training set. It does not read external validation or test
data. The native backend checks vocabulary, complexity, depth and finite
predictions before the initial expression enters normal true-loss evaluation.

This initialization currently applies to ordinary empirical real single-output
searches without explicit `guesses`, RNN seeding or population profiles. Existing
initialization choices take priority. Check
`feature_engineering_report_["search_initialization"]` for an accepted seed or
the reason it was skipped, including removed features or incompatible native
constraints. The record retains preparation time and successful linear-solve
and preview counts; these are incomplete physical-work counters. Include all
preparation in the total fit budget. A good internal proxy is not evidence that
the resulting symbolic search improves validation quality.

Nonfinite internal validation or baseline metrics reject an automatic seed
before its full-training refit. The diagnostic record stores unavailable metric
values as `None` (JSON `null`) and retains the reason for rejection.

When `auto_feature_engineering=True` and profiles are configured, mark exactly one
receiving group with `afe=True` inside `population_profiles`:

```python
population_profiles = [
    {"name": "raw_search", "share": 0.6},
    {"name": "my_generated_search", "share": 0.4, "afe": True},
]
# MySRRegressor(..., auto_feature_engineering=True,
#               population_profiles=population_profiles)
```

Names are freely chosen. The optional `afe` field defaults to `False`; it marks
a receiver and does not enable feature generation. AFE without profiles needs
no receiver. Non-boolean flags, multiple receivers and `afe=True` while AFE is
disabled are rejected. There is no reserved `AFE` name or `role`. The receiver
can reference legal original inputs and generated columns from either enabled
feature engine. Other groups use original inputs only.

The receiver defaults to uniform legal feature sampling and ignores global raw
feature affinity. It can override uniform replacement sampling with its own
`feature_affinity` matrix or matrix-building function. Its matrix addresses final
search names/order; a builder receives those names after augmentation and feature
selection. No generated-feature weights are invented. An explicit local prior
also works when global `mutation_affinity="none"`. Random new leaves remain
uniform over legal variables; affinity controls feature replacement.

Ordinary profiles may each override global `feature_affinity`. All profiles, including the receiver, also support the independent scalar search
overrides documented in [population profiles](population_profiles.md). Omitted
or `None` scalar fields inherit global values; these settings never widen the
hard feature scope.

In joint AFE mode,
ordinary local matrices and the global matrix address the original input names
and order; weights project into selected raw inputs without renumbering the
expression's shared column identifiers. Ordinary builders receive original names.
Without AFE, the existing final-search-column matrix contract applies.

Every profile may set `forbidden_features=["x3"]`, using original input names.
This removes that input and all generated features depending on it. Unknown
names are rejected and every profile must retain at least one legal variable
after feature selection. Profile names must be unique.

Scope checks cover initialization, dimensional proposals, mutation, constraints,
parents, survival, seed injection, saved populations and migration. Ordinary
population migration chooses weighted intra/inter-Profile source channels. Both
migration policies continue to check feature
visibility. The separate global HOF and seed channels also enforce this
restriction, so ordinary profiles cannot receive expressions referencing generated
columns. Legal discoveries remain in the shared HOF.

The RNN-GPSR `profile_diverse` strategy allocates its existing total budget across
active Profiles and builds candidates under each destination's scope. Only the
receiver may use generated columns. The `legacy` strategy builds its shared pool
using the selected receiving Profile. Injection rechecks destination visibility
in both strategies; see [RNN-GPSR initialization](rnn_gpsr.md). If no features
are generated, the receiver keeps its configured share and searches legal raw
inputs. AFE without profiles requires no receiver. Prediction still replays the
fitted feature definitions. Existing AFE restrictions on warm start,
weighted/uncertainty fitting remain. The Python frontend supports ordinary
numeric values; custom-value TypeSpec configuration is available only in Julia.

The fitted AFE report contains `profile_feature_scope`, including
`available_features` and `uniform_feature_sampling` for every profile. Uniform
replacement priors do not imply equal final feature use or equal learned RNN
proposal probabilities.

Template scope follows dataset-column argument bindings, including fixed combiner
references. Direct reversed bindings project feature affinity into local argument
order. Composite bindings have no automatic affinity aggregation rule and reject
non-null feature affinity. Template parameters are separate from input features.
These rules neither expand generated features into editable Julia subtrees nor
turn operator affinity into a hard operator allowlist.


### Training-only screened seeds

`feat_engine.seed_layout="screened"` explicitly ranks grammar-derived raw/unary
products using the private training split's raw Ridge residual. It includes
same-column products and eligible deeper unary expressions. The existing raw
baseline fit is reused; one additional training prediction is made, with no
additional regression fit. Construction/validation targets are not used for
this ranking. Full FEAT candidate evaluation and acceptance still use their
existing separate splits; native search still evaluates actual loss.

The positive integer `seed_screen_budget` defaults to 256 and bounds product
attempts, including rejected products. These correlation proxies and the extra
training prediction are additional work outside `max_evaluations`; include all
preparation in total fit cost. The cyclic bounded prefix does not enumerate
every pair for wide data. Ranking does not guarantee the best candidate or a
benefit on every problem. The default remains `seed_layout="legacy"`.

Atomic seeds are retained; ranked products and legacy compounds share remaining
slots in a two-to-one order. Depth, numerical support, dimensions and expanded
complexity checks remain applicable. Unavailable grammar, slots or an inactive
training residual retain the legacy library. Inspect the actual `seed_layout`
report, its fallback reason and `screening` counters;
`physical_work_complete=False` records that these are not total physical work.


### Bounded numerical support reuse

FEAT reuses numerical feature values and their intermediate-domain validity
masks while fitting. Reuse is limited to immutable node identity and the three
owned private-split input arrays. The cache retains object references to avoid
ID reuse and does not use rounded expression signatures. External inputs and
post-fit calls are recomputed; no cache state enters prediction or checkpoints.

The numeric payload is capped at 8 MiB per FEAT fit; dictionary/reference
bookkeeping is additional. Once full, uncached nodes are computed normally.
Storage is cleared on success, disabled fits and exceptions. This changes
preparation work, with the same numerical support, scores, candidates and search
budgets. A local matrix-replay speedup is not evidence of whole-search speedup.


### Exact floating-point feature identities and expressions

Constants and power exponents retain the old compact token when it round-trips
to the same Float64 value; otherwise the shortest lossless representation is
used. Negative zero is emitted as `-0.0` so executable literals retain its sign.
This prevents close numerical candidates from sharing a rounded signature and
keeps rendered expressions consistent with the stored numerical tree.

Variable-only trees and ordinary exact compact tokens keep their identifiers.
Previously rounded constants/exponents and negative-zero labels may change in
newly generated metadata. Existing trusted pickles retain their numeric node
values and saved metadata strings; old reports are not silently rewritten. AFE
prediction already replays stored nodes, and native search receives augmented
columns. Do not interpret corrected rendering as measured GP accuracy/speed.


### Bounded periodic feature parameters

`feature_engineering_config["feat_engine"]["parameterized_trig_budget"]` is an
opt-in non-negative integer, default `0`. A positive value bounds additional
small projection solves, including finite-difference probes, while proposing
at most two `sin(frequency*x + phase)` atoms. This requires `sin`, `add`, `mul`
and `max_depth >= 3`; it fits only private training rows and selects columns
and refinements on construction rows. Ordinary FEAT validation, dimensions,
full-row support and expanded complexity still apply. The probe skips
underdetermined projections; standardized frequencies are bounded to
`[0.125, 8]`, so coverage and globally optimal parameters are not guaranteed.

Inspect `engine_reports["feat"]["periodic_parameter_search"]`. Its additional
work is separate from `max_evaluations` and must be included in total CPU time.
The feature count and existing seed/evaluation budgets remain bounded. This is
not general constant optimization or a search over arbitrary affine mixtures
of variables. The default path and its reports remain unchanged when disabled.

`complexity_tiebreak` contributes an additive complexity cost to normalized
validation error during FEAT selection. A positive value can favor a shorter
approximation over a more accurate expression. For a declared noise-free
precision target, comparing `0.0` is reasonable on development data; preserve
the protocol's selection rule for formal comparisons.


### Optional two-input periodic phases

`FEATEngineConfig.parameterized_trig_pair_budget=0` disables this development
option. A positive budget (for example1024) attempts one `sin(a*x_i+b*x_j+phase)`
atom; set `max_depth>=4`, include `sin`, `add`, `mul`, and provide at least two
dimensionally eligible nonconstant inputs. Existing univariate parameter work
has its own independent `parameterized_trig_budget` and remains unchanged.
All small projection attempts, including finite differences, count toward the
pair budget. Training rows rank a bounded grid and refine at most three pairs;
construction rows choose the result, then ordinary FEAT validation applies.
Only completed pair grids are candidates; partial enumeration and budget exits
are reported. Inputs use private-training standardization, std threshold1e-10,
first standardized frequency bounds[.125,8] and second[-8,8]. This is one bounded
two-input atom, not arbitrary multivariate periodic discovery. Check
`periodic_pair_parameter_search`, actual solve counts, support and skip reasons;
include the extra preparation in the full fit budget. Default reports and RNG
are unchanged when disabled. Public native search benefit is still unproven.

### Optional nonperiodic feature parameters

`FEATEngineConfig.parameterized_curve_budget` is a non-negative integer,
default `0`. A positive value, such as `512`, proposes at most two
`exp(a*x+b)` or `1/(a*x+b)` atoms using private training and construction rows.
Enable the corresponding `exp` or `reciprocal` vocabulary, include `add` and
`mul`, and set `max_depth>=3`. Inputs must support dimensionless scalar offsets;
the engine does not infer units for fitted float constants. Original inputs
remain available. Full-training support, dimensions, expanded complexity and
ordinary internal FEAT validation still decide whether a proposal is accepted.

The bounded search retains a small family-diverse set of one-atom prefixes
before jointly refining two-atom candidates. It allows at most one atom of each
family per input column. Standardized exponential rates lie in `[-8,8]`;
reciprocal poles are outside the private-training/construction interval, with
standardized distance in `[0.02,16]`. These bounds and the finite candidate
budget do not guarantee the best formula or parameter values.

Inspect `engine_reports["feat"]["curve_parameter_search"]`, including
`small_projection_solves`, `failed_projection_attempts`, `budget_exhausted`,
`refinement_candidates`, `supported_nodes` and skip reasons. Every small
projection attempt, including optimizer finite differences and failures,
counts toward this extra budget. It is separate from `max_evaluations` and
from the periodic budgets; include all preparation in full fit CPU time.
The selected engineering-feature parameters remain fixed during downstream
native search. `seed_search=True` can use accepted atoms through the existing
initialization policy and its compatibility checks.

Independent component probes cover single/two exponentials, left/right
reciprocal poles, mixed families, noise, input scaling and a late relevant
column. They are component evidence; actual native-search quality and full fit
cost still require a matched small comparison. This optional development
feature is not a formal benchmark result or a default recommendation.

The opt-in nonperiodic curve search preserves a jointly fitted pair after
support checks and seed-library truncation. FEAT scores that pair using one
existing initialization slot before singleton ranking, then applies its usual
construction and internal validation gates. The total FEAT evaluation budget
and evolution reserve remain unchanged. This does not guarantee recovery or
a performance gain for arbitrary tasks.


## G88 candidate: selected log-scale refit on all training rows

Explicit log_abs curve families with seed_search and a selected log/raw modulation head can refit the log argument scale after internal structure selection. The learned pole, feature cost and structure remain fixed. An additional full-training linear solve is reported; finite-scale, replay-identity and training-loss guards preserve the original graph on rejection. Final feature nodes, expressions, bundles, metadata and native training columns must use the same accepted graph. Internal validation scores retain their pre-refit scope. Legacy None/exp/reciprocal behavior is retained. Candidate source/native validation is pending; private component evidence does not establish whole-fit speedup or benchmark superiority.


## G94 candidate: bounded joint log feature groups

For explicitly selected `log_abs` curve families, compare the supplied curve/modulator
group (and each existing pair background) alongside the unchanged greedy prefixes.
The curve, sparse FEAT proxy and native initializer use private construction rows
for selection and training rows for all coefficients. At most32 supplied groups
per head are accepted; duplicates, term limits and expanded costs are checked.
Extra successful solves, failures, invalid predictions, reused prefixes and
skipped groups are reported separately. The original nonlinear search schedule
and None/exp/reciprocal paths retain their existing policy. No pole refit is added.

G91 identified a greedy omission; G93 recovered that known training regression.
G92's two new tasks had identical predictions and no extra measured gain.
G85/G88 native quality rejections remain retained. Actual G94 source/native
validation is pending; this is an unadopted candidate, not a general recommendation.


## G98 candidate: bounded full-training log-pole refinement

Explicit log_abs family initialization can refine one learned outside-domain pole
after structure selection, the internal gate and full-training gauge refit. The
family, raw column, modulator, background, side, feature count and expanded cost
remain fixed. At most32 additional projection attempts fit within the remaining
configured curve budget; completed linear solves and failed attempts are retained.
The new immutable graph, bundles, metadata, training matrix and head must agree.
Finite-domain, graph-cost, compact-identity and training-loss guards retain the
previous graph on rejection. Internal selection metrics retain their pre-refit scope.

G97 two fresh noisy components, using the full public RNG contract, reduced
validation MSE by about53% and30% with two shared FEAT fits. This admits source
investigation only. G96 native noisy rejection and G95's lack of noisy benefit
remain retained. Current source/native qualification is pending; this is not an
installed release, default recommendation or PySR/six-method superiority result.

For ordinary full fit, the frontend draws the Julia seed before drawing the AFE
seed and adding the FEAT offset. A direct private preparation call with an untouched
RandomState therefore uses a different engineering seed. Match the actual caller
state and verify the stored engine seed; do not change production RNG consumption
just to match a component experiment. Other preprocessing configurations require
their own source/runtime check.


## G101 candidate: generic supplied groups for sparse affine bundles

The explicit sparse_affine proxy now compares the complete supplied generated
bundle for all operator families. Its initializer uses the same objective.
Conditional curve/modulator candidates can retain the curve pair and one existing
pair background for exp/reciprocal as well as logs. Groups remain bounded by
existing term/expanded-cost constraints and32 supplied groups per head; actual
solves, failures, skips and reused prefixes are reported. No new shape/grid search
or public parameter is added. Default AFE remains off and default ridge behavior
is retained; enabled sparse-affine/interaction searches may select different bundles.

G100 new non-log component evidence: exponential predictions unchanged; a noisy
reciprocal initializer NRMSE .120072 to.025080 under the same32FEAT/512curve/cost30.
This is source-integration evidence only, not full MySR/PySR superiority. The
original final-JSON infrastructure error was recovered from saved predictions
without repeating fits. Current qualified reference remainsG98 pending source
and real native evidence. Use the source fingerprints and enhanced inventory,
not the historical lab policy's G47 source header.


### Unreleased reciprocal modulation candidate

The conditional reciprocal path retains the original dense candidate and up to
two already-scored alternative modulators for construction-based sparse selection.
Additional construction prediction vectors and sparse solves are reported separately.
After a sparse initialization passes its internal gate, a supported reciprocal pair
can receive at most32 full-training pole projections within the remaining configured
curve budget. The selected terms, pole side, expanded complexity and depth are fixed;
unsafe or worse results preserve the original graph and retain attempted-work counts.
This changes explicitly enabled feature-search behavior without a new API or default.
Current component evidence does not qualify whole-search quality or speed.
