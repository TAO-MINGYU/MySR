# RNN-GPSR initialization

RNN-GPSR proposes expressions before the formal symbolic search. Enable it with
`rnn_gpsr_seeding=True`; the default remains `False`. The optional `rnn` package
extra supplies PyTorch. MySRCore evaluates candidates with the active objective
and checks their legality before they enter a population.

```python
model = MySRRegressor(
    rnn_gpsr_seeding=True,
    rnn_gpsr_seed_strategy="profile_diverse",
    rnn_gpsr_seed_fraction=0.5,
    rnn_gpsr_diversity_fraction=0.25,
    population_profiles=[
        {"name": "general", "share": 0.5},
        {"name": "specialized", "share": 0.5,
         "forbidden_features": ["x2"],
         "rnn_gpsr_seed_fraction": 0.25},
    ],
)
```

The current default for `rnn_gpsr_seed_strategy` is `"legacy"`. The two strategies are:

| Strategy | Behavior |
| --- | --- |
| `"profile_diverse"` | Allocate the existing total budget to active Profile demand, retain evaluated members and their constants, and inject legal, distinct expressions with a quality/diversity balance. |
| `"legacy"` | Preserve the former shared-pool, recurrent-training and rotating-copy initialization for reproduction. |

`"profile_diverse"` is experimental and opt-in. In the matched 0.2.3 empirical
benchmark, the updated initializer increased useful subexpression injections
from 6/54 to 29/54. Final formula recovery moved from 30/54 to 31/54, and
recovery with AFE enabled moved from 9/18 to 10/18. These measurements support
the seed-quality improvement and leave the downstream recovery gain uncertain.
Full-run reproducibility remains a limitation.

For empirical search, the initializer can fit complementary short terms on
training data and offer legal expressions to the existing population seed
selector. When AFE is enabled, an expression can use a generated column in an
eligible destination and is scored with that column's configured complexity.
With explicit Profiles, only the receiving Profile can use engineered columns.

## Profile reception

Each Profile can override `rnn_gpsr_seeding`, `rnn_gpsr_seed_fraction` and
`rnn_gpsr_diversity_fraction`. Missing fields and `None` inherit the global value;
explicit `False` and zero take effect. The global seeding switch is the master
switch: a local `True` cannot enable RNN initialization while it is off globally.
Local overrides require the `profile_diverse` strategy.

Under `"profile_diverse"`, the seed fraction is an upper bound relative to the
whole destination population,
not its remaining free capacity. User guesses have priority. For a population of
40 with fraction 0.5, at most 20 RNN-GPSR members are injected, subject to space
left by guesses and the number of distinct legal candidates. Missing candidates
leave the original random members in place; they are not filled by repeatedly
copying the same expression. Different populations may share good candidates.
The legacy strategy rotates through its shared pool and may repeat candidates
when the pool is too small.

The diversity fraction reserves part of the selected quota for structural
variety, after retaining the best candidate and cost-ranked elites. Zero selects
by cost with exact duplicates removed. Structural distance is a heuristic over
expression structure and feature use; it is not an information-theoretic
optimality guarantee.

Each output has separate evaluated members and costs. Each active Profile uses
its own search settings and hard feature scope. Compatible candidates can be
shared only under the destination checks and evaluation budget. Operator and
feature affinity remain soft preferences, not rejection rules.

With AFE, only the Profile marked `afe=True` may reference generated columns.
Other Profiles can still receive seeds using their legal raw columns. Banning a
raw feature also bans generated columns depending on it. Feature selection runs
before this stage; RNN initialization uses the columns retained for search.

## Budgets and retained members

The existing controls retain their total-budget meaning:

| Control | Default | Meaning |
| --- | --- | --- |
| `rnn_gpsr_candidate_count` | 160 | Bootstrap candidate evaluation slots per output. |
| `rnn_gpsr_proposal_count` | 160 | Proposal slots per configured lightweight population and round, shared among active Profiles. |
| `rnn_gpsr_rounds` | 3 | Proposal/evolution/feedback rounds. |
| `rnn_gpsr_populations` | 1 | Total lightweight population slots per round. |
| `rnn_gpsr_population_size` | 8 | Members in each lightweight population. |
| `rnn_gpsr_niterations` | 1 | Iterations per lightweight population. |
| `rnn_gpsr_ncycles_per_iteration` | `None`, resolving to 4 | Evolution cycles per lightweight iteration. |
| `rnn_gpsr_feedback_fraction` | 0.2 | Fraction of lightweight results available for feedback. |
| `rnn_gpsr_quality_gate` | `True` | Evaluate random controls and protect their candidate quality during selection. |
| `rnn_gpsr_maxsize` | `None` | Initialization complexity ceiling, resolving to `min(maxsize, 7)`. |

Adding Profiles divides these totals; it does not give every Profile a complete
additional budget. Very small allocations can skip neural training or lightweight
evolution. Fewer than eight distinct finite training structures cause an explicit
fallback, rather than duplicated rows presented as independent evidence.

In MySR 0.2.3, a destination Profile orders compatible shared archive members
once per round when a proposal slot needs filling. The destination tracks
the exact keys it has received. Candidate order, destination legality,
native rescoring and the existing random fallback follow the same rules.

The bounded archive retains real evaluated bootstrap, proposal, control and
evolution members. Replaying a known structure can therefore preserve its best
observed constants. The RNN learns structures; it does not predict those numeric
constants. Seeds from the archive must not all be interpreted as novel neural
discoveries.

For the new strategy, identical token structures contribute one quality target
and cannot occur on both sides of the training/validation split. Grammar and
feature masks also apply to entropy regularization. The existing `rnn_*` model,
training and sampling controls remain available. `rnn_gpsr_cycles` remains a
deprecated compatibility alias for `rnn_gpsr_ncycles_per_iteration`; explicit
conflicting values are rejected.

## Continuation and evidence

Initialization runs only for a new search. Continuing an existing population
does not run the generator or inject seeds again. Changing effective RNN/Profile
initialization settings during warm continuation requires a fresh fit. Old
checkpoints without a strategy field retain the legacy interpretation.

Inspect `rnn_gpsr_diagnostics_` for neural training, sampling and fallback records.
Under `"profile_diverse"`, `rnn_gpsr_initialization_report_` provides backend
quality-gate, archive and population-injection records. These reports distinguish
requested and injected counts,
Profile coverage, uniqueness and shortfalls; they do not imply that a neural
proposal outperformed a random control. Evaluate initialization quality and
downstream search under matching seeds, objectives and total budgets before
making performance claims.

Budget slots and report evaluation fields follow the backend's existing
accounting. They are not a complete count of physical loss-function calls:
constant-optimizer baselines and gradient calculations can perform additional
calls, and worker results may have executed before the controller consumes them.
Comparisons requiring a strict objective-call budget must measure that work
separately and use only results available within the common measured budget.
