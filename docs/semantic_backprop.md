# Semantic mutation, backsolve and crossover

`MySRRegressor` exposes `semantic_backprop`, `weight_semantic_backprop` and
`weight_semantic_crossover`. Both new weights default to zero. The existing
`weight_backsolve` remains independent and also uses this library configuration.
Without effective semantic overrides, the existing default search path and
serialized options remain unchanged.

```python
model = MySRRegressor(
    binary_operators=["+", "*"],
    semantic_backprop={
        "mutation_strategy": "library",
        "library": ["x0", "x0*x0"],
        "max_library_size": 100,
    },
    weight_semantic_backprop=0.1,
    weight_semantic_crossover=0.2,
    populations=4,
    population_profiles=[
        {"name": "inherited", "share": 0.5},
        {"name": "custom", "share": 0.5,
         "semantic_backprop": {"library": ["x0*x0 + 1"], "top_k": 0},
         "weight_semantic_backprop": 0.0},
    ],
)
```

Each profile inherits the global configuration field by field. Omitted fields
and `None` inherit; an explicit empty `library` clears inherited user terms,
and zero weights disable their operation. `fitter="builtin"` or
`library_builder="builtin"` resets an inherited user callback. A local library
list replaces the global user list, while `library_mode` controls its relationship
to automatic terms. Configuration inputs are copied during normalization.

| Configuration field | Default | Meaning |
| --- | --- | --- |
| `mutation_strategy` | `"constant"` | `"constant"` uses the existing median target replacement; `"library"` fits from the candidate library. |
| `library` | `None` | Expression strings in final search-column names; no precomputed data values are required. |
| `library_mode` | `"extend"` | `"extend"` adds automatic terms; `"replace"` uses only user terms and builder output. |
| `library_builder` | `None` | Julia source `ctx -> ["x0", ...]`; invoked in the active event's context. |
| `fitter` | `None` | Julia source `(target, library, ctx) -> expression`; overrides replacement selection/fitting. |
| `max_library_size` | `500` | Positive bound on retained library terms. User terms have first priority. |
| `top_k` | `10` | Number of current-population members supplying dynamic subtrees; zero disables that source. |
| `lambda_` | `0.01` | Nonnegative sparsification threshold for built-in sparse fitting. |
| `max_iter` | `10` | Positive iteration limit for built-in sparse fitting. |

The automatic library contains constant one, legal input features and subtrees
from the best current-population members. Semantic crossover additionally uses
the other parent's subtrees. Terms are copied, deduplicated and evaluated on the
active dataset after AFE/feature selection. Invalid numerical terms and forbidden
features are excluded. Each event owns its library values; no mutable library or
replacement statistics are shared across populations, profiles or fits.

The built-in semantic mutation keeps its existing constant replacement unless
`mutation_strategy="library"` or a custom fitter is supplied. Backsolve retains
its existing automatic-library/STLSQ behavior with the default configuration.
Configured backsolve uses the same library and sparse-fitting settings. The
fitter sees inverse targets, `library.terms` and `library.evaluated_terms`;
`ctx` provides `operation`, `dataset`, `options`, `rng`, `variable_names`,
`recipient`, `donor`, `population`, `curmaxsize` and
`candidate_valid(expression_node)`. Callback population and parent expressions
are owned copies. Treat the dataset and configuration as read-only inputs.

```python
semantic_backprop = {
    "library_builder": 'ctx -> [string(ctx.variable_names[1], "*", ctx.variable_names[1])]',
    "fitter": """(target, library, ctx) -> begin
        isempty(library.terms) && return nothing
        errors = [sum(abs2, library.evaluated_terms[:, i] .- target)
                  for i in axes(library.evaluated_terms, 2)]
        copy(library.terms[argmin(errors)])
    end""",
}
```

Returned expressions may be strings or nodes/ordinary expressions of the active
numeric type. Returning `nothing` declines the custom proposal. Returned terms
are copied and must pass final size, feature, exponent and dimension checks.
Callbacks are Julia anonymous function source, not Python callables; their source
is retained in checkpoints and compiled independently in a fresh process or
worker. Use `ctx.rng` for callback randomness.

Built-in semantic crossover back-propagates each recipient's target, then picks
the closest legal donor/library candidate; it builds two children independently.
Other crossover kinds remain available, and `weight_semantic_crossover` is a
relative kind weight inside the existing crossover event probability.

Inverse-semantic operations currently support ordinary non-sharing expressions
with at most binary nodes. Template combine functions and shared graphs lack
the required inverse contract; unsupported semantic moves are conditioned out.
Profile overrides never widen operator, feature, dimensional or expression
constraints. Changes in effective semantic configuration reject warm continuation;
start a new search with `warm_start=False` while old predictions remain available.

For semi-theoretical expressions, configured semantic operations preserve the
protected outer coefficient and include its scale when computing inverse targets.
Their proposals still pass the complete expression's dimensional constraints.
