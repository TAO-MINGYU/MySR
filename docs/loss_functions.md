# Loss functions

Use `loss_preset` for a built-in loss, or `loss_function` for a custom Julia
objective. These are the two frontend choices. `loss_preset` keeps its existing
name; there is no `preset_loss` keyword.

```python
from mysr import MySRRegressor

model = MySRRegressor(loss_preset="huber", robust_delta=1.0)
```

The presets are `default` (mean squared error without uncertainty), `l1`, `l2`,
`huber`, `pseudo_huber`, `log_cosh`, `gaussian_nll`,
`asymmetric_gaussian_nll`, `asymmetric_huber`, `asymmetric_pseudo_huber` and
`asymmetric_student_t_nll`. Gaussian likelihood requires
`uncertainty_mode="symmetry"` and `fit(..., sigma=...)`. Asymmetric presets
require `uncertainty_mode="asymmetry"` and both `sigma_minus` and `sigma_plus`.
The default preset with asymmetric uncertainty uses asymmetric Gaussian NLL.
Likelihood losses can be negative: set `loss_scale="linear"`.

## One custom entry

`loss_function` is Julia source returning a function. Its arguments are the full
expression, the dataset and search options; it returns one scalar loss.
The same contract handles ordinary expressions and `TemplateExpressionSpec`,
including template parameters. Define the per-observation formula and its
aggregation together:

```python
model = MySRRegressor(
    loss_function="""
    function custom_loss(expression, dataset, options)
        prediction, valid = eval_tree_array(expression, dataset.X, options)
        valid || return Inf
        errors = abs.(prediction .- dataset.y).^3
        if dataset.weights === nothing
            return sum(errors) / dataset.n
        end
        return sum(errors .* dataset.weights) / sum(dataset.weights)
    end
    """,
)
```

Change the `errors` expression to design a different pointwise loss. You may
also change the aggregation, inspect the expression, or add regularization
before returning the scalar. Weights supplied to `fit` are available as
`dataset.weights`; the custom objective must apply them explicitly. The
prediction and target are vectors, and `dataset.X` stores features in rows.
Use `get_tree(expression)` if node-level operations are needed for an ordinary
expression. Keep the complete expression when evaluating templates.

Three-argument callbacks receive the current dataset, including its subset when
batching is active. Alternatively, define
`custom_loss(expression, dataset, options, idx)`: this receives the full dataset
and either batch indices or `nothing` for full-data evaluation. Subset `X`, `y`
and any weights consistently. Returning `Inf` for invalid evaluations prevents
those candidates from being accepted.

The default `loss_preset="default"` allows a custom loss. A non-default preset
or measurement uncertainty cannot be combined with a custom loss. Custom
objectives require `loss_scale="linear"` when their values may be negative.
Epsilon-lexicase selection falls back to tournament selection because a general
scalar objective cannot be split into per-observation losses automatically;
`parent_selection_diagnostic_` reports `custom_expression_loss`.

## Migration

`elementwise_loss`, `loss_function_expression` and the old aliases `loss` and
`full_objective` are removed, including explicit `None` values. Move pointwise
formulas into the aggregate callback above. Rename former
`loss_function_expression` callbacks to `loss_function`. Former `loss_function`
callbacks now receive a full expression: call `get_tree` explicitly if their
implementation requires an inner node.

Loading old numeric checkpoints privately converts saved loss source to the
new contract, including weighted pointwise losses and former node callbacks.
This does not restore removed constructor or `from_file` keywords. Prefer named
Julia functions for fresh-process checkpoint replay.
