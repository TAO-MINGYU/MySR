# Formula types and fit-time dimensions

`formula_type` selects the dimensional contract. The `fit` arguments
`X_dimensions` and `y_dimensions` supply the input and target dimensions for
that contract. Names in `variable_names` do not infer dimensions.

| `formula_type` | Required fit metadata | Search contract |
| --- | --- | --- |
| `"empirical"` | Neither is required | No hard dimensional rejection. |
| `"theoretical"` | Both | Internal operations must be dimensionally valid and the expression output must match the target dimension. |
| `"semi_theoretical"` | Both | Internal operations must be dimensionally valid; one fitted outer coefficient gives the public expression `C_dim * f` the target dimension. |

When generating a theoretical expression, MySR samples among visible inputs
with the target dimension and also tries short combinations of allowed inputs
and operators. For a target speed, for example, it can propose a measured
speed or a distance divided by a duration. If random proposals miss the target
and no input matches directly, it searches for a short legal expression.

A fresh single-output search with unweighted squared loss can also use a
training-derived initial expression. MySR constructs short dimensionless
coordinates from positive inputs, fits combinations with a carrier, and checks
the resulting tree on the original inputs. When this first expression still
has substantial residual error, a bounded second pass can fit a sparse
numerator and denominator jointly. It uses the remaining initialization
evaluation allowance and a fraction of any configured wall-clock limit. If
residual error persists, an enabled exponential or square root can also be
fitted after division by a short factor. The factor can share inputs with the
carrier. A remaining residual can use three-factor products and quotients as
carriers or dimensionless coordinates, alongside dimensionless input columns.
These proposals share the same initialization budget. This initialization applies to the
ordinary expression type with 2–12 inputs and at least 32 training observations,
when addition, multiplication and division are available. Explicit guesses,
population profiles and RNN seeding use their existing initialization paths.

Semi-theoretical mode requires constant optimization and multiplication in the
operator set. Internal fitted constants remain dimensionless; `C_dim` supplies
the difference between the internal expression dimension and the target.

```python
model = MySRRegressor(formula_type="theoretical")
model.fit(
    X,
    y,
    variable_names=["distance", "duration"],
    X_dimensions=[{"length": 1}, {"time": 1}],
    y_dimensions={"length": 1, "time": -1},
)
```

Provide one `X_dimensions` specification per original input column, in column
order. A specification is a mapping or a numeric seven-component exponent
vector in the order `length, mass, time, current, temperature, luminosity,
amount`. Omitted mapping exponents are zero; `{}` or seven zeroes mean
dimensionless. This differs from omitting the metadata with `None`.

For multioutput targets, provide one `y_dimensions` specification per target.
Automatic feature engineering infers generated-feature dimensions from the raw
columns, and feature selection carries dimensions with the selected columns.
Callers do not add generated-feature dimensions to the original fit arguments.
AFE currently supports single-output fitting.

These are dimensions, not units. Strings such as `"m"`, `"cm"` or `"m/s"` are
rejected. MySR does not convert physical units; supply numerical data in a
consistent unit convention. Even in empirical mode, provided metadata must
have a valid format and shape.

## Removed configuration

`X_units`, `y_units`, `dimensional_constraint_penalty` and
`dimensionless_constants_only` are removed, including their unit-parsing,
soft-penalty and wildcard dimensional-constant behavior. There is no alias or
fallback that enables them. Constructor arguments, `from_file` overrides,
`set_params`, `fit` and sklearn metadata routing do not accept them. Passing
`None` or `False` does not restore an old argument.

The old `denoise` and `fit(..., Xresampled=...)` preprocessing path is also
removed. Prepare training data externally, then pass it as `fit(X, y)`.

When loading an otherwise supported checkpoint, obsolete unit configuration and fitted unit metadata
are discarded. Stored expressions remain usable for prediction and export.
If any removed dimensional setting was non-`None`, warm continuation is
rejected before the fitted state changes: there is no automatic translation
from that old search contract. To run a new search, set `formula_type`, use
`warm_start=False`, and pass dimensions through the current fit arguments.
Successful fresh fitting clears this restriction. Checkpoints containing only
`None` placeholders do not acquire it.
