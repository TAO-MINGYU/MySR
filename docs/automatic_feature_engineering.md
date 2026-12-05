# Automatic feature engineering

MySR can build new input columns from your training data before symbolic
regression. The search receives the original columns and the generated columns.
This guide uses ordinary single-output regression with `formula_type="empirical"`.

## Enable AFE

```python
from mysr import MySRRegressor

model = MySRRegressor(
    formula_type="empirical",
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["sin", "cos"],
    auto_feature_engineering=True,
    feature_engineering_config={"max_generated_features": 12},
)
model.fit(X_train, y_train)
```

With MySR 0.2.1 and later, you can assign generated columns to one GPSR
population group. Add the following argument to the constructor above:

```python
population_profiles=[
    {"name": "raw", "share": 0.5},
    {"name": "receiver", "share": 0.5, "afe": True},
],
```

After fitting, inspect
`model.feature_engineering_report_["profile_feature_scope"]` for the actual
columns visible to each group. Look up a selected engineered name in
`model.engineered_feature_expressions_` to recover its original-variable formula.
The receiving group can use either kind of column. For example, if AFE generates
`z = x0 * x1`, the search can select `sin(z)` or rediscover `sin(x0 * x1)` from
the original columns. Both give the same formula after substitution.

Pass the original columns to `model.predict(X_test)`. The fitted model computes
its generated columns from those inputs. For a DataFrame, use the same original
column names as in `fit`.

`binary_operators` and `unary_operators` configure symbolic search. Under
`feature_engineering_config["surrogate_engine"]`, `candidate_operators`,
`candidate_unary_operators`, and `composition_operators` configure the
surrogate AFE proposals. `max_composition_depth` and `max_total_candidates`
bound that engine's search. The top-level AFE `max_generated_features` limits
the number of generated columns passed to symbolic search.
See the [editable configuration reference](../examples/MySRRegressor_frontend_API.py)
for the complete set of options.

In empirical regression with the surrogate engine alone and dimensional checking
inactive, AFE compares a linear and a cubic fit for each original column on two
training halves. When one column consistently explains most of the response
through a nonlinear effect, AFE uses out-of-fold residuals to propose features.
This also applies when the linear fit explains at least 95% of the variance and
the cubic removes at least 35% of its remaining squared error on each training half.
It evaluates them on its two held-out partitions after subtracting the cubic
fitted on the training partition. Symbolic regression still fits the original
target, and prediction replays the generated expressions on the original columns.

## Find the original inputs behind an engineered feature

`model.engineered_feature_expressions_` maps each generated column name to its
definition in the original variables. The mapping covers the engineered columns
passed to symbolic search for this fit. Save it with any equation you export.

| Name pattern | How to read it |
| --- | --- |
| `afe_add_0_1` | `add` is the outer operator. The indices refer to the first and second original input columns, in the order passed to `fit`. |
| `afe_sub_mul_2_3_4` | Operators come before their operands. Here the outer subtraction has `mul_2_3` as its left operand and column 4 as its right operand. |
| `afe_hypot_7_8` | `hypot` is the Euclidean norm of original inputs 7 and 8. With the default input names, its definition is `sqrt(x7**2 + x8**2)`. |
| `afe_<op>_<i>_<j>_a_<value>` | A parameterized pair uses columns `i` and `j`. The `a` token introduces an abbreviated coefficient or exponent, with `m` for a minus sign and `p` for a decimal point. |

The saved definition gives the mathematical expression with your original
column names, including the parentheses and fitted constants.

A nested expression can produce a longer name. In one fitted model,
`afe_add_sub_mul_0_2_mul_0_3_sub_mul_1_2_mul_1_3` was defined as
`(x0*x2 - x0*x3) + (x1*x2 - x1*x3)`, which factors to
`(x0 + x1) * (x2 - x3)`. The saved definition gives the full expression
even when the name is long.

Learned constants also appear in generated names. One fitted equation used
`afe_div_add_mul_3_5_4_add_c0_9998390002968615_square_2`. Its saved definition was
`(x3*x5 + x4) / (x2^2 + 0.9998390002968615)`. The constant token replaces
punctuation with underscores. Use the definition to read the full fitted
value and its position in the expression.

When a generated name is already in use, MySR adds a suffix such as `__2`.
The expression mapping uses the exact name shown in the fitted equation.

In a fit with 16 original columns, a generated name used by the fitted
equation was `afe_exp_sub_15_9`. Its saved definition was `exp(x15 - x9)`.

```python
print(model.get_best()["equation"])
for name, expression in model.engineered_feature_expressions_.items():
    print(f"{name} = {expression}")
```

For example, a fitted model can report these definitions and this equation.

```text
afe_add_0_1 = (x0 + x1)
afe_sub_2_3 = (x2 - x3)
sin(afe_add_0_1) * cos(afe_sub_2_3)
```

Substituting the definitions gives `sin(x0 + x1) * cos(x2 - x3)`. You can also
expand the selected ordinary expression with SymPy.

```python
import sympy as sp

best = model.sympy()
definitions = model.engineered_feature_expressions_
original = {name: sp.Symbol(name) for name in model.raw_feature_names_in_}
substitutions = {
    symbol: sp.sympify(definitions[symbol.name], locals={**original, "abs": sp.Abs})
    for symbol in best.free_symbols
    if symbol.name in definitions
}
print(best.xreplace(substitutions))
```

`nested_constraints` checks the tree built by symbolic regression. With
`{"sin": {"sin": 0}}`, the search can use `sin(z)` where `z` is an engineered
column. For example, AFE can define `afe_mul_add_2_3_sin_add_0_1` as
`(x2 + x3) * sin(x0 + x1)`. The search treats that column as a variable leaf, and
its assigned complexity includes the defining expression. Substituting the saved
definition into the fitted equation shows both sine operations in the expanded formula.

For searches using population groups, see [AFE receiving profiles](afe_profiles.md).
