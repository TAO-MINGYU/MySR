# Constant exponent domains

Use `exponent_mode` when the search includes the built-in binary `^` or `pow` operator:

```python
from mysr import MySRRegressor

model = MySRRegressor(
    binary_operators=["+", "-", "*", "/", "^"],
    exponent_mode="rational",
    exponent_range=(-4, 4),
    exponent_max_denominator=8,
)
model.fit(X, y)
```

| Mode | Legal exponent constants |
| --- | --- |
| `None` (default) | Existing unrestricted power behavior |
| `"integer"` | Negative integers, zero, and positive integers within the range |
| `"fractional"` | Non-integer rational numbers, including negative and improper fractions |
| `"rational"` | Both integers and non-integer rational numbers |

Each constrained power is `a^b`, with `b` represented by one constant leaf. The inclusive range defaults to `(-4, 4)` when enabled. The maximum reduced denominator defaults to 1 in integer mode and 8 otherwise. A denominator of 1 cannot provide any candidates in fractional mode. Limits without an enabled mode are rejected.

For signed integer exponents, use:

```python
model = MySRRegressor(
    binary_operators=["+", "*", "^"],
    exponent_mode="integer",
    exponent_range=(-4, 4),    # Exactly -4, -3, -2, -1, 0, 1, 2, 3, 4
)
```

Use `(-4, -1)` for negative integers only or `(1, 4)` for positive integers only.
Fractional bounds select only integers inside them: `(-2.8, 3.2)` permits
`-2, -1, 0, 1, 2, 3`. An interval without any integers is rejected. Integer mode
does not mean unbounded integers: the finite search domain is set by the range.

Candidates are reduced fractions, not a floating grid rounded after fitting. On `[-4, 4]` with maximum denominator 8, integer, fractional, and rational modes contain 9, 168, and 177 candidates respectively. The sampler is uniform over the legal candidates. Ordinary coefficients remain continuous; constants that determine constrained exponents are excluded from continuous fitting. Those restricted fits use finite differences over the remaining coefficients, including when an automatic differentiation backend has been configured.

Generation, mutation, accepted crossover, initial guesses, AFE power features, RNN seeds, dimensional validation, and refinement use the same domain. A constant expression in a guess such as `x0^(1/3)` is normalized before parsing, so division need not be in the search operator list. A guess with an illegal exponent or a variable exponent is rejected. AFE `power_exponents` remains a separate candidate list; the exponent policy filters it instead of silently replacing it.

Float32 and Float64 evaluation are supported. Distinct fractions must remain distinguishable at the chosen precision. To bound configuration cost, the denominator is limited to 256, bounds to `[-1e6, 1e6]`, and the domain to 100,000 candidates. Empty domains and precision collisions are rejected.

These restrictions apply to individual power nodes. Products and nested powers can have an algebraically combined exponent outside the configured range or denominator bound. Unary operators such as `sqrt`, `square`, and `cube` retain their own semantics.

The existing real-domain power rules apply: a negative base with a non-integer exponent is invalid, including an odd-denominator fraction such as `1/3`. Zero raised to a negative exponent is invalid. NumPy, Torch, and JAX exports preserve these invalid intermediate values. Exponents are exported as exact integers or fractions and are not trainable Torch/JAX parameters. Float64 JAX export requires JAX's `jax_enable_x64` setting.

Saved models retain the fitted policy. Warm-starting requires the same policy; changing the mode, bounds, denominator, or search precision requires a fresh fit. Older models without this API retain unrestricted behavior when restored. The backend keeps the original `Options` layout and wraps it only when the policy is enabled.

This feature provides a search constraint. A performance improvement depends on whether the chosen domain matches the target and on the search budget; correctness tests alone do not establish a search-quality advantage.
