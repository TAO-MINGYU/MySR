# Training-only variable sampling

`feature_sampling="uniform"` is the default. `"relevance"` learns a variable
sampling prior while retaining every input and 50% uniform exploration mass.
The experimental `"relevance_adaptive"` uses training concentration to choose
10%–50%; previous development did not support making it the standard setting.
Neither mode selects or deletes columns.

Unweighted and globally equal positive weights retain the signed U-centered
distance-dependence estimator and its original private row sampler. Nonuniform
weights use a separate weighted empirical distance kernel. For normalized row
masses `p`, the distance matrix is centered by its weighted row/column means;
the normalized kernel includes `sqrt(p[i]*p[j])`. Integer weights agree with
ordinary biased distance correlation on explicitly replicated rows. This
weighted proxy is not an unbiased statistic or a calibrated significance test.
See the distinct [double-centering](https://dcor.readthedocs.io/en/latest/functions/dcor.double_centered.html)
and [U-centering](https://dcor.readthedocs.io/en/latest/functions/dcor.u_centered.html)
definitions. The weighted extension is derived here and verified independently.

Each target uses its own weights and at most 256 positive-weight rows, selected
uniformly with a private fixed RNG. Zero-weight rows do not consume this quota.
Large data therefore use a weighted conditional sample; they do not compute
the full weighted statistic. Reports retain sampled mass and effective row
count. Effective support below four, poor sampled mass coverage, invalid
weights or no usable dependence retain uniform sampling. Active-target scores
are averaged before applying the existing exploration mixture. Constant or
inactive outputs remain visible in diagnostics.

Inspect `feature_sampling_report_`, especially `effective`, `method`,
`bias_corrected`, `output_diagnostics`, `sampled_rows` and
`distance_pairs_per_feature`. The last counter sums square row counts over
active outputs; `physical_work_complete=False` excludes other work. Preparation
time belongs to the full fit cost.

The estimator's true row weights, uncertainty model and native loss remain
unchanged. Uncertainty-derived weights are a private squared-error proxy for
the prior, not a replacement for the user's likelihood. Ordinary real
expressions support empirical, theoretical and semi-theoretical formula modes.
In dimensional modes, the prior changes only variable sampling probabilities;
the supplied dimensions, hard dimensional checks and outer semi-theoretical
coefficient retain their native semantics. Every input retains positive support,
including inputs that have low marginal relevance or require interactions.
Template and other expression scopes retain their existing fallback. Confirm
the actual mode in the report rather than inferring activation from the request.

The kernel normalizes each coordinate independently, so a consistent change
of physical units does not supply an additional signal to the prior. This
property does not make marginal relevance a complete interaction detector or
guarantee a search improvement; compare supported configurations on independent
development data within the available budget.

Changing a learned prior can make a saved search incompatible with warm
continuation; the backend checks the actual prior. Historical model predictions
and reports are not rewritten. Reuse their compatible results and start a fresh
fit when the search contract changes. No parameter recipe guarantees the best
configuration or a benefit on every task.
