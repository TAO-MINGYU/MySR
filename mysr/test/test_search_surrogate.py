"""Real frontend searches through the opt-in surrogate bridge."""

import numpy as np
import pytest

from mysr import MySRRegressor


@pytest.mark.parametrize(
    "case", ["multioutput", "uncertainty", "weighted", "full_quota"]
)
def test_surrogate_search_compositions(case, tmp_path):
    x = np.linspace(0.2, 2.0, 96, dtype=np.float64).reshape(-1, 1)
    y = x[:, 0] ** 2 + 0.1
    fit_kwargs = {}
    kwargs = {}
    if case == "multioutput":
        y = np.column_stack([y, 2 * x[:, 0]])
    elif case == "uncertainty":
        kwargs.update(
            loss_preset="gaussian_nll", uncertainty_mode="symmetry", loss_scale="linear"
        )
        fit_kwargs["sigma"] = np.full_like(y, 0.1)
    elif case == "weighted":
        fit_kwargs["weights"] = np.where(x[:, 0] > 1.5, 9.0, 1.0)
    elif case == "full_quota":
        kwargs["search_surrogate_true_eval_fraction"] = 1.0
    model = MySRRegressor(
        binary_operators=["+", "*", "^"],
        exponent_mode="integer",
        search_surrogate_enabled=True,
        search_surrogate_probe_size=4,
        search_surrogate_warmup_evals=4,
        batching=True,
        batch_size=32,
        populations=2,
        population_size=8,
        tournament_selection_n=3,
        niterations=2,
        ncycles_per_iteration=6,
        maxsize=9,
        child_refinement="safe",
        should_optimize_constants=False,
        deterministic=True,
        parallelism="serial",
        random_state=907,
        progress=False,
        verbosity=0,
        output_directory=str(tmp_path),
        **kwargs,
    ).fit(x, y, **fit_kwargs)
    assert model.julia_options_.surrogate_enabled
    assert np.asarray(model.predict(x)).shape == y.shape
    assert np.isfinite(model.predict(x)).all()
    assert model.parent_selection_diagnostic_["effective"] == "epsilon_lexicase"
