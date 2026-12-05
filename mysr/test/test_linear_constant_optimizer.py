"""Public opt-in and sklearn compatibility for affine constant fitting."""

from unittest.mock import patch

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor


@pytest.mark.parametrize("algorithm", ["LinearBFGS", "LeastSquaresBFGS", "FrontierLeastSquaresBFGS"])
def test_linear_optimizer_is_opt_in_and_cloneable(algorithm):
    assert MySRRegressor().optimizer_algorithm == "BFGS"
    model = MySRRegressor(optimizer_algorithm=algorithm)
    assert clone(model).optimizer_algorithm == algorithm


@pytest.mark.parametrize("algorithm", ["BFGS", "NelderMead", "LinearBFGS", "LeastSquaresBFGS", "FrontierLeastSquaresBFGS"])
def test_optimizer_value_passes_frontend_validation(tmp_path, algorithm):
    model = MySRRegressor(
        optimizer_algorithm=algorithm,
        output_directory=str(tmp_path),
        progress=False,
        verbosity=0,
        parallelism="serial",
        populations=1,
    )
    X = np.arange(24.0).reshape(12, 2)
    with patch.object(model, "_run"), patch.object(model, "_checkpoint"):
        model.fit(X, X[:, 0])
    assert model.optimizer_algorithm == algorithm
