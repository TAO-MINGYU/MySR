"""A dense-training winner must not discard other useful sparse modulators."""
import numpy as np
from sklearn.model_selection import train_test_split

from mysr._feat_curve_interactions import discover_modulated_curve
from mysr.feature_engineering import FeatureComplexitySpec


def test_reciprocal_alternatives_retain_sparse_structure_with_counted_work():
    rng = np.random.default_rng(34129)
    X = rng.uniform(-.8, 1.5, (224, 5))
    clean = (1.2+.19*X[:, 2])/(2.8-.62*X[:, 4])+.075*X[:, 0]*X[:, 3]-.04
    y = clean+rng.normal(0, .024*np.std(clean[:128]), len(clean))
    X, y = X[:128], y[:128]
    seed = int(np.random.RandomState(1840478124).randint(0, 2**31-1))
    train, holdout = train_test_split(np.arange(len(X)), test_size=.4, random_state=seed)
    construction, unused = train_test_split(holdout, test_size=.5, random_state=seed+1)
    original = X.tobytes(), y.tobytes()
    costs = FeatureComplexitySpec.from_user(5)
    nodes, report = discover_modulated_curve(X[train], y[train], X[construction], y[construction],
        families=("reciprocal",), budget=512, max_basis=24, max_features=3,
        max_terms=3, max_complexity=30, complexity_spec=costs)
    assert original == (X.tobytes(), y.tobytes())
    assert report["selected_shape"]["column"] == 4
    assert report["selected_shape"]["modulator"] == 2
    assert len(nodes) == 3
    assert report["base_sparse_structures"] < report["sparse_structures_scored"] <= 3*report["base_sparse_structures"]
    assert report["additional_modulator_structures"] == report["sparse_structures_scored"]-report["base_sparse_structures"]
    assert report["small_projection_solves"] <= 512
    assert report["separate_sparse_head_solves"] >= report["preferred_group_work"]["successful_solves"]
    assert report["preferred_group_work"]["attempts"] == report["preferred_group_work"]["successful_solves"]+report["preferred_group_work"]["failed_solves"]
    assert sum(node.ast_complexity(costs) for node in nodes)+3*len(nodes)+1 == 29
    values = np.column_stack([node.evaluate(X) for node in nodes])
    design = np.column_stack([values[train], np.ones(len(train))])
    q, r = np.linalg.qr(design, mode="reduced")
    beta = np.linalg.solve(r, q.T@y[train])
    prediction = np.column_stack([values[construction], np.ones(len(construction))])@beta
    error = np.mean(((prediction-y[construction])/np.max(np.abs(y[train])))**2)
    np.testing.assert_allclose(error, report["selected_sparse_construction_scaled_mse"], rtol=1e-10, atol=1e-16)
    assert not report["validation_target_access"]
