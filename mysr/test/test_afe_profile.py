import numpy as np
import pytest

from mysr import MySRRegressor
from mysr.afe_profile import build_feature_scope, validate_profile_features
from mysr.feature_engineering import FeatureNode, FeatureProposal


def profiles(afe=True):
    return [
        {"name": "raw", "share": 0.5},
        {"name": "engineered", "share": 0.5, "afe": afe},
    ]


def proposal():
    return FeatureProposal(
        "add",
        0,
        1,
        "g",
        "x+y",
        1.0,
        1.0,
        1.0,
        True,
        node=FeatureNode("add", (FeatureNode.variable(0), FeatureNode.variable(1))),
    )


def test_missing_afe_rejected_before_fit_state_reset():
    model = MySRRegressor(
        auto_feature_engineering=False,
        populations=2,
        population_profiles=[{"name": "raw", "share": 1.0}],
    )
    model.set_params(auto_feature_engineering=True)
    marker = object()
    model.equations_ = marker
    with pytest.raises(ValueError, match="exactly one"):
        model.fit(np.ones((10, 2)), np.ones(10))
    assert model.equations_ is marker


def test_local_ordinary_affinity_accepted():
    p = profiles(False)
    p[0]["feature_affinity"] = np.array([[1.0, 9.0], [2.0, 1.0]])
    model = MySRRegressor(populations=2, population_profiles=p)
    assert model.population_profiles[0]["feature_affinity"][0, 1] == 9.0


def test_selected_columns_keep_original_affinity_identity():
    raw, masks, report = build_feature_scope(
        profiles(),
        ["x", "y"],
        ["y", "g"],
        [proposal()],
        afe_enabled=True,
        affinity=np.eye(2),
    )
    assert raw == [2, 0]
    assert masks == {"raw": [True, False], "engineered": [True, True]}
    assert report["engineered"]["uniform_feature_sampling"]


def test_transitive_forbidden_inputs_and_unknown_names():
    p = profiles()
    p[1]["forbidden_features"] = ["x"]
    _, masks, _ = build_feature_scope(
        p,
        ["x", "y"],
        ["x", "y", "g"],
        [proposal()],
        afe_enabled=True,
        affinity=None,
    )
    assert masks["engineered"] == [False, True, False]
    p[1]["forbidden_features"] = ["missing"]
    with pytest.raises(ValueError, match="Unknown forbidden"):
        build_feature_scope(
            p,
            ["x", "y"],
            ["x", "y", "g"],
            [proposal()],
            afe_enabled=True,
            affinity=None,
        )


def test_no_afe_no_profile_and_empty_receiver_boundaries():
    assert (
        build_feature_scope(None, ["x"], ["x"], [], afe_enabled=True, affinity=None)
        is None
    )
    assert (
        build_feature_scope(
            profiles(False), ["x"], ["x"], [], afe_enabled=False, affinity=None
        )
        is None
    )
    with pytest.raises(ValueError, match="no legal input"):
        build_feature_scope(
            profiles(),
            ["x", "y"],
            ["g"],
            [proposal()],
            afe_enabled=True,
            affinity=None,
        )
    _, masks, _ = build_feature_scope(
        profiles(),
        ["x"],
        ["x"],
        [],
        afe_enabled=True,
        affinity=None,
    )
    assert masks == {"raw": [True], "engineered": [True]}


def test_forbidden_feature_scope_without_afe():
    p = profiles(False)
    p[0]["forbidden_features"] = ["x"]
    indices, masks, _ = build_feature_scope(
        p, ["x", "y"], ["x", "y"], [], afe_enabled=False, affinity=np.eye(2)
    )
    assert indices == [1, 2]
    assert masks == {"raw": [False, True], "engineered": [True, True]}


def test_malformed_profile_and_final_affinity_shape_are_explicit_errors():
    with pytest.raises(TypeError, match="must be mappings"):
        validate_profile_features(
            ["AFE"],
            afe_enabled=True,
        )
    p = profiles(False)
    p[0]["forbidden_features"] = ["x"]
    with pytest.raises(ValueError, match="final search features"):
        build_feature_scope(
            p,
            ["x", "y", "z"],
            ["x", "y"],
            [],
            afe_enabled=False,
            affinity=np.eye(3),
        )


def test_local_prior_projection_and_dynamic_afe_matrix():
    from mysr.afe_profile import resolve_profile_feature_affinities

    seen = []

    def prior(names):
        seen.append(names)
        matrix = np.ones((len(names), len(names)))
        matrix[:, -1] = 19
        return matrix

    p = profiles()
    p[0]["feature_affinity"] = np.array([[1, 7], [2, 1]])
    p[1]["feature_affinity"] = prior
    matrices = resolve_profile_feature_affinities(
        p,
        ["x", "y"],
        ["y", "g"],
        afe_enabled=True,
    )
    assert seen == [("y", "g")]
    assert matrices[1][0, 1] == 19
    _, masks, report = build_feature_scope(
        p,
        ["x", "y"],
        ["y", "g"],
        [proposal()],
        afe_enabled=True,
        affinity=None,
        local_affinities=matrices,
    )
    assert seen == [
        ("y", "g")
    ]  # The builder is resolved once, not once per population.
    assert masks["raw"] == [True, False]
    assert not report["engineered"]["uniform_feature_sampling"]


def test_local_prior_shape_and_builder_failures():
    from mysr.afe_profile import resolve_profile_feature_affinities

    p = profiles()
    p[0]["feature_affinity"] = np.eye(3)
    with pytest.raises(ValueError, match="original input"):
        resolve_profile_feature_affinities(
            p,
            ["x", "y"],
            ["x", "y", "g"],
            afe_enabled=True,
        )
    p[0]["feature_affinity"] = None
    for invalid in (
        lambda names: None,
        lambda names: np.ones((2, 3)),
        lambda names: np.full((3, 3), np.inf),
    ):
        p[1]["feature_affinity"] = invalid
        with pytest.raises(ValueError, match="feature_affinity"):
            resolve_profile_feature_affinities(
                p,
                ["x", "y"],
                ["x", "y", "g"],
                afe_enabled=True,
            )
