from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.utils import check_random_state

from mysr import MySRRegressor
from mysr.feat_engine import (
    FEATLikeFeatureEngineer,
    FeatureBundleProposal,
    FeatureEngineeringEnsemble,
    _fit_feature_engines,
)
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureComplexitySpec,
    FeatureDimensionSpec,
    FeatureEngineeringConfig,
    FeatureNode,
    FeatureProposal,
    SurrogateEngineConfig,
    SurrogateFeatureEngineer,
)


def test_engine_fit_order_seeds_and_combined_cap(monkeypatch):
    from unittest.mock import patch

    config = FeatureEngineeringConfig(feat_engine=FEATEngineConfig(enabled=True),
                                      max_generated_features=5)
    X = np.ones((2, 1))
    y = np.arange(2)
    names = ["u"]
    spec = FeatureComplexitySpec.from_user(1)
    calls = []

    def record(engine, inputs, target, *, variable_names):
        assert inputs is X and target is y and variable_names is names
        calls.append((type(engine).__name__, engine.random_state))
        return engine

    monkeypatch.setattr(SurrogateFeatureEngineer, "fit", record)
    monkeypatch.setattr(FEATLikeFeatureEngineer, "fit", record)
    with patch("mysr.feat_engine.FeatureEngineeringEnsemble") as merge:
        combined = _fit_feature_engines(
            X, y, names, config, seed=23, complexity_spec=spec,
            dimension_spec=None, exponent_policy=None,
        )
    assert calls == [("SurrogateFeatureEngineer", 23), ("FEATLikeFeatureEngineer", 104752)]
    assert combined is merge.return_value
    engines, passed_names = merge.call_args.args
    assert [name for name, engine in engines] == ["surrogate", "feat"]
    assert passed_names is names and merge.call_args.kwargs == {"max_generated_features": 5}


@pytest.mark.parametrize("operator", ["div", "sin_ratio", "cos_ratio", "exp_ratio", "log_ratio"])
def test_reciprocal_denominator_expression_replays(operator):
    import sympy

    names = ["x0", "x1"]
    reciprocal = FeatureNode("reciprocal", (FeatureNode.variable(1),))
    assert reciprocal.expression(names) == "1/(x1)"
    node = FeatureNode(operator, (FeatureNode.variable(0), reciprocal))
    expr = sympy.sympify(node.expression(names))
    replay = sympy.lambdify(sympy.symbols("x0 x1"), expr, "numpy")
    X = np.array([[0.2, 2.5], [-0.4, -1.2], [0.6, -0.8]])
    np.testing.assert_allclose(replay(*X.T), node.evaluate(X))


def test_feature_node_complexity_matches_mysrcore_recursive_mapping():
    spec = FeatureComplexitySpec.from_user(
        2,
        complexity_of_variables=[2, 3],
        complexity_of_constants=4,
        complexity_of_operators={"+": 5, "*": 6, "^": 7},
    )
    node = FeatureNode(
        "add",
        (
            FeatureNode.variable(0),
            FeatureNode("mul", (FeatureNode.constant(2.0), FeatureNode.variable(1))),
        ),
    )

    # 5 (+) + 2 (x0) + 6 (*) + 4 (constant) + 3 (x1).
    assert node.ast_complexity(spec) == 20.0


def test_feature_node_composite_complexity_expands_helper_operators():
    spec = FeatureComplexitySpec.from_user(
        1,
        complexity_of_variables=[2],
        complexity_of_constants=3,
        complexity_of_operators={"*": 5, "^": 7, "sqrt": 7, "abs": 11, "/": 13},
    )
    assert FeatureNode("square", (FeatureNode.variable(0),)).ast_complexity(spec) == 9.0
    assert FeatureNode("sqrt_abs", (FeatureNode.variable(0),)).ast_complexity(spec) == 20.0
    assert FeatureNode("reciprocal", (FeatureNode.variable(0),)).ast_complexity(spec) == 18.0


def test_explicit_helper_operator_complexity_overrides_expanded_fallback():
    spec = FeatureComplexitySpec.from_user(
        1,
        complexity_of_variables=[2],
        complexity_of_operators={"square": 5, "*": 99},
    )

    square = FeatureNode("square", (FeatureNode.variable(0),))
    assert square.ast_complexity(spec) == 7.0


def test_feature_node_rejects_malformed_public_trees():
    with pytest.raises(ValueError, match="exactly two children"):
        FeatureNode("add", (FeatureNode.variable(0),))
    with pytest.raises(ValueError, match="non-negative integer"):
        FeatureNode.variable(-1)


def test_feature_proposal_dimension_expression_uses_dimension_tolerance():
    left = (0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    right = (0.1 + 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    proposal = FeatureProposal(
        operator="add",
        left_index=0,
        right_index=1,
        name="afe_add_0_1",
        expression="(a + b)",
        invariance_score=0.0,
        relevance_score=0.0,
        support_fraction=1.0,
        accepted=True,
    )

    assert proposal.dimension_expression([left, right]) == "length^0.3"


def test_feature_node_signature_preserves_order_for_directional_composites():
    left = FeatureNode.variable(0)
    right = FeatureNode.variable(1)
    forward = FeatureNode("normalized_sub", (left, right))
    reverse = FeatureNode("normalized_sub", (right, left))

    assert forward.signature != reverse.signature
    assert forward.expression(["a", "b"]) == "((a - b) / (a + b))"
    assert reverse.expression(["a", "b"]) == "((b - a) / (b + a))"


def test_surrogate_candidate_name_preserves_operator_tokens():
    assert SurrogateFeatureEngineer._candidate_name(
        FeatureNode("exp", (FeatureNode.variable(0),))
    ) == "afe_exp_0"
    assert SurrogateFeatureEngineer._candidate_name(
        FeatureNode("exp_ratio", (FeatureNode.variable(0), FeatureNode.variable(1)))
    ) == "afe_exp_ratio_0_1"


def test_extended_helper_depth_and_hypot_complexity_match_expanded_ast():
    spec = FeatureComplexitySpec.from_user(
        2,
        complexity_of_variables=[2, 3],
        complexity_of_constants=5,
        complexity_of_operators={"+": 13, "^": 7, "sqrt": 11},
    )
    left = FeatureNode.variable(0)
    right = FeatureNode.variable(1)
    hypot = FeatureNode("hypot", (left, right))
    log_ratio = FeatureNode("log_ratio", (left, right))

    assert hypot.depth == 3
    assert log_ratio.depth == 3
    # sqrt((x0)^2 + (x1)^2): sqrt + add + two powers/constants + x0 + x1.
    assert hypot.ast_complexity(spec) == 53.0


@pytest.mark.parametrize("raw_complexities", [None, 2.5, [2.0, 3.0, 4.0]])
def test_augment_materializes_full_variable_complexity_list(raw_complexities):
    X = _positive_data(7)
    y = X[:, 0] - X[:, 1]
    model = MySRRegressor(
        auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(
            surrogate_engine=SurrogateEngineConfig(
                candidate_operators=("sub",),
                candidate_unary_operators=(),
                enable_unary_composition=False,
                enable_recursive_composition=False,
                enable_separability=False,
                enable_structural_basis=False,
                enable_anti_invariance=False,
                enable_gradient_probes=False,
                enable_structural_unary_basis=False,
                enable_power_composition=False,
                max_generated_features=1,
                surrogate_min_r2=0.75,
                invariance_min_score=0.86,
                max_iter=1000,
            ),
            feat_engine=FEATEngineConfig(enabled=False),
        ),
    )
    model.feature_names_in_ = np.asarray(["a", "b", "c"])
    model.display_feature_names_in_ = model.feature_names_in_
    model.nout_ = 1
    result = model._pre_transform_training_data(
        X,
        y,
        model.feature_names_in_,
        raw_complexities,
        None,
        None,
        check_random_state(7),
    )
    assert result[0].shape == (X.shape[0], 4)
    assert len(result[3]) == 4
    if raw_complexities is None:
        expected_raw = [1.0, 1.0, 1.0]
    elif raw_complexities == 2.5:
        expected_raw = [2.5, 2.5, 2.5]
    else:
        expected_raw = raw_complexities
    assert result[3][:3] == expected_raw
    assert result[3][3] == 1.0 + expected_raw[0] + expected_raw[1]


def test_automatic_feature_engineering_rejects_arbitrary_complexity_mapping():
    model = MySRRegressor(
        auto_feature_engineering=True,
        complexity_mapping="tree -\u003e 1",
        feature_engineering_config=FeatureEngineeringConfig(),
    )
    model.feature_names_in_ = np.asarray(["a", "b", "c"])
    model.display_feature_names_in_ = model.feature_names_in_
    model.nout_ = 1
    with pytest.raises(ValueError, match="complexity_mapping"):
        model._pre_transform_training_data(
            _positive_data(8),
            _positive_data(8)[:, 0],
            model.feature_names_in_,
            None,
            None,
            None,
            check_random_state(8),
        )


def test_dict_configuration_does_not_truncate_non_integer_feature_budget():
    from mysr.feature_engineering import coerce_feature_engineering_config

    with pytest.raises(TypeError, match="max_generated_features"):
        coerce_feature_engineering_config({"max_generated_features": 2.5})


def test_feat_support_rejects_invalid_intermediate_subtree():
    engineer = FEATLikeFeatureEngineer(FEATEngineConfig(enabled=True))
    X = np.column_stack([np.ones(40), np.zeros(40)])
    node = FeatureNode(
        "reciprocal",
        (FeatureNode("div", (FeatureNode.variable(0), FeatureNode.variable(1))),),
    )

    values, support = engineer._node_support(node, X)
    assert np.all(np.isfinite(values))
    assert not np.any(support)


def test_feat_duplicate_filter_ignores_correlation_between_raw_columns():
    rng = np.random.RandomState(123)
    raw = rng.normal(size=(80, 2))
    X = np.column_stack([raw[:, 0], raw[:, 0], raw[:, 1]])
    engineer = FEATLikeFeatureEngineer(FEATEngineConfig(enabled=True))

    node = FeatureNode("square", (FeatureNode.variable(2),))
    matrix = engineer._feature_matrix((node,), X, include_raw=True)

    assert matrix is not None
    assert matrix.shape == (80, 4)


def test_feat_transform_rejects_non_finite_input_even_without_features():
    engineer = FEATLikeFeatureEngineer(FEATEngineConfig(enabled=False))
    engineer.n_features_in_ = 1
    engineer.accepted_proposals_ = []

    with pytest.raises(ValueError, match="finite"):
        engineer.transform(np.asarray([[np.nan]]))


def _positive_data(seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.uniform(0.5, 2.5, size=(400, 3))


def _feat_bundle_data(seed: int = 41) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    X = rng.uniform(-2.0, 2.0, size=(320, 3))
    y = np.sin(X[:, 0]) + X[:, 1] ** 2
    return X, y


def _feat_bundle_config() -> FEATEngineConfig:
    return FEATEngineConfig(
        enabled=True,
        population_size=16,
        generations=4,
        max_evaluations=100,
        max_depth=2,
        max_bundle_size=3,
        max_seed_nodes=48,
    )


@pytest.mark.parametrize(
    ("operator", "target"),
    [
        ("sub", lambda X: np.sin(X[:, 0] - X[:, 1])),
        ("add", lambda X: np.sin(X[:, 0] + X[:, 1])),
        ("mul", lambda X: np.sin(X[:, 0] * X[:, 1])),
        ("div", lambda X: np.sin(X[:, 0] / X[:, 1])),
    ],
)
def test_surrogate_discovers_each_pair_operator(operator, target):
    X = _positive_data()
    config = SurrogateEngineConfig(
        candidate_operators=(operator,),
        surrogate_min_r2=0.75,
        invariance_min_score=0.86,
        n_perturbations=10,
        max_iter=1200,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=0).fit(
        X,
        target(X),
        variable_names=["x1", "x2", "noise"],
    )

    accepted = engineer.accepted_proposals_
    assert any(
        proposal.operator == operator
        and {proposal.left_index, proposal.right_index} == {0, 1}
        for proposal in accepted
    )


def test_irrelevant_variable_pair_is_not_accepted():
    X = _positive_data(1)
    y = np.sin(X[:, 0] - X[:, 1])
    config = SurrogateEngineConfig(
        surrogate_min_r2=0.75,
        invariance_min_score=0.88,
        n_perturbations=10,
        max_iter=1200,
        enable_structural_basis=False,
        enable_anti_invariance=False,
        enable_gradient_probes=False,
        enable_structural_unary_basis=False,
        enable_unary_composition=False,
        enable_recursive_composition=False,
        enable_power_composition=False,
        candidate_unary_operators=(),
    )
    engineer = SurrogateFeatureEngineer(config, random_state=1).fit(
        X,
        y,
        variable_names=["x1", "x2", "irrelevant"],
    )

    assert engineer.accepted_proposals_
    assert all(
        2 not in (proposal.left_index, proposal.right_index)
        for proposal in engineer.accepted_proposals_
    )


@pytest.mark.parametrize("arity", [2, 3])
def test_rotating_subset_prefix_covers_all_columns(arity):
    from itertools import combinations, islice

    indices = tuple(range(12))
    stream = SurrogateFeatureEngineer._rotating_subsets(indices, arity)
    prefix = list(islice(stream, len(indices) // arity))
    assert sorted(index for subset in prefix for index in subset) == list(indices)
    complete = prefix + list(stream)
    assert sorted(complete) == list(combinations(indices, arity))


def test_observed_coordinate_requires_gain_on_both_holdouts():
    X = np.random.RandomState(82).uniform(-1, 1, size=(480, 3))
    y = np.cos(3 * (X[:, 0] - X[:, 1]))
    train, construction, validation = np.split(np.arange(len(y)), [300, 390])
    engineer = SurrogateFeatureEngineer()
    engineer.dimension_spec_ = None
    engineer.complexity_spec_ = FeatureComplexitySpec.from_user(X.shape[1])

    def candidates(target):
        proposals, tested = engineer._observed_structural_candidates(
            X, target, train, construction, validation, ["a", "b", "c"], 100,
        )
        assert tested <= 100
        return [p for p in proposals if p.relation_kind == "antisymmetric_difference"
                and p.input_indices == (0, 1)]

    assert candidates(y)
    y[validation] *= -1
    assert not candidates(y)


def test_observed_difference_reverses_only_for_sign_sensitive_outer_functions():
    config = SurrogateEngineConfig(candidate_unary_operators=("sin", "cos", "exp"),
                                   power_exponents=(2., 0.5),
                                   enable_recursive_composition=False)
    engineer = SurrogateFeatureEngineer(config)
    a, b = FeatureNode.variable(0), FeatureNode.variable(1)
    diff = FeatureNode("sub", (a, b))
    reverse = FeatureNode("sub", (b, a))
    nodes = [node for node, _, _ in engineer._observed_extensions([diff], [a, b])]
    assert len(nodes) == 7
    reversed_outer = [(n.operator, n.value) for n in nodes if n.children == (reverse,)]
    assert reversed_outer == [("exp", None), ("power", 0.5)]


def test_moment_extension_joins_inputs_with_zero_linear_marginals():
    from itertools import product

    X = np.array(list(product((-2., -1., 1., 2.), repeat=4)))
    y = X[:, 0] * X[:, 1] * X[:, 2]
    assert np.allclose(X.T @ y, 0.)
    engineer = SurrogateFeatureEngineer(SurrogateEngineConfig(composition_operators=("mul",)))
    engineer.complexity_spec_ = FeatureComplexitySpec.from_user(4)
    raw = [FeatureNode.variable(i) for i in range(4)]
    noise_parent = FeatureNode("mul", (raw[0], raw[3]))
    signal_parent = FeatureNode("mul", (raw[0], raw[1]))
    # The construction means tie; the moment lane must still prefer the
    # signal support and bridge to the remaining active input.
    first, relation = next(engineer._moment_extensions([(0., noise_parent), (0., signal_parent)], X, y))
    assert relation == "moment_fold"
    np.testing.assert_array_equal(first.evaluate(X), y)


def test_moment_fold_opens_each_arity_and_root_before_regular_stream():
    rng = np.random.RandomState(33)
    X = rng.normal(size=(100, 4))
    raw = [FeatureNode.variable(i) for i in range(4)]
    engineer = SurrogateFeatureEngineer(SurrogateEngineConfig(composition_operators=("add", "mul")))
    engineer.complexity_spec_ = FeatureComplexitySpec.from_user(4)
    parents = [(0., engineer._fold_nodes(op, raw[:arity])) for op in ("add", "mul")
               for arity in (2, 3)]
    stream = engineer._moment_extensions(parents, X, X.prod(axis=1))
    initial = [next(stream) for _ in parents]
    assert {(node.operator, len(node.input_indices)) for node, _ in initial} == {
        ("add", 3), ("add", 4), ("mul", 3), ("mul", 4),
    }
    assert all(relation == "moment_fold" for _, relation in initial)
    assert next(stream)[1] == "moment_extension"


def test_balanced_prefix_respects_supported_folds_depth_and_grammar():
    inputs = list(range(8))
    raw = [FeatureNode.variable(i) for i in inputs]
    engineer = SurrogateFeatureEngineer(SurrogateEngineConfig(max_composition_depth=3))
    left = engineer._fold_nodes("mul", raw[:4])
    covered = {engineer._pure_fold_key(left)}
    nodes = list(engineer._balanced_prefixes(inputs, ("mul",), covered))
    assert [len(node.input_indices) for node in nodes] == [3, 5, 6, 7, 8]
    assert all(node.operator == "mul" and node.depth <= 3 for node in nodes)
    assert [node.depth for node in nodes if len(node.input_indices) in (5, 6)] == [3, 3]
    shallow = SurrogateFeatureEngineer(SurrogateEngineConfig(max_composition_depth=2))
    assert [len(n.input_indices) for n in shallow._balanced_prefixes(inputs, ("add",), ())] == [3, 4]
    assert not list(shallow._balanced_prefixes(inputs, ("sub",), ()))
    assert engineer._pure_fold_key(FeatureNode("mul", (left, raw[0]))) is None


def test_prefix_extensions_wrap_and_join_disjoint_coordinates():
    raw = [FeatureNode.variable(i) for i in range(4)]
    ab = FeatureNode("sub", (raw[0], raw[1]))
    abc = FeatureNode("add", (ab, raw[2]))
    cd = FeatureNode("mul", (raw[2], raw[3]))
    engineer = SurrogateFeatureEngineer(SurrogateEngineConfig(
        candidate_unary_operators=("cos",), enable_power_composition=False,
        composition_operators=("div",),
    ))
    candidates = list(engineer._prefix_extensions(range(4), [(1., ab), (.8, abc), (.7, cd)]))
    assert (FeatureNode("cos", (ab,)), "prefix_unary") in candidates
    assert (FeatureNode("cos", (abc,)), "prefix_unary") in candidates
    assert (FeatureNode("div", (ab, cd)), "prefix_binary") in candidates
    assert (FeatureNode("div", (cd, ab)), "prefix_binary") in candidates
    for node, kind in candidates:
        assert node.input_indices == tuple(range(len(node.input_indices)))
        if kind == "prefix_binary":
            left, right = node.children
            assert set(left.input_indices).isdisjoint(right.input_indices)


def test_observed_extensions_ignore_validation_during_generation(monkeypatch):
    rng = np.random.RandomState(718)
    X = rng.uniform(0.1, 1.2, size=(260, 3))
    target = np.sin(X[:, 0] * X[:, 1]) + X[:, 2]
    train, build, verify = np.split(np.arange(len(target)), [180, 220])
    engineer = SurrogateFeatureEngineer()
    engineer.dimension_spec_ = None
    engineer.complexity_spec_ = FeatureComplexitySpec.from_user(3)
    attempted = []
    original = engineer._dimension_check

    def record(node):
        attempted.append(node)
        return original(node)

    monkeypatch.setattr(engineer, "_dimension_check", record)
    def generate(y, composition):
        attempted.clear()
        report = {}
        engineer._observed_structural_candidates(
            X, y, train, build, verify, ["a", "b", "c"], 30, composition, extension_report=report,
        )
        if composition:
            assert report["moment"]["attempted"] == composition // 8
            assert sum(row["attempted"] for row in report.values()) == composition
        return list(attempted)

    base = generate(target, 0)
    candidates = generate(target, 36)
    extended = candidates[len(base):]
    assert len(extended) == 36
    assert all(node.depth <= engineer.config.max_composition_depth for node in extended)
    assert {len(node.children) for node in extended} == {1, 2}
    target[verify] = rng.normal(size=len(verify))
    assert candidates == generate(target, 36)


def test_observed_weighted_pair_recovers_units_after_column_scaling():
    X = np.random.RandomState(32).normal(size=(500, 2))
    y = (X[:, 0] - 2.7 * X[:, 1]) ** 2
    train, build, verify = np.split(np.arange(len(y)), [330, 415])
    node = FeatureNode("sub", (FeatureNode.variable(0), FeatureNode.variable(1)))
    source = FeatureProposal(operator="sub", left_index=0, right_index=1, name="difference",
                             expression="a-b", invariance_score=0, relevance_score=1,
                             support_fraction=1, accepted=True, node=node)
    engineer = SurrogateFeatureEngineer()
    engineer.dimension_spec_ = None
    engineer.complexity_spec_ = FeatureComplexitySpec.from_user(2)
    for factor in (1.0, 15.0):
        measured = X * [1.0, factor]
        found, report = engineer._observed_weighted_pairs(
            measured, y, train, build, verify, ["a", "b"], [source], [], 1, 32,
        )
        assert len(found) == 1 and report["readouts"] <= 32
        assert found[0].parameter * factor == pytest.approx(2.7, rel=1e-3)


def test_observed_weighted_axis_respects_remaining_readouts_and_column_units():
    X = np.random.RandomState(21).normal(size=(440, 3))
    direction = np.array([1.0, -0.8, 0.65])
    y = (X @ direction) ** 2 + 0.2 * (X @ direction)
    train, build, verify = np.split(np.arange(len(y)), [300, 370])
    engineer = SurrogateFeatureEngineer()
    engineer.dimension_spec_ = None
    engineer.complexity_spec_ = FeatureComplexitySpec.from_user(3)
    node = engineer._fold_nodes("add", [FeatureNode.variable(i) for i in range(3)])
    source = FeatureProposal(operator="add", left_index=0, right_index=1, name="sum",
                             expression="a+b+c", invariance_score=0, relevance_score=1,
                             support_fraction=1, accepted=True, node=node)
    scales = np.array([5., 1., 0.2])
    found, report = engineer._observed_weighted_axis(
        X * scales, y, train, build, verify, ["a", "b", "c"], [source], [source], 1,
        {"readout_budget": 32, "readouts": 16},
    )
    restored = scales * report["coefficients"]
    assert len(found) == 1 and report["readouts"] <= 16
    np.testing.assert_allclose(restored / restored[0], direction, atol=1e-6)
    assert found[0].node.depth <= engineer.config.max_composition_depth


def test_observed_shifted_ratio_recovers_offset_without_promoting_raw_control():
    X = np.random.RandomState(267).uniform(-1, 1, (520, 3))
    train, build, verify = np.split(np.arange(len(X)), [350, 430])
    engineer = SurrogateFeatureEngineer()
    engineer.dimension_spec_ = None
    engineer.complexity_spec_ = FeatureComplexitySpec.from_user(3)

    def discover(target):
        return engineer._observed_shifted_ratio(
            X, target, train, build, verify, ["a", "b", "c"], [], 1, 48,
        )

    truth = X[:, 0]/(X[:, 2]+1.48)
    candidates, report = discover(0.3 - 1.7*truth)
    assert len(candidates) == 1 and report["accepted"]
    assert report["readouts"] <= report["readout_budget"]
    np.testing.assert_allclose(candidates[0].transform(X), truth, atol=1e-8)
    candidates, report = discover(0.3 - 1.7*X[:, 0])
    assert not candidates and not report["accepted"]
    for config in (SurrogateEngineConfig(enable_recursive_composition=False),
                   SurrogateEngineConfig(composition_operators=("mul", "div"))):
        engineer.config = config
        candidates, report = discover(truth)
        assert not candidates and report["readouts"] == 0


@pytest.mark.parametrize("challenger_r2, swap", [([.8, .7], True), ([.8, .3], False)])
def test_singleton_output_swap_preserves_names_replay_and_both_partitions(challenger_r2, swap):
    from types import SimpleNamespace

    a, b = map(FeatureNode.variable, range(2))
    candidates = []
    for index, op in enumerate(("add", "sub", "mul")):
        node = FeatureNode(op, (a, b))
        candidates.append(FeatureProposal(
            operator=op, left_index=0, right_index=1, name=op, expression=node.signature,
            invariance_score=0., relevance_score=0., support_fraction=1., accepted=True,
            improvement_score=3.-index, node=node,
        ))
    scores = {p.node.signature: np.array(r2) for p, r2 in zip(
        candidates, ([.9, .9], [.4, .4], challenger_r2),
    )}
    engine = SimpleNamespace(accepted_proposals_=candidates, proposals_=candidates,
                             report_={}, _singleton_output_scores=(np.zeros(2), scores))
    combined = FeatureEngineeringEnsemble([("surrogate", engine)], ["a", "b"],
                                          max_generated_features=2)
    last = candidates[2] if swap else candidates[1]
    assert combined.report_["singleton_output_comparison"]["swapped"] is swap
    assert combined.get_feature_names_out() == ["a", "b", "add", last.name]
    assert combined.report_["accepted_features"][-1]["name"] == last.name
    X = np.array([[2., 3.], [-1., 4.]])
    np.testing.assert_allclose(combined.transform(X)[:, -1], last.transform(X))


def test_archive_output_promotes_beyond_engine_cap_and_replays():
    rng = np.random.RandomState(17)
    X = rng.normal(size=(600, 25))
    names = [f"x{i}" for i in range(X.shape[1])]
    a = FeatureNode.variable(0)
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig(max_generated_features=24))
    proposals = []
    for index in range(25):
        op = "add" if index < 24 else "mul"
        right = index + 1 if index < 24 else 1
        node = FeatureNode(op, (a, FeatureNode.variable(right)))
        proposals.append(FeatureProposal(
            operator=op, left_index=0, right_index=right, name=f"derived{index}",
            expression=node.signature, invariance_score=1., relevance_score=1.,
            support_fraction=1., accepted=True, node=node, improvement_score=25.-index,
        ))
    engine._store_candidates(proposals, [], names, 17)
    target = proposals[-1]
    assert engine.proposals_[-1].rejection_reason == "generated_feature_budget"
    engine.report_ = {}
    engine._singleton_output_cap = 12
    engine._score_singleton_output(X, target.transform(X), *np.array_split(np.arange(len(X)), 3))
    ensemble = FeatureEngineeringEnsemble([("surrogate", engine)], names, max_generated_features=12)
    assert ensemble.report_["singleton_archive_comparison"]["swapped"]
    assert ensemble.accepted_proposals_[-1].rejection_reason is None
    assert ensemble.get_feature_names_out()[-1] == target.name
    assert len(ensemble.accepted_proposals_) == 12
    unseen = rng.normal(size=(40, X.shape[1]))
    np.testing.assert_allclose(ensemble.transform(unseen)[:, -1], target.transform(unseen))


def test_support_split_uses_empty_slot_after_original_selection():
    from types import SimpleNamespace

    a, b = map(FeatureNode.variable, range(2))
    proposals = []
    for rank, op in enumerate(("add", "sub", "mul")):
        node = FeatureNode(op, (a, b))
        proposals.append(FeatureProposal(
            operator=op, left_index=0, right_index=1, name=op, expression=node.signature,
            invariance_score=0., relevance_score=0., support_fraction=1., accepted=True,
            improvement_score=float(rank), node=node,
        ))
    engine = SimpleNamespace(accepted_proposals_=proposals, proposals_=proposals,
                             report_={"support_split": {"signature": proposals[-1].node.signature}})
    ensemble = FeatureEngineeringEnsemble([("surrogate", engine)], ["a", "b"], max_generated_features=3)
    assert ensemble.get_feature_names_out() == ["a", "b", "sub", "add", "mul"]
    X = np.array([[2., 3.], [-1., 4.]])
    np.testing.assert_allclose(ensemble.transform(X)[:, -1], X[:, 0] * X[:, 1])


def test_quadratic_axes_recover_two_cross_terms_within_budget():
    rng = np.random.RandomState(184)
    train = rng.normal(size=(240, 4))
    probe = rng.uniform(-2.5, 2.5, size=(96, 4))

    def target(X):
        return 1.7 - 2.3 * (X[:, 0] * X[:, 2] + X[:, 1] * X[:, 3])

    engine = SurrogateFeatureEngineer(SurrogateEngineConfig(
        candidate_unary_operators=("square",), enable_unary_composition=True,
    ))
    counts = dict(terms=0, background_fits=0, omp_fits=0, terminal_attempts=0)
    limit = 36  # Four variables, four squares, six products, and at most 22 fits/requests.
    nodes = list(engine._quadratic_axes(train, target(train), [0, 1, 2, 3], limit, set(), counts))
    assert counts["terms"] == 14 and counts["background_fits"] == 1
    assert counts["omp_fits"] > 0 and counts["terminal_attempts"] == len(nodes) > 0
    assert sum(counts.values()) <= limit
    errors = []
    for node in nodes:
        design = np.column_stack((np.ones(len(train)), node.evaluate(train)))
        intercept, slope = np.linalg.lstsq(design, target(train), rcond=None)[0]
        errors.append(np.max(np.abs(intercept + slope * node.evaluate(probe) - target(probe))))
    assert min(errors) < 1e-10


def test_sliced_indices_reuse_paid_words_and_respect_transfer():
    rng = np.random.RandomState(782)
    X = rng.normal(size=(300, 4))
    y = X[:, 0]*X[:, 1] + X[:, 2]*X[:, 3]
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig())
    seen, context = set(), {}
    counts = dict(terms=0, background_fits=0, omp_fits=0, terminal_attempts=0)
    list(engine._quadratic_axes(X, y, list(range(4)), 48, seen, counts, context))
    costs = dict(terms=0, slice_fits=0, direction_fits=0, terminal_attempts=0)
    nodes = list(engine._sliced_index_nodes(X, y, context, 64, set(), costs))
    assert costs["terms"] == 4  # All linear/quadratic words were already paid.
    assert 0 < len(nodes) == costs["terminal_attempts"] and sum(costs.values()) <= 64
    assert any(abs(np.corrcoef(node.evaluate(X), y)[0,1]) > .999999 for node in nodes)


def test_equal_response_ratio_reuses_paid_terms_and_obeys_remaining_budget():
    X = np.random.default_rng(49).uniform(-1., 1., (450, 4))
    y = (X[:, 0]+X[:, 1]) / (2.+X[:, 2])
    train, build, verify = np.split(np.arange(len(X)), [300, 375])
    folds = (build, verify)
    sums = np.array([np.sum((y[ix]-y[ix].mean())**2) for ix in folds])
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig())
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(4)
    context = {}
    counts = dict(terms=0, background_fits=0, omp_fits=0, terminal_attempts=0)
    list(engine._quadratic_axes(X[train], y[train], list(range(4)), 48, set(), counts,
                                sliced_context=context))
    pool, report = engine._sliced_proposals(X, y, train, folds, sums, list("abcd"), set(),
                                            22, context, ratio=True)
    assert report["spent"] == sum(report[k] for k in ("view_screens", "step_fits", "terminal_attempts"))
    assert report["spent"] <= 22 and "background_fits" not in report
    assert any(p.relation_kind == "equal_response_ratio"
               and np.max(abs(p.transform(X[verify])-y[verify])) < 1e-10 for p in pool)


def test_equal_response_ratio_preserves_small_budget_and_reaches_second_view():
    X = np.random.default_rng(71).normal(size=(52, 8))
    residual = X[:, 0] / (2 + abs(X[:, 1]))
    y = residual + .3 * X[:, 2]
    words = [FeatureNode.variable(i) for i in range(8)]
    context = dict(residual=residual, paid=(words, X, np.zeros(8), np.ones(8)))
    engine = SurrogateFeatureEngineer()

    def proposals(budget, discovery_room=None):
        costs = dict(view_screens=0, step_fits=0, terminal_attempts=0)
        nodes = list(engine._equal_response_ratio_nodes(
            X, y, context, budget, set(), costs, discovery_room=discovery_room))
        return nodes, tuple(costs.values())

    small, old_cost = proposals(15)
    assert old_cost == (1, 6, 3)
    assert [n.input_indices for n in small] == [(0, 2), (0, 2, 5), (0, 2, 5, 7)]
    both, new_cost = proposals(16)
    assert new_cost == (2, 12, 2)
    assert both[0].signature == small[0].signature
    assert both[1].operator == "div" and both[1].input_indices == (0, 7)
    assert both[1].depth == 3
    # Three units for a possible handoff leave only 15 for scheduling at stage room 18.
    legacy, legacy_cost = proposals(18, discovery_room=18-3)
    assert [n.signature for n in legacy[:len(small)]] == [n.signature for n in small]
    assert legacy_cost != proposals(18)[1]
    assert proposals(16, discovery_room=19-3) == (both, new_cost)



def test_equal_response_ratio_retains_three_units_only_for_a_ready_challenger(monkeypatch):
    X = np.random.default_rng(718).normal(size=(160, 8))
    y = X[:, 0]**2
    train, build, verify = np.split(np.arange(len(y)), [100, 130])
    folds = build, verify
    words = [FeatureNode.variable(i) for i in range(8)]
    staged = [FeatureNode("square", (w,)) for w in words[:5]]
    context = dict(residual=y[train], beta=np.zeros(9),
                   paid=(words, X[train], np.zeros(8), np.ones(8)))
    engine = SurrogateFeatureEngineer()
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(8)
    monkeypatch.setattr(engine, "_ratio_readout_order", lambda paths: iter(staged))
    sums = np.array([np.sum((y[h]-y[h].mean())**2) for h in folds])

    def run(cap, room, selected):
        seen = set()
        admitted, report = engine._sliced_proposals(
            X, y, train, folds, sums, list("abcdefgh"), seen, cap, context,
            ratio=True, ratio_slot=(room, selected))
        assert staged[0].signature in {p.node.signature for p in admitted}
        assert report["spent"] == 14 + len(seen)
        return seen

    other = {words[-1].signature}
    assert run(19, 19, other) == {n.signature for n in staged[:2]}
    for room, selected in [(23, other), (19, set()), (19, {staged[0].signature})]:
        assert run(19, room, selected) == {n.signature for n in staged}
    assert run(16, 19, other) == {n.signature for n in staged[:2]}


def test_saturated_pair_pruning_only_removes_scored_structural_overlap():
    from itertools import islice
    from mysr.feature_engineering import PairSymmetryCandidate

    engine = SurrogateFeatureEngineer()
    relevance = np.array([.2, .8, .5, .3, .7, .9])
    width = len(relevance)
    order = sorted(range(width), key=lambda i: (-relevance[i], i))
    structural = {n.signature for n, _, _ in islice(engine._structural_nodes(order), 24)}
    ops = engine.config.candidate_operators
    def remove(cap):
        original = engine._pair_directions(width, ops, cap, relevance)
        removed = engine._pairwise_overlap_indices(original, relevance, min(40,cap//6), 24)
        kept = [c for i,c in enumerate(original) if i not in removed]
        overlap = [c for c in original if engine._pair_node(PairSymmetryCandidate(*c)).signature in structural]
        return original, kept, overlap

    original, kept, overlap = remove(12)
    assert len(overlap) >= 2 and kept == [c for c in original if c not in overlap[-2:]]
    assert remove(5)[0] == remove(5)[1]


def test_complete_pair_grid_preserves_retained_perturbation_seeds(monkeypatch):
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig(enable_parameterized_symmetry=False))
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(5)
    engine.dimension_spec_ = None
    X = np.random.default_rng(28).uniform(.5, 2, (60, 5))
    relevance = np.array([.3, .8, .1, .7, .2])
    calls = []
    def invariance(models, matrix, predictions, candidate, seed, lower, upper):
        calls.append(((candidate.operator, candidate.left_index, candidate.right_index), seed))
        return 0., 1., [0.]
    monkeypatch.setattr(engine, "_ensemble_invariance", invariance)
    args = [], X[:30], X[30:], X, [], [], relevance, list("abcde"), 47, *engine._support_bounds(X)
    engine._pairwise_candidates(*args, candidate_budget=60)
    original = dict(calls[::2])
    calls.clear()
    receipt = {}
    engine._pairwise_candidates(*args, candidate_budget=60, structural_budget=24, overlap_report=receipt)
    assert receipt["preserved_seed_indices"] and 0 < receipt["removed"] <= min(24,60//6,40//3)
    assert len(calls)//2 == len(original)-receipt["removed"]
    assert any(seed != 47+1009*i for i, (_,seed) in enumerate(calls[::2]))
    for (key, build), (_, verify) in zip(calls[::2], calls[1::2]):
        assert build == original[key] and verify == build+17


def test_pairwise_support_reuse_preserves_independent_structural_scores(monkeypatch):
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig(
        candidate_operators=("add", "div"), enable_parameterized_symmetry=False,
    ))
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(2)
    engine.dimension_spec_ = None
    rng = np.random.default_rng(105)
    X = rng.normal(size=(60, 2))
    build, verify = np.array_split(rng.permutation(len(X)), 2)
    X[build[0], 1] = 0.0
    y = X.sum(axis=1)
    names = ["a", "b"]
    monkeypatch.setattr(engine, "_ensemble_invariance", lambda *args: (0., 1., [0.]))
    cache = {}
    pairs = engine._pairwise_candidates(
        [], X[build], X[verify], X, [], [], np.ones(2), names, 1,
        *engine._support_bounds(X), pair_support=cache,
    )
    add = next(p for p in pairs if p.operator == "add")
    div = next(p for p in pairs if p.operator == "div" and p.right_index == 1)
    assert not add.accepted and not div.accepted
    nodes = [add.node, div.node]
    monkeypatch.setattr(engine, "_structural_nodes", lambda _: (
        (node, "symmetric_sum", "structural_reduction") for node in nodes
    ))
    support = engine._node_support
    calls = []
    signatures = {node.signature for node in nodes}

    def counted(node, matrix):
        if node.signature in signatures:
            calls.append(node.signature)
        return support(node, matrix)

    for node in nodes:
        values, valid = cache[node.signature]
        for rows in (build, verify):
            expected, mask = support(node, X[rows])
            np.testing.assert_array_equal(valid[rows], mask)
            np.testing.assert_array_equal(values[rows], expected)
    monkeypatch.setattr(engine, "_node_support", counted)
    args = X[build], X, y[build], X[verify], y[verify], names
    reference = engine._structural_basis_candidates(*args)
    assert len(calls) == 6
    calls.clear()
    reused = engine._structural_basis_candidates(*args, pair_context=(cache, build, verify))
    assert calls == []
    assert [p.to_record() for p in reused] == [p.to_record() for p in reference]
    assert reused[0].accepted and not reused[1].accepted


def test_weak_kernel_pair_weight_requires_two_consistent_training_slopes():
    from collections import Counter
    from mysr._kernel_archive import _stable_pair_weight

    g = np.random.default_rng(83).normal(size=84)
    costs = Counter()
    assert _stable_pair_weight(g, -1.5*g, costs) == -1.5
    assert costs["calibrations"] == 2
    h = g.copy()
    h[1::2] *= 2.0
    assert _stable_pair_weight(g, h, costs) is None
    assert costs["calibrations"] == 4
    assert _stable_pair_weight(g, np.zeros_like(g), costs) is None
    assert costs["calibrations"] == 4


def test_weak_kernel_archives_a_composite_within_remaining_budget(monkeypatch):
    from mysr._kernel_archive import archive_kernel_blocks

    X = np.random.default_rng(23).uniform(-1, 1, (260, 4))
    train, build, verify = np.split(np.arange(len(X)), [170, 215])
    y = (X[:, 0] + X[:, 1]) * (X[:, 2] - X[:, 3])
    engine = SurrogateFeatureEngineer()
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(4)
    engine.dimension_spec_ = None
    engine.proposals_ = []
    engine.report_ = dict(
        observed_extension_counts={}, projected_surrogate={}, candidate_budgets={"structural": 892},
        observed_shifted_ratio={"readouts": 0}, support_split={"attempts": 0})
    monkeypatch.setattr(engine, "_archive_output_proposals", lambda pool, seed: engine.proposals_.extend(pool))

    def run(target):
        archive_kernel_blocks(engine, X, target, train, (build, verify), list("abcd"), 1, 23, 112)
        return engine.report_["weak_kernel_archive"]

    report = run(y)
    assert any(abs(np.corrcoef(p.node.evaluate(X), y)[0, 1]) > .999999 for p in engine.proposals_)
    assert report["spent"] == sum(report["costs"].values()) <= report["budget"] == 128
    assert sum(report["prior_costs"].values()) + report["spent"] <= engine.config.max_total_candidates
    assert report["handoff_reserved"] == report["handoff_spent"] == 0
    original_archive = [p.node.signature for p in engine.proposals_]
    engine.proposals_.clear()
    tight = archive_kernel_blocks(
        engine, X, y, train, (build, verify), list("abcd"), 1, 23, 112, selected=[])
    tight_report = engine.report_["weak_kernel_archive"]
    assert tight_report["literal_refinement"]["budget"] == tight_report["literal_refinement"]["spent"] == 0
    assert tight is None and tight_report["handoff_budget"] == tight_report["handoff_spent"] == 0
    assert [p.node.signature for p in engine.proposals_] == original_archive
    engine.report_["candidate_budgets"]["structural"] -= 4
    engine.proposals_.clear()
    appended = archive_kernel_blocks(
        engine, X, y, train, (build, verify), list("abcd"), 1, 23, 112, selected=[])
    receipt = engine.report_["weak_kernel_archive"]
    assert appended in engine.proposals_ and receipt["handoff"]["appended"]
    assert [receipt[k] for k in ("first_stage_spent", "second_stage_spent")] == [
        report[k] for k in ("first_stage_spent", "second_stage_spent")]
    assert abs(np.corrcoef(appended.node.evaluate(X), y)[0, 1]) > .999999
    assert [p.node.signature for p in engine.proposals_] == original_archive
    assert receipt["discovery_budget"] == receipt["discovery_spent"] == 128
    assert 2 <= receipt["handoff_spent"] <= receipt["handoff_budget"] == 4
    assert receipt["handoff_reserved"] == 0
    assert receipt["discovery_spent"] + receipt["handoff_spent"] == receipt["spent"] <= receipt["budget"] == receipt["global_balance"] == 132
    from dataclasses import replace
    engine.config = replace(engine.config, max_composition_candidates=12)
    capped = run(y)
    assert capped["budget"] == 12 and capped["spent"] == 0
    engine.config = SurrogateEngineConfig()
    control = run(X[:, 0] + 2*X[:, 1])
    assert control["passed"] == 0 and control["spent"] == 1


def test_actual_ordinary_tail_pays_for_post_discovery_handoff(monkeypatch):
    from mysr._kernel_archive import archive_kernel_blocks

    X = np.random.default_rng(23).uniform(-1, 1, (260, 4))
    train, build, verify = np.split(np.arange(len(X)), [170, 215])
    y = (X[:, 0] + X[:, 1]) * (X[:, 2] - X[:, 3])
    e = SurrogateFeatureEngineer()
    e.dimension_spec_ = None
    e.complexity_spec_ = FeatureComplexitySpec.from_user(4)
    args = X, y, train, build, verify, list("abcd"), 32, 40
    original, actual, old_context, new_context = {}, {}, {}, {}
    e._observed_structural_candidates(*args, extension_report=original, subspace_context=old_context)
    e._observed_structural_candidates(*args, extension_report=actual, subspace_context=new_context,
                                      ordinary_handoff_slots=4, allow_residual_donor=True)
    assert old_context["seen"] == new_context["seen"]
    assert original["moment"] == actual["moment"]
    assert actual["ordinary"]["funded_tail"] == 4
    binary = actual["ordinary"]["residual_funded"]
    assert binary == 0  # This short ordinary stream cannot fund a late split.
    assert original["ordinary"]["attempted"] - actual["ordinary"]["attempted"] == 4 + binary
    e.report_ = dict(observed_extension_counts=actual, projected_surrogate={},
                     candidate_budgets={"structural": 857}, observed_shifted_ratio={"readouts": 0},
                     support_split={"attempts": 0})
    e.proposals_ = []
    monkeypatch.setattr(e, "_archive_output_proposals", lambda pool, seed: e.proposals_.extend(pool))
    added = archive_kernel_blocks(e, X, y, train, (build, verify), list("abcd"), 1, 23, 112, selected=[])
    report = e.report_["weak_kernel_archive"]
    assert report["ordinary_tail_funded"] == 4 and report["global_balance"] == 127 + binary
    assert report["discovery_budget"] == min(128, 123 + binary)
    assert report["discovery_spent"] <= report["discovery_budget"]
    assert added is not None and 2 <= report["handoff_spent"] <= 4
    assert sum(report["prior_costs"].values()) + report["spent"] <= e.config.max_total_candidates
    monkeypatch.setattr(e, "_observed_extensions", lambda *args: iter(()))
    unused = {}
    e._observed_structural_candidates(*args, extension_report=unused, ordinary_handoff_slots=4, allow_residual_donor=True)
    assert unused["ordinary"]["funded_tail"] == unused["ordinary"]["residual_funded"] == 0


def test_nuisance_kernel_spends_only_final_balance_and_rejects_roundoff(monkeypatch):
    from mysr._kernel_archive import archive_nuisance_blocks

    X = np.random.default_rng(311).uniform(-1, 1, (300, 5))
    train, build, verify = np.split(np.arange(len(X)), [200, 250])
    raw = np.column_stack((np.ones(len(X)), X))
    engine = SurrogateFeatureEngineer()
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(5)
    engine.dimension_spec_ = None
    engine.proposals_ = []
    monkeypatch.setattr(engine, "_archive_output_proposals", lambda p, seed: engine.proposals_.extend(p))
    shallow = dict(budget=150, raw_readouts=5, attempts=5, conditional_readouts=2,
                   quadratic=dict(terms=3, background_fits=1, omp_fits=1, terminal_attempts=1),
                   ratio_constant_refinement=dict(spent=4))

    def run(y, *, reuse=True):
        beta = np.linalg.lstsq(raw[train], y[train], rcond=None)[0] if reuse else None
        archive_nuisance_blocks(engine, X, y, train, (build, verify), list("abcde"), 1, 23, beta, shallow)
        return shallow["nuisance_kernel_archive"]

    main = 12*X[:, 0]+2*X[:, 0]**3
    control = run(main)
    assert control["dominant_column"] == 0 and control["spent"] == 2 and control["passed"] == 0
    result = run(main + (X[:, 1]+X[:, 2])*(X[:, 3]-X[:, 4]))
    assert result["prior_spent"] == 22 and result["budget"] == 128
    assert result["spent"] == sum(result["costs"].values()) <= result["budget"]
    assert result["passed"] and all(p.relation_kind == "nuisance_kernel_block" for p in engine.proposals_)
    engine.proposals_.clear()
    shallow["quadratic"] = dict.fromkeys(shallow["quadratic"], 0)
    fresh = run(main + (X[:, 1]+X[:, 2])*(X[:, 3]-X[:, 4]), reuse=False)
    assert fresh["passed"] and fresh["costs"]["raw_background_fit"] == 1
    assert fresh["spent"] == sum(fresh["costs"].values()) <= fresh["budget"]
    shallow["attempts"] += 112
    assert run(main)["spent"] == 0


def test_refine_archived_ratio_constant_improves_both_folds_with_four_steps():
    engine = SurrogateFeatureEngineer()
    engine.dimension_spec_ = None
    X = np.random.default_rng(23).uniform(-1., 1., (480, 3))
    train, build, verify = np.split(np.arange(len(X)), [320, 400])
    a, b, c = [FeatureNode.variable(i) for i in range(3)]
    node = FeatureNode("div", (FeatureNode("mul", (a, b)),
                               FeatureNode("add", (FeatureNode.constant(3.), c))))
    y = X[:, 0]*X[:, 1]/(2.72 + X[:, 2])
    raw = np.column_stack((np.ones(len(X)), X))
    raw_beta = np.linalg.lstsq(raw[train], y[train], rcond=None)[0]
    col = node.evaluate(X)
    z = (col - col[train].mean()) / col[train].std()
    design = np.column_stack((raw, z, z*z, z**3))
    error = y - design @ np.linalg.lstsq(design[train], y[train], rcond=None)[0]
    folds = (build, verify)
    sums = np.array([np.sum((y[ix] - y[ix].mean())**2) for ix in folds])
    scores = 1 - np.array([error[ix] @ error[ix] for ix in folds])/sums
    engine.proposals_ = [FeatureProposal(
        "div", 0, 1, "parent", "parent", 0., min(scores), 1., True, node=node,
        relation_kind="equal_response_ratio", depth=node.depth,
        construction_score=scores[0], validation_score=scores[1])]
    costs = {}
    refined = engine._refine_ratio_constant(X, y, train, folds, sums, ["a", "b", "c"], raw_beta, costs)
    assert refined is not None and refined.relation_kind == "refined_ratio_constant"
    assert refined.construction_score > scores[0] and refined.validation_score > scores[1]
    assert np.linalg.norm(refined.node.evaluate(X) - y)/np.linalg.norm(y) < 1e-3
    assert [costs[k] for k in ("affine_denominator", "equal_response_fit",
                               "profile_step", "terminal_fit")] == [1, 1, 1, 1]


def test_equal_response_ratio_skips_roundoff_only_linear_residual():
    X = np.random.default_rng(73).normal(size=(450, 4))
    y = 2.7 + X @ np.array([1.2, -0.7, 3.1, -1.6])
    train, build, verify = np.split(np.arange(len(X)), [300, 375])
    folds = (build, verify)
    sums = np.array([np.sum((y[ix]-y[ix].mean())**2) for ix in folds])
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig())
    context = {}
    counts = dict(terms=0, background_fits=0, omp_fits=0, terminal_attempts=0)
    list(engine._quadratic_axes(X[train], y[train], list(range(4)), 48, set(), counts,
                                sliced_context=context))
    error = y - np.column_stack((np.ones(len(X)), X)) @ context["beta"]
    floor = np.array([error[ix] @ error[ix] for ix in folds])
    assert np.all(floor <= np.finfo(float).eps * sums)
    pool, report = engine._sliced_proposals(X, y, train, folds, sums, list("abcd"), set(),
                                            22, context, ratio=True)
    assert pool == [] and report["spent"] == 0


def test_weighted_transfer_only_consumes_scored_duplicate_slots(monkeypatch):
    X = np.random.RandomState(8).normal(size=(40, 5))
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig(
        max_composition_depth=2, composition_operators=("add", "sub", "mul"),
        candidate_unary_operators=("square", "cube"),
    ))
    engine._assembly_context = {}
    def score(node, sources, x, domain, y, verify, vy, names, kind, refs):
        return FeatureProposal(node.operator, 0, 1, node.signature, node.signature, 0., 0., 1., True,
                               feature_kind=kind, node=node, construction_score=.9, validation_score=.9)
    monkeypatch.setattr(engine, "_composition_proposal", score)
    engine._composition_candidates(X, X, X[:, 0], X, X[:, 0], list("abcde"), [], candidate_budget=360)
    layer = engine.composition_search_layers_[-1]
    assert layer["transfer_duplicates"] > 0
    assert layer["score_duplicates"] + layer["transfer_duplicates"] == sum(layer["polynomial_duplicates"].values())
    assert 0 < layer["weighted_reserved"] == min(16, layer["score_duplicates"])
    assert layer["generated_count"] + sum(engine._assembly_context[k] for k in (
        "closure_slots", "sliced_slots", "weighted_slots")) == 180


def test_polynomial_equivalence_and_source_dependent_acceptance():
    from dataclasses import replace

    a,b,c = map(FeatureNode.variable, range(3))
    def op(name, *args):
        return FeatureNode(name, args)
    key = SurrogateFeatureEngineer._polynomial_key
    lhs = op("mul", a, op("add", b, c))
    rhs = op("add", op("mul", c, a), op("mul", b, a))
    assert key(lhs) == key(rhs)
    assert key(op("square", a)) == key(op("mul", a, a)) == key(FeatureNode.power(a, 2.))
    assert key(op("add", a, op("sub", b, b))) != key(a)
    assert key(op("div", a, b)) is None
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig())
    prior = FeatureProposal("mul", 0, 1, "prior", "prior", 0., 0., 1., False,
                            node=lhs, construction_score=.9, validation_score=.9,
                            rejection_reason="insufficient_composition_gain")
    # A different pair of parents may clear the improvement gate.
    assert engine._polynomial_evidence(prior) is None
    assert engine._polynomial_evidence(replace(prior, construction_score=0.)) == "below_score"
    assert engine._polynomial_evidence(replace(prior, construction_score=0., support_fraction=.8)) is None
    assert engine._polynomial_evidence(replace(prior, accepted=True)) == "accepted"


def test_weak_sliced_index_charges_dictionary_and_background():
    rng = np.random.RandomState(782)
    X = rng.normal(size=(480, 4))
    target = X[:, 0]*X[:, 1] + X[:, 2]*X[:, 3]
    train, build, verify = np.split(np.arange(len(X)), [300, 390])
    folds = (build, verify)
    sums = np.array([np.sum((target[ix]-target[ix].mean())**2) for ix in folds])
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig())
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(X.shape[1])
    pool, receipt = engine._sliced_proposals(X, target, train, folds, sums, list("abcd"), set(), 128)
    assert receipt["background_fits"] == 1 and receipt["terms"] == 18
    assert receipt["spent"] == sum(receipt[k] for k in (
        "terms", "background_fits", "slice_fits", "direction_fits", "terminal_attempts"))
    assert receipt["spent"] <= receipt["budget"]
    assert any(abs(np.corrcoef(p.transform(X), target)[0, 1]) > .999999 for p in pool)


def test_anchor_partner_keeps_disjoint_word_and_respects_shared_budget():
    rng = np.random.RandomState(22)
    X = rng.normal(size=(120, 3))
    a, b, c = map(FeatureNode.variable, range(3))
    anchor = FeatureNode("add", (a, b))
    proposal = FeatureProposal("add", 0, 1, "anchor", anchor.signature, 0., 0., 1., True, node=anchor)
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig(
        candidate_unary_operators=("sin",), enable_unary_composition=True, enable_power_composition=False,
    ))
    target = anchor.evaluate(X) * np.sin(X[:, 2])
    seen = {engine._composition_node("mul", anchor, c).signature}
    costs = dict(anchor_fits=0, word_checks=0, terminal_attempts=0)
    nodes = list(engine._anchor_partner_nodes(X, target, [proposal], 4, seen, costs))
    assert costs == dict(anchor_fits=1, word_checks=1, terminal_attempts=1)
    assert len(nodes) == 1
    np.testing.assert_allclose(nodes[0].evaluate(X), target)


def test_weak_anchor_partner_tries_multiplication_before_shared_wrappers():
    X = np.random.RandomState(37).normal(size=(120, 3))
    a, b, c = map(FeatureNode.variable, range(3))
    inner = FeatureNode("add", (a, b))
    anchor = FeatureNode("sin", (inner,))
    selected = [FeatureProposal("sin", 0, 1, "anchor", anchor.signature, 0., 0., 1., True, node=anchor)]
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig(
        candidate_unary_operators=("sin",), enable_unary_composition=True, enable_power_composition=False,
    ))
    y = anchor.evaluate(X) - np.sin(X[:, 2])
    costs = dict(anchor_fits=0, word_checks=0, terminal_attempts=0)
    nodes = list(engine._anchor_partner_nodes(X, y, selected, 20, set(), costs, paired_wrappers=True))
    assert [n.operator for n in nodes] == ["mul", "mul", "add", "sub"]
    assert costs["attempts_by_phase"] == {"first": 2, "paired": 2}
    np.testing.assert_allclose(nodes[-1].evaluate(X), y)


@pytest.mark.parametrize("operators, expected", [(("sin", "cos"), 10), (("sin",), 5)])
def test_final_layer_closure_reserves_only_actual_unary_requests(monkeypatch, operators, expected):
    X = np.random.RandomState(208).normal(size=(40, 5))
    names = [f"x{i}" for i in range(5)]
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig(
        max_composition_depth=1, candidate_unary_operators=operators, enable_power_composition=False,
    ))
    def score(node, sources, construction, domain, y, validation, validation_y, names, kind, references):
        return FeatureProposal(node.operator, 0, 1, node.signature, node.signature,
                               0., 0., 1., True, feature_kind=kind, node=node)
    monkeypatch.setattr(engine, "_composition_proposal", score)
    def generate():
        return engine._composition_candidates(X, X, X[:, 0], X, X[:, 0], names, [], candidate_budget=30)
    original = generate()
    engine._assembly_context = {}
    reduced = generate()
    def binaries(pool):
        return [p.node.signature for p in pool if p.feature_kind == "recursive_composition"]
    assert len(binaries(original)) == 20
    assert binaries(reduced) == binaries(original)
    layer = engine.composition_search_layers_[-1]
    assert layer["closure_allowance"] == 10
    assert layer["closure_reserved"] == engine._assembly_context["closure_slots"] == expected
    assert len(original) - len(reduced) == expected


def test_retained_pairs_emit_both_wraps_and_unused_column_within_budget():
    X = np.random.RandomState(176).normal(size=(640, 5))
    a, b, c, d, extra = map(FeatureNode.variable, range(5))
    left, right = FeatureNode("add", (a, b)), FeatureNode("add", (c, d))
    selected = [FeatureProposal("add", i, i+1, n.signature, n.signature, 0., 0., 1., True, node=n)
                for i, n in zip((0, 2), (left, right))]
    engine = SurrogateFeatureEngineer(SurrogateEngineConfig(candidate_unary_operators=("sin",)))
    mul = engine._composition_node
    prod = mul("mul", left, right)
    y = prod.evaluate(X) + X[:, 4]
    costs = dict(anchor_fits=0, pair_checks=0, product_fits=0, column_checks=0, terminal_attempts=0)
    nodes = list(engine._retained_pair_nodes(X, y, selected, 24, set(), costs))
    signatures = {n.signature for n in nodes}
    assert mul("mul", FeatureNode("sin", (left,)), right).signature in signatures
    assert mul("mul", left, FeatureNode("sin", (right,))).signature in signatures
    assert mul("add", prod, extra).signature in signatures
    assert costs["terminal_attempts"] == len(nodes)
    assert sum(costs.values()) <= 24


def test_conditional_shallow_replacement_uses_final_slot_and_discards_fit_context():
    from types import SimpleNamespace

    rng = np.random.RandomState(312)
    X = rng.normal(size=(360, 2))
    a, b = map(FeatureNode.variable, range(2))
    proposals = []
    for i, op in enumerate(("add", "abs", "mul")):
        node = FeatureNode(op, (a,) if op == "abs" else (a, b))
        proposals.append(FeatureProposal(op, 0, 1, op, node.signature, 0., 0., 1., True,
                                         improvement_score=3.-i, node=node))
    y = X[:, 0] + proposals[-1].transform(X)
    train, build, verify = np.array_split(np.arange(len(y)), 3)
    sums = np.array([np.sum((y[ix] - y[ix].mean())**2) for ix in (build, verify)])
    report = {"conditional_readouts": 0}
    def select(selected):
        return SurrogateFeatureEngineer._conditional_challenger(
            X, y, train, (build, verify), sums, selected, proposals[2:], report,
        )
    engine = SimpleNamespace(accepted_proposals_=proposals[:2], proposals_=proposals,
                             report_={}, _assembly_context={"select": select})
    ensemble = FeatureEngineeringEnsemble([("surrogate", engine)], ["a", "b"], max_generated_features=2)
    assert report["conditional_readouts"] == 2
    assert not hasattr(engine, "_assembly_context")
    assert ensemble.get_feature_names_out() == ["a", "b", "add", "mul"]
    np.testing.assert_allclose(ensemble.transform(X[:3])[:, -1], proposals[-1].transform(X[:3]))


def test_weak_sliced_open_slot_appends_one_and_replays_without_full_selector():
    from types import SimpleNamespace

    a, b = map(FeatureNode.variable, range(2))
    nodes = [FeatureNode(op, (a,b)) for op in ("add","sub","mul")]
    proposals = [FeatureProposal(n.operator, 0, 1, n.operator, n.signature, 0., 0., 1., True,
                                 node=n, improvement_score=float(i),
                                 relation_kind="sliced_index" if i else None)
                 for i,n in enumerate(nodes)]
    def unexpected(_):
        raise AssertionError("Appending to an open slot must happen after full-slot arbitration")
    engine = SimpleNamespace(accepted_proposals_=proposals[:1], proposals_=proposals,
                             report_={"weak_sliced_index": {"passed": 2}}, _assembly_context={"select": unexpected})
    ensemble = FeatureEngineeringEnsemble([("surrogate", engine)], ["a","b"], max_generated_features=2)
    assert ensemble.get_feature_names_out() == ["a","b","add","mul"]
    X = np.array([[1.,2.],[-3.,4.]])
    np.testing.assert_allclose(ensemble.transform(X), np.column_stack((X, X.sum(axis=1), X.prod(axis=1))))


def test_ratio_replacement_replays_only_after_matching_both_prior_replacements():
    from types import SimpleNamespace

    a, b = map(FeatureNode.variable, range(2))
    nodes = [FeatureNode(op, (a, b)) for op in ("add", "sub", "mul", "div", "hypot")]
    props = [FeatureProposal(n.operator, 0, 1, n.operator, n.signature, 0., 0., 1., True,
                             node=n, improvement_score=5.-i) for i,n in enumerate(nodes)]
    keys = [n.signature for n in nodes]
    engine = SimpleNamespace(accepted_proposals_=props[:2], proposals_=props, report_={},
                             _shallow_replacement=((keys[0], keys[1]), props[2]),
                             _closure_replacement=((keys[0], keys[2]), 0, props[4]),
                             _ratio_replacement=((keys[4], keys[2]), 1, props[3]))
    def assemble():
        return FeatureEngineeringEnsemble([("surrogate", engine)], ["a","b"], max_generated_features=2)

    X = np.array([[3., 4.], [-6., 2.]])
    ensemble = assemble()
    assert ensemble.get_feature_names_out() == ["a","b","hypot","div"]
    np.testing.assert_allclose(ensemble.transform(X)[:, -1], X[:,0]/X[:,1])
    engine._ratio_replacement = ((keys[0], keys[1]), 1, props[3])
    assert assemble().get_feature_names_out() == ["a","b","hypot","mul"]


def test_closure_slot_clips_to_train_and_replays_nonfinal_replacement():
    from types import SimpleNamespace

    rng = np.random.RandomState(56)
    train, build, verify = np.array_split(np.arange(360), 3)
    X = rng.uniform(-1., 1., (360, 2))
    X[build[0]] = [50., 45.]
    a, b = map(FeatureNode.variable, range(2))
    proposals = []
    for i, op in enumerate(("add", "abs", "mul")):
        node = FeatureNode(op, (a,) if op == "abs" else (a, b))
        proposals.append(FeatureProposal(op, 0, 1, op, node.signature, 0., 0., 1., True,
                                         improvement_score=3.-i, node=node))
    def clipped(p):
        col = p.transform(X)
        return np.clip(col, col[train].min(), col[train].max())
    y = clipped(proposals[1]) + clipped(proposals[2])
    folds = (build, verify)
    sums = np.array([np.sum((y[ix]-y[ix].mean())**2) for ix in folds])
    report = dict(budget=3)
    replacement = SurrogateFeatureEngineer._compare_closure_slot(
        X, y, train, folds, sums, proposals[:2], proposals[2:], True, report,
    )
    assert replacement[1] == 0 and report["spent"] == 3
    np.testing.assert_allclose(report["candidates"][0]["r2"], [1., 1.], atol=1e-10)
    engine = SimpleNamespace(accepted_proposals_=proposals[:2], proposals_=proposals,
                             report_={}, _closure_replacement=replacement)
    ensemble = FeatureEngineeringEnsemble([("surrogate", engine)], ["a", "b"], max_generated_features=2)
    assert ensemble.get_feature_names_out() == ["a", "b", "mul", "abs"]
    np.testing.assert_allclose(ensemble.transform(X)[:, -2], proposals[2].transform(X))


def test_wide_projected_surrogate_replaces_only_the_last_training_slot(monkeypatch):
    import pickle
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import LinearRegression

    rng = np.random.RandomState(418)
    X = rng.normal(size=(600, 16))
    active = (1, 5, 10, 14)
    y = X[:, active].sum(axis=1)
    config = SurrogateEngineConfig(enable_parameterized_symmetry=False)
    engine = SurrogateFeatureEngineer(config, random_state=19)
    calls = []

    def train(inputs, target, seed):
        calls.append((inputs.shape[1], seed))
        engine._last_surrogate_retry_count = 0
        model = DummyRegressor(strategy="mean") if len(calls) < 3 else LinearRegression()
        return model.fit(inputs, target)

    monkeypatch.setattr(engine, "_fit_surrogate", train)
    monkeypatch.setattr(engine, "_observed_structural_candidates", lambda *args, **kwargs: ([], 0))
    engine.fit(X, y)
    first_seed = int(np.random.RandomState(19).randint(0, 2**31-1))
    assert calls == [(16, first_seed), (16, first_seed+7919), (4, first_seed+2*7919)]
    report = engine.report_["projected_surrogate"]
    assert tuple(report["columns"]) == active and report["qualified"]
    assert engine.report_["surrogate_quality_fraction"] == 0.
    restored = pickle.loads(pickle.dumps(engine.surrogates_[-1]))
    np.testing.assert_allclose(restored.predict(X), y, atol=1e-10)


def test_compact_search_keeps_original_indices_seen_and_full_raw_floor(monkeypatch):
    rng = np.random.RandomState(706)
    X = rng.uniform(-1., 1., (540, 10))
    active = (1, 4, 6, 9)
    y = X[:, 1] * X[:, 9]
    X[:, 2] = y  # Excluded from nomination but present in the raw baseline.
    train, build, verify = np.split(np.arange(len(y)), [340, 440])
    names = [f"x{i}" for i in range(X.shape[1])]
    engine = SurrogateFeatureEngineer()
    engine.dimension_spec_ = None
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(len(names))
    context = {}
    engine._observed_structural_candidates(X, y, train, build, verify, names, 16,
                                           subspace_context=context)
    old = set(context["seen"])
    tried = []
    check = engine._dimension_check
    def record(node):
        tried.append(node)
        return check(node)
    monkeypatch.setattr(engine, "_dimension_check", record)
    report = {}
    proposals, _ = engine._observed_structural_candidates(
        X, y, train, build, verify, names, 40, 32, allowed_indices=active,
        reuse_context=context, extension_report=report,
    )
    assert tried and not proposals
    assert all(set(p.input_indices).issubset(active) and p.signature not in old for p in tried)
    assert max(i for p in tried for i in p.input_indices) == 9
    assert report["structure_attempts"] <= 40 and report["composition_attempts"] <= 32
    assert len(context["seen"] - old) == report["structure_attempts"] + report["composition_attempts"]


def test_low_quality_surrogate_returns_no_candidates():
    X = _positive_data(2)
    y = np.random.RandomState(2).normal(size=X.shape[0])
    config = SurrogateEngineConfig(surrogate_min_r2=0.95, max_iter=300)
    engineer = SurrogateFeatureEngineer(config, random_state=2).fit(X, y)

    assert engineer.accepted_proposals_ == []
    assert engineer.report_["status"] == "surrogate_quality_insufficient"


def test_division_candidate_rejects_zero_domain():
    X = _positive_data(3)
    X[0, 1] = 0.0
    y = X[:, 0] + X[:, 1]
    config = SurrogateEngineConfig(
        candidate_operators=("div",),
        surrogate_min_r2=0.70,
        invariance_min_score=0.0,
        max_iter=1000,
        enable_structural_basis=False,
        enable_anti_invariance=False,
        enable_gradient_probes=False,
        enable_structural_unary_basis=False,
        enable_unary_composition=False,
        enable_recursive_composition=False,
        enable_power_composition=False,
        candidate_unary_operators=(),
    )
    engineer = SurrogateFeatureEngineer(config, random_state=3).fit(X, y)

    assert engineer.accepted_proposals_ == []
    assert engineer.proposals_[0].rejection_reason == "unsafe_division_domain"


def test_transform_replays_accepted_feature_on_new_rows():
    X = _positive_data(4)
    y = X[:, 0] - X[:, 1]
    config = SurrogateEngineConfig(
        candidate_operators=("sub",),
        surrogate_min_r2=0.75,
        invariance_min_score=0.86,
        max_iter=1000,
        enable_structural_basis=False,
        enable_anti_invariance=False,
        enable_gradient_probes=False,
        enable_structural_unary_basis=False,
        enable_unary_composition=False,
        enable_recursive_composition=False,
        enable_power_composition=False,
        candidate_unary_operators=(),
        max_generated_features=1,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=4).fit(
        X,
        y,
        variable_names=["a", "b", "c"],
    )
    new_X = X[:5]
    transformed = engineer.transform(new_X)

    assert transformed.shape == (5, 4)
    np.testing.assert_allclose(transformed[:, -1], new_X[:, 0] - new_X[:, 1])
    assert engineer.get_feature_names_out()[-1] == "afe_sub_0_1"


def test_regressor_always_injects_accepted_features():
    X = _positive_data(5)
    y = X[:, 0] - X[:, 1]
    surrogate = SurrogateEngineConfig(
        candidate_operators=("sub",),
        surrogate_min_r2=0.75,
        invariance_min_score=0.86,
        max_iter=1000,
        enable_structural_basis=False,
        enable_anti_invariance=False,
        enable_gradient_probes=False,
        enable_structural_unary_basis=False,
        enable_unary_composition=False,
        enable_recursive_composition=False,
        enable_power_composition=False,
        candidate_unary_operators=(),
        max_generated_features=1,
    )
    common = {
        "surrogate_engine": surrogate,
        "feat_engine": FEATEngineConfig(enabled=False),
    }

    model = MySRRegressor(
        auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(**common),
    )
    model.feature_names_in_ = np.asarray(["a", "b", "c"])
    model.display_feature_names_in_ = model.feature_names_in_
    model.nout_ = 1
    result = model._pre_transform_training_data(
        X,
        y,
        model.feature_names_in_,
        None,
        None,
        None,
        check_random_state(5),
    )
    assert result[0].shape == (X.shape[0], X.shape[1] + 1)
    assert result[2][-1] == "afe_sub_0_1"
    assert model.feature_engineering_report_["accepted_count"] == 1


def test_feature_engineering_mode_is_rejected():
    with pytest.raises(TypeError, match="mode"):
        FeatureEngineeringConfig(mode="suggest")
    from mysr.feature_engineering import coerce_feature_engineering_config

    with pytest.raises(ValueError, match="mode was removed"):
        coerce_feature_engineering_config({"mode": "augment"})


def test_feature_usage_reconciles_hof_lineage_into_report():
    model = MySRRegressor(auto_feature_engineering=True)
    model.feature_engineering_report_ = {
        "engineered_feature_metadata": [
            {"name": "afe_sub_0_1"},
            {"name": "afe_mul_0_1"},
        ]
    }
    model.engineered_feature_names_ = ["afe_sub_0_1", "afe_mul_0_1"]
    model.engineered_feature_metadata_ = [
        {"name": "afe_sub_0_1"},
        {"name": "afe_mul_0_1"},
    ]
    model.equations_ = pd.DataFrame(
        {
            "equation": ["afe_sub_0_1 + x0", "afe_mul_0_1__2 + x0"],
            "sympy_format": ["afe_sub_0_1 + x0", "afe_mul_0_1__2 + x0"],
        }
    )

    model._record_feature_engineering_usage()

    assert model.feature_engineering_report_["feature_usage"] == {
        "hof_equation_count": 2,
        "referenced_features": {"afe_sub_0_1": 1, "afe_mul_0_1": 0},
        "referenced_count": 1,
    }
    assert model.engineered_feature_metadata_[0]["selected_in_hof"] is True
    assert model.engineered_feature_metadata_[1]["selected_in_hof"] is False
    assert model.feature_engineering_report_["engineered_feature_metadata"][0][
        "selected_in_hof"
    ] is True


def test_regressor_disabled_feature_engineering_exposes_raw_augmented_names():
    X = _positive_data(5)
    y = X[:, 0] - X[:, 1]
    model = MySRRegressor(auto_feature_engineering=False)
    model.feature_names_in_ = np.asarray(["a", "b", "c"])
    model.display_feature_names_in_ = model.feature_names_in_
    model.nout_ = 1

    result = model._pre_transform_training_data(
        X,
        y,
        model.feature_names_in_,
        None,
        None,
        None,
        check_random_state(5),
    )

    assert result[0].shape == X.shape
    np.testing.assert_array_equal(
        model.augmented_feature_names_, np.asarray(["a", "b", "c"])
    )


def test_constrained_feature_engineering_requires_dimensions():
    X = _positive_data(6)
    y = X[:, 0] - X[:, 1]
    model = MySRRegressor(
        formula_type="theoretical",
        auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(),
    )
    model.feature_names_in_ = np.asarray(["a", "b", "c"])
    model.display_feature_names_in_ = model.feature_names_in_
    model.nout_ = 1
    with pytest.raises(ValueError, match="requires X_dimensions"):
        model._pre_transform_training_data(
            X,
            y,
            model.feature_names_in_,
            None,
            None,
            None,
            check_random_state(6),
        )


@pytest.mark.parametrize("formula_type", ["semi_theoretical", "theoretical"])
def test_constrained_feature_dimensions_use_internal_compatibility_gate(formula_type):
    model = MySRRegressor()
    length = [1, 0, 0, 0, 0, 0, 0]
    time = [0, 0, 1, 0, 0, 0, 0]
    spec = model._make_feature_dimension_spec(
        formula_type, [length, length, time], length
    )
    assert spec is not None
    assert spec.policy == "compatible"

    valid_product = FeatureNode("mul", (FeatureNode.variable(0), FeatureNode.variable(1)))
    invalid_sum = FeatureNode("add", (FeatureNode.variable(0), FeatureNode.variable(2)))
    valid, product_dimension, reason = spec.validate(valid_product)
    assert valid and reason is None
    assert "length" in product_dimension
    invalid, _, reason = spec.validate(invalid_sum)
    assert not invalid
    assert reason == "dimension_constraint"


def test_constrained_augment_injects_feature_dimension_and_complexity_metadata():
    X = _positive_data(6)
    y = X[:, 0] - X[:, 1]
    surrogate = SurrogateEngineConfig(
        candidate_operators=("sub",),
        surrogate_min_r2=0.75,
        invariance_min_score=0.86,
        max_iter=1000,
        enable_structural_basis=False,
        enable_anti_invariance=False,
        enable_gradient_probes=False,
        enable_structural_unary_basis=False,
        enable_unary_composition=False,
        enable_recursive_composition=False,
        enable_power_composition=False,
        candidate_unary_operators=(),
        max_generated_features=1,
    )
    model = MySRRegressor(
        formula_type="theoretical",
        auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(
            surrogate_engine=surrogate,
            feat_engine=FEATEngineConfig(enabled=False),
        ),
    )
    model.feature_names_in_ = np.asarray(["a", "b", "c"])
    model.display_feature_names_in_ = model.feature_names_in_
    model.nout_ = 1
    length = [1, 0, 0, 0, 0, 0, 0]
    result = model._pre_transform_training_data(
        X,
        y,
        model.feature_names_in_,
        None,
        [length, length, length],
        length,
        check_random_state(6),
    )
    assert result[0].shape == (X.shape[0], 4)
    assert result[4] == [tuple(length)] * 4
    assert result[3] == [1.0, 1.0, 1.0, 3.0]
    assert model.engineered_feature_metadata_[0]["dimension"] == "length"


def test_ai_feynman_composition_discovers_square_of_pairwise_reduction():
    rng = np.random.RandomState(21)
    X = rng.uniform(-1.0, 1.0, size=(360, 3))
    y = (X[:, 0] - X[:, 1]) ** 2
    config = SurrogateEngineConfig(
        candidate_operators=("sub",),
        candidate_unary_operators=("square",),
        surrogate_min_r2=0.75,
        invariance_min_score=0.80,
        composition_min_score=0.20,
        composition_min_improvement=0.02,
        max_composition_depth=2,
        max_iter=1200,
        max_generated_features=5,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=21).fit(
        X, y, variable_names=["x1", "x2", "noise"]
    )

    assert any(
        proposal.feature_kind == "unary_composition"
        and proposal.expression == "((x1 - x2))^2"
        and proposal.accepted
        for proposal in engineer.accepted_proposals_
    )
    transformed = engineer.transform(X[:7])
    square_proposal = next(
        proposal
        for proposal in engineer.accepted_proposals_
        if proposal.expression == "((x1 - x2))^2"
    )
    square_column = X.shape[1] + engineer.accepted_proposals_.index(square_proposal)
    np.testing.assert_allclose(
        transformed[:, square_column], square_proposal.transform(X[:7])
    )
    assert (
        engineer.report_["algorithm"]
        == "ai_feynman_inspired_feature_construction_v6"
    )
    assert engineer.report_["unary_compositions"]


def test_extended_composition_nodes_replay_and_propagate_dimensions():
    X = np.asarray([[2.0, 1.0], [3.0, 1.5], [4.0, 2.0]])
    length = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dimensions = FeatureDimensionSpec((length, length), None, "compatible")
    normalized = FeatureNode(
        "normalized_sub",
        (FeatureNode.variable(0), FeatureNode.variable(1)),
    )
    np.testing.assert_allclose(
        normalized.evaluate(X), (X[:, 0] - X[:, 1]) / (X[:, 0] + X[:, 1])
    )
    assert normalized.expression(["a", "b"]) == "((a - b) / (a + b))"
    valid, expression, reason = dimensions.validate(normalized)
    assert valid and expression == "1" and reason is None

    hypot = FeatureNode(
        "hypot",
        (FeatureNode.variable(0), FeatureNode.variable(1)),
    )
    np.testing.assert_allclose(hypot.evaluate(X), np.hypot(X[:, 0], X[:, 1]))
    valid, expression, reason = dimensions.validate(hypot)
    assert valid and expression == "length" and reason is None

    ratio_log = FeatureNode(
        "log_ratio",
        (FeatureNode.variable(0), FeatureNode.variable(1)),
    )
    np.testing.assert_allclose(ratio_log.evaluate(X), np.log(X[:, 0] / X[:, 1]))
    valid, expression, reason = dimensions.validate(ratio_log)
    assert valid and expression == "1" and reason is None

    time = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    mismatched = FeatureDimensionSpec((length, time), None, "compatible")
    valid, _, reason = mismatched.validate(normalized)
    assert not valid and reason == "dimension_constraint"


def test_nested_domain_support_rejects_undefined_intermediate_values():
    engineer = SurrogateFeatureEngineer(SurrogateEngineConfig(enabled=False))
    X = np.asarray([[1.0, 0.0], [1.0, 2.0]])
    nested = FeatureNode(
        "div",
        (
            FeatureNode.constant(1.0),
            FeatureNode("div", (FeatureNode.variable(0), FeatureNode.variable(1))),
        ),
    )

    values, support = engineer._node_support(nested, X)
    assert np.isfinite(values).all()
    assert support.tolist() == [False, True]


def test_dimension_propagation_tolerates_fractional_cancellation():
    length = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dimensions = FeatureDimensionSpec((length,), None, "compatible")
    node = FeatureNode(
        "div",
        (
            FeatureNode("power", (FeatureNode.variable(0),), value=0.1),
            FeatureNode("power", (FeatureNode.variable(0),), value=0.3),
        ),
    )
    # 0.1 + 0.2 - 0.3 cancels to a dimensionless result within tolerance.
    composed = FeatureNode(
        "div",
        (
            FeatureNode("mul", (
                FeatureNode("power", (FeatureNode.variable(0),), value=0.1),
                FeatureNode("power", (FeatureNode.variable(0),), value=0.2),
            )),
            FeatureNode("power", (FeatureNode.variable(0),), value=0.3),
        ),
    )
    valid, expression, reason = dimensions.validate(composed)
    assert valid and expression == "1" and reason is None
    valid, _, _ = dimensions.validate(node)
    assert valid


def test_dict_configuration_with_lists_keeps_default_composition_grammar():
    from mysr.feature_engineering import coerce_feature_engineering_config

    config = coerce_feature_engineering_config(
        {
            "surrogate_engine": {
                "candidate_operators": ["sub", "add", "mul", "div"],
            }
        }
    )
    engineer = SurrogateFeatureEngineer(config.surrogate_engine)
    assert "normalized_sub" in engineer._composition_operator_pool()


def test_surrogate_discovers_normalized_difference_composition():
    rng = np.random.RandomState(91)
    X = rng.uniform(0.5, 2.0, size=(500, 3))
    y = (X[:, 0] - X[:, 1]) / (X[:, 0] + X[:, 1])
    config = SurrogateEngineConfig(
        candidate_operators=(),
        composition_operators=("normalized_sub",),
        candidate_unary_operators=(),
        enable_pairwise_symmetry=False,
        enable_unary_composition=False,
        enable_power_composition=False,
        surrogate_min_r2=0.50,
        composition_min_score=0.20,
        composition_min_improvement=0.02,
        max_composition_depth=2,
        max_composition_candidates=32,
        max_generated_features=2,
        max_iter=1200,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=91).fit(
        X, y, variable_names=["a", "b", "noise"]
    )

    assert any(
        proposal.accepted
        and proposal.operator == "normalized_sub"
        and proposal.expression == "((a - b) / (a + b))"
        for proposal in engineer.accepted_proposals_
    )


def test_surrogate_discovers_non_integer_power_of_composite():
    rng = np.random.RandomState(92)
    X = rng.uniform(0.5, 2.0, size=(500, 3))
    y = (X[:, 0] + X[:, 1]) ** 1.5
    config = SurrogateEngineConfig(
        candidate_operators=(),
        composition_operators=("add",),
        candidate_unary_operators=(),
        enable_pairwise_symmetry=False,
        enable_unary_composition=False,
        enable_power_composition=True,
        power_exponents=(1.5,),
        surrogate_min_r2=0.75,
        composition_min_score=0.20,
        composition_min_improvement=0.02,
        max_composition_depth=2,
        max_composition_candidates=128,
        max_generated_features=3,
        max_iter=1200,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=92).fit(
        X, y, variable_names=["a", "b", "noise"]
    )

    proposal = next(
        proposal
        for proposal in engineer.accepted_proposals_
        if proposal.operator == "power"
        and proposal.expression == "((a + b))^1.5"
    )
    np.testing.assert_allclose(proposal.transform(X[:20]), y[:20])
    assert proposal.validation_score >= config.high_confidence_composition_score


def test_unary_domain_checks_are_reported_and_not_augmented():
    rng = np.random.RandomState(22)
    X = rng.uniform(-1.0, 1.0, size=(300, 2))
    X[0, 0] = 0.0
    y = X[:, 0] + X[:, 1]
    config = SurrogateEngineConfig(
        candidate_operators=(),
        enable_pairwise_symmetry=False,
        enable_structural_basis=False,
        enable_anti_invariance=False,
        enable_gradient_probes=False,
        enable_structural_unary_basis=False,
        candidate_unary_operators=("reciprocal", "log_abs"),
        surrogate_min_r2=0.70,
        composition_min_score=0.0,
        composition_min_improvement=0.0,
        max_iter=900,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=22).fit(X, y)

    assert engineer.accepted_proposals_ == []
    zero_column_proposals = [
        proposal for proposal in engineer.proposals_ if proposal.left_index == 0
    ]
    assert zero_column_proposals
    assert all(
        proposal.rejection_reason == "unsafe_composition_domain"
        for proposal in zero_column_proposals
    )


def test_separability_report_contains_additive_and_multiplicative_partitions():
    rng = np.random.RandomState(23)
    X = rng.uniform(0.2, 2.0, size=(320, 4))
    y = np.sin(X[:, 0]) + np.log(X[:, 1]) + X[:, 2] * X[:, 3]
    config = SurrogateEngineConfig(
        candidate_operators=(),
        candidate_unary_operators=(),
        enable_pairwise_symmetry=False,
        enable_unary_composition=False,
        surrogate_min_r2=0.60,
        max_iter=1000,
        max_separability_partitions=8,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=23).fit(X, y)

    assert engineer.decomposition_proposals_
    assert {proposal.kind for proposal in engineer.decomposition_proposals_} == {
        "additive",
        "multiplicative",
    }
    assert len(engineer.report_["separability"]) == len(
        engineer.decomposition_proposals_
    )


def test_recursive_composition_combines_two_symmetry_reductions():
    rng = np.random.RandomState(24)
    X = rng.uniform(0.4, 2.0, size=(650, 4))
    y = (X[:, 0] + X[:, 1]) * (X[:, 2] - X[:, 3])
    config = SurrogateEngineConfig(
        surrogate_min_r2=0.80,
        invariance_min_score=0.85,
        composition_min_score=0.25,
        composition_min_improvement=0.03,
        max_iter=1500,
        max_generated_features=8,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=24).fit(
        X, y, variable_names=["x1", "x2", "x3", "x4"]
    )

    assert any(
        proposal.feature_kind == "recursive_composition"
        and proposal.expression == "((x1 + x2) * (x3 - x4))"
        for proposal in engineer.accepted_proposals_
    )
    assert any(
        proposal.accepted
        and proposal.kind == "multiplicative"
        and proposal.left_indices == (0, 1)
        and proposal.right_indices == (2, 3)
        for proposal in engineer.decomposition_proposals_
    )


def test_beam_search_constructs_depth_three_multivariable_feature():
    rng = np.random.RandomState(25)
    X = rng.uniform(-2.0, 2.0, size=(650, 3))
    y = np.sin(X[:, 0] + X[:, 1]) ** 2
    config = SurrogateEngineConfig(
        candidate_operators=("add",),
        candidate_unary_operators=("sin", "square"),
        surrogate_min_r2=0.75,
        invariance_min_score=0.82,
        composition_min_score=0.20,
        composition_min_improvement=0.02,
        max_composition_depth=3,
        composition_beam_width=16,
        max_composition_candidates=192,
        max_generated_features=8,
        max_iter=1800,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=25).fit(
        X, y, variable_names=["x1", "x2", "noise"]
    )

    proposal = next(
        proposal
        for proposal in engineer.accepted_proposals_
        if proposal.expression == "(sin((x1 + x2)))^2"
    )
    assert proposal.depth == 3
    np.testing.assert_allclose(proposal.transform(X[:12]), y[:12])
    assert len(engineer.proposals_) <= config.max_total_candidates
    assert len(engineer.report_["composition_search"]) == 3
    assert all(
        layer["frontier_count"] <= config.composition_beam_width
        for layer in engineer.report_["composition_search"]
    )


@pytest.mark.parametrize("seed", [30, 31])
def test_parameterized_additive_symmetry_learns_non_unit_coefficient(seed):
    rng = np.random.RandomState(seed)
    X = rng.uniform(0.2, 2.2, size=(700, 4))
    true_parameter = 2.3
    y = np.sin(X[:, 0] + true_parameter * X[:, 1])
    config = SurrogateEngineConfig(
        candidate_operators=("add",),
        candidate_unary_operators=(),
        enable_unary_composition=False,
        enable_recursive_composition=False,
        enable_separability=False,
        surrogate_ensemble_size=2,
        surrogate_stability_min_fraction=0.5,
        surrogate_min_r2=0.88,
        invariance_min_score=0.86,
        n_perturbations=3,
        max_candidate_pairs=12,
        max_parameterized_candidates=6,
        parameter_search_min_score=0.25,
        max_iter=1600,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=seed).fit(
        X, y, variable_names=["x1", "x2", "noise1", "noise2"]
    )

    proposal = next(
        proposal
        for proposal in engineer.accepted_proposals_
        if proposal.operator == "parameterized_add"
        and proposal.input_indices == (0, 1)
    )
    assert proposal.parameter == pytest.approx(true_parameter, abs=0.12)
    expected = X[:20, 0] + proposal.parameter * X[:20, 1]
    np.testing.assert_allclose(proposal.transform(X[:20]), expected)
    assert proposal.stability_fraction == 1.0
    assert engineer.report_["parameterized_symmetries"]
    assert engineer.report_["split_sizes"] == {
        "train": 490,
        "construction": 105,
        "validation": 105,
    }


def test_parameterized_multiplicative_symmetry_learns_exponent():
    rng = np.random.RandomState(32)
    X = rng.uniform(0.5, 2.0, size=(800, 3))
    true_exponent = 1.7
    y = np.sin(X[:, 0] * X[:, 1] ** true_exponent)
    config = SurrogateEngineConfig(
        candidate_operators=("mul",),
        candidate_unary_operators=(),
        enable_unary_composition=False,
        enable_recursive_composition=False,
        enable_separability=False,
        surrogate_ensemble_size=2,
        surrogate_stability_min_fraction=0.5,
        surrogate_min_r2=0.90,
        invariance_min_score=0.84,
        n_perturbations=3,
        max_candidate_pairs=8,
        max_parameterized_candidates=4,
        parameter_search_min_score=0.30,
        max_iter=1800,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=32).fit(
        X, y, variable_names=["x1", "x2", "noise"]
    )

    proposal = next(
        proposal
        for proposal in engineer.accepted_proposals_
        if proposal.operator == "parameterized_mul"
        and proposal.input_indices == (0, 1)
    )
    assert proposal.parameter == pytest.approx(true_exponent, abs=0.12)
    expected = X[:20, 0] * X[:20, 1] ** proposal.parameter
    np.testing.assert_allclose(proposal.transform(X[:20]), expected)


def test_high_dimensional_pair_budget_prioritizes_relevant_columns():
    relevance = np.zeros(12)
    relevance[10] = 1.0
    relevance[11] = 0.9

    candidates = SurrogateFeatureEngineer._pair_directions(
        12, ("sub",), max_pairs=1, relevance=relevance
    )

    assert candidates == [("sub", 10, 11)]


def test_structural_basis_recovers_radial_and_anti_invariant_coordinates():
    rng = np.random.RandomState(141)
    X = rng.uniform(-1.5, 1.5, size=(360, 3))
    y = (X[:, 0] ** 2 + X[:, 1] ** 2) + 0.5 * (X[:, 0] - X[:, 1])
    config = SurrogateEngineConfig(
        surrogate_ensemble_size=1,
        surrogate_stability_min_fraction=0.5,
        surrogate_min_r2=0.20,
        max_iter=500,
        max_generated_features=20,
        max_structural_candidates=64,
        structural_min_score=0.02,
        enable_structural_basis=True,
        enable_anti_invariance=True,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=141).fit(
        X, y, variable_names=["x0", "x1", "x2"]
    )

    assert any(
        proposal.accepted and proposal.relation_kind == "radial_square"
        for proposal in engineer.proposals_
    )
    assert any(
        proposal.accepted
        and proposal.relation_kind == "antisymmetric_difference"
        and proposal.expression == "(x0 - x1)"
        for proposal in engineer.proposals_
    )
    graph = engineer.get_feature_graph()
    assert graph["raw_nodes"] == [
        {"index": 0, "name": "x0"},
        {"index": 1, "name": "x1"},
        {"index": 2, "name": "x2"},
    ]
    assert any(
        node["relation_kind"] == "radial_square"
        for node in graph["derived_nodes"]
    )
    assert isinstance(engineer.get_reduction_plan(), list)


def test_gradient_probe_detects_difference_coordinate():
    class LinearDifference:
        @staticmethod
        def predict(values):
            return values[:, 0] - values[:, 1]

    X = np.linspace(-1.0, 1.0, 40).reshape(-1, 1)
    X = np.column_stack([X[:, 0], 0.3 * X[:, 0]])
    engineer = SurrogateFeatureEngineer(
        SurrogateEngineConfig(enable_gradient_probes=True, gradient_min_score=0.8),
        random_state=0,
    )
    evidence, records = engineer._gradient_structure_evidence(
        LinearDifference(), X, X, np.array([-1.0, -1.0]), np.array([1.0, 1.0])
    )

    assert evidence[("difference_coordinate", (0, 1))] == pytest.approx(1.0)
    assert records[0]["accepted_relation"] == "difference_coordinate"


def test_flat_surrogate_is_not_gradient_structure_evidence():
    class ConstantSurrogate:
        def predict(self, X):
            return np.ones(len(X))

    X = np.random.RandomState(61).uniform(-1, 1, (40, 2))
    engineer = SurrogateFeatureEngineer(
        SurrogateEngineConfig(enable_gradient_probes=True)
    )
    evidence, records = engineer._gradient_structure_evidence(
        ConstantSurrogate(), X, X, X.min(axis=0), X.max(axis=0)
    )
    assert not evidence
    assert records[0]["accepted_relation"] is None


def test_structural_radial_coordinate_reaches_outer_composition(monkeypatch):
    # An exact surrogate isolates candidate routing, not surrogate learning or
    # a benchmark recovery claim. Test replay uses independently sampled data.
    class RadialSurrogate:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.sin(np.sum(X**2, axis=1))

        def score(self, X, y):
            return 1 - np.sum((self.predict(X) - y)**2) / np.sum((y - y.mean())**2)

    monkeypatch.setattr(
        SurrogateFeatureEngineer, "_make_surrogate", lambda self, seed: RadialSurrogate()
    )
    X = np.random.RandomState(62).uniform(-2, 2, (400, 2))
    config = SurrogateEngineConfig(
        enable_pairwise_symmetry=False,
        enable_structural_basis=True,
        enable_recursive_composition=False,
        enable_separability=False,
        enable_power_composition=False,
        candidate_unary_operators=("sin",),
        surrogate_ensemble_size=1,
        structural_min_score=0.01,
        max_composition_depth=3,
        max_composition_candidates=20,
        max_generated_features=8,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=62).fit(
        X, np.sin(np.sum(X**2, axis=1))
    )
    expected = FeatureNode("sin", (FeatureNode("add", (
        FeatureNode("square", (FeatureNode.variable(0),)),
        FeatureNode("square", (FeatureNode.variable(1),)),
    )),))
    proposal = next(
        (item for item in engineer.accepted_proposals_ if item.node == expected), None
    )
    assert proposal is not None
    test_X = np.random.RandomState(63).uniform(-2, 2, (80, 2))
    np.testing.assert_allclose(proposal.transform(test_X), np.sin(np.sum(test_X**2, axis=1)))


def test_structural_sum_evidence_does_not_extrapolate_from_one_pair():
    X = np.random.RandomState(64).normal(size=(120, 3))
    engineer = SurrogateFeatureEngineer(SurrogateEngineConfig(
        enable_structural_basis=True, structural_min_score=0.9,
    ))
    engineer.complexity_spec_ = FeatureComplexitySpec.from_user(3)
    y = X[:, 0] - X[:, 1]
    proposals = engineer._structural_basis_candidates(
        X[:60], X, y[:60], X[60:], y[60:], ["x0", "x1", "x2"],
        {("sum_coordinate", (0, 1)): 1.0},
    )
    triple = next(item for item in proposals if item.relation_kind == "symmetric_sum"
                  and len(item.input_indices) == 3)
    assert triple.accepted
    assert triple.structural_gate
    assert not triple.utility_gate


def test_permutation_basis_archives_alternating_vandermonde():
    X = np.random.RandomState(65).normal(size=(120, 3))
    y = (X[:, 0] - X[:, 1]) * (X[:, 0] - X[:, 2]) * (X[:, 1] - X[:, 2])
    engineer = SurrogateFeatureEngineer(SurrogateEngineConfig(
        enable_structural_basis=True,
        enable_permutation_basis=True,
        structural_min_score=0.0,
    ))
    engineer.complexity_spec_ = FeatureComplexitySpec.from_user(3)
    proposals = engineer._structural_basis_candidates(
        X[:60], X, y[:60], X[60:], y[60:], ["x0", "x1", "x2"],
    )
    vandermonde = next(
        item for item in proposals if item.relation_kind == "alternating_vandermonde"
    )
    assert vandermonde.node is not None
    assert vandermonde.support_fraction == 1.0
    assert vandermonde.expression.count("x") == 6


def test_parameterized_symmetry_handles_scale_noise_and_irrelevant_columns():
    rng = np.random.RandomState(33)
    X = np.column_stack(
        [
            rng.uniform(-2.0, 2.0, 900),
            rng.uniform(-0.5, 0.5, 900),
            rng.uniform(-100.0, 100.0, 900),
            rng.uniform(-0.001, 0.001, 900),
            rng.normal(size=900),
        ]
    )
    true_parameter = 3.2
    y = np.sin(X[:, 0] + true_parameter * X[:, 1])
    y += rng.normal(0.0, 0.01, size=X.shape[0])
    config = SurrogateEngineConfig(
        candidate_operators=("add",),
        candidate_unary_operators=(),
        enable_unary_composition=False,
        enable_recursive_composition=False,
        enable_separability=False,
        surrogate_ensemble_size=3,
        surrogate_stability_min_fraction=2.0 / 3.0,
        surrogate_min_r2=0.92,
        invariance_min_score=0.86,
        n_perturbations=3,
        max_candidate_pairs=12,
        max_parameterized_candidates=6,
        parameter_search_min_score=0.20,
        max_iter=1800,
    )
    engineer = SurrogateFeatureEngineer(config, random_state=33).fit(X, y)

    proposal = next(
        proposal
        for proposal in engineer.accepted_proposals_
        if proposal.operator == "parameterized_add"
        and proposal.input_indices == (0, 1)
    )
    assert proposal.parameter == pytest.approx(true_parameter, abs=0.15)
    assert all(index in (0, 1) for index in proposal.input_indices)
    assert proposal.stability_fraction == 1.0


def test_feat_like_evolves_replayable_joint_nonlinear_bundle():
    X, y = _feat_bundle_data()
    config = _feat_bundle_config()

    engineer = FEATLikeFeatureEngineer(config, random_state=41).fit(
        X, y, variable_names=["x1", "x2", "noise"]
    )

    assert {proposal.expression for proposal in engineer.accepted_proposals_} == {
        "sin(x1)",
        "(x2)^2",
    }
    assert engineer.report_["status"] == "ok"
    assert engineer.report_["evaluations"] <= config.max_evaluations
    assert engineer.report_["accepted_bundle_count"] == 1
    bundle = engineer.report_["bundles"][0]
    assert bundle["validation_nmse"] < bundle["baseline_validation_nmse"] * 1.0e-6

    transformed = engineer.transform(X[:9])
    assert transformed.shape == (9, 5)
    np.testing.assert_allclose(transformed[:, 3], np.sin(X[:9, 0]))
    np.testing.assert_allclose(transformed[:, 4], X[:9, 1] ** 2)

    limited = FeatureEngineeringEnsemble(
        [("feat", engineer)],
        ["x1", "x2", "noise"],
        max_generated_features=1,
    )
    assert limited.accepted_proposals_ == []
    assert limited.accepted_bundles_ == []


def test_feature_ensemble_disambiguates_duplicate_generated_names():
    left = FeatureNode.variable(0)
    right = FeatureNode.variable(1)
    proposals = [
        FeatureProposal(
            operator="sub",
            left_index=0,
            right_index=1,
            name="afe_pair",
            expression="(x0 - x1)",
            invariance_score=1.0,
            relevance_score=1.0,
            support_fraction=1.0,
            accepted=True,
            node=FeatureNode("sub", (left, right)),
        ),
        FeatureProposal(
            operator="div",
            left_index=0,
            right_index=1,
            name="afe_pair",
            expression="(x0 / x1)",
            invariance_score=0.9,
            relevance_score=0.9,
            support_fraction=1.0,
            accepted=True,
            node=FeatureNode("div", (left, right)),
        ),
    ]

    class _Engine:
        def __init__(self):
            self.accepted_proposals_ = proposals
            self.accepted_bundles_ = [
                FeatureBundleProposal(
                    nodes=(left, right),
                    names=("afe_pair", "afe_pair"),
                    expressions=(proposals[0].expression, proposals[1].expression),
                    downstream_columns=("afe_pair", "afe_pair"),
                    construction_nmse=0.2,
                    validation_nmse=0.1,
                    baseline_validation_nmse=0.4,
                    improvement_score=0.3,
                    complexity=2.0,
                    generation=1,
                    coefficients=(),
                    accepted=True,
                    rejection_reason=None,
                )
            ]
            self.proposals_ = proposals
            self.report_ = {"status": "ok"}

    ensemble = FeatureEngineeringEnsemble(
        [("surrogate", _Engine())],
        ["x0", "x1"],
        max_generated_features=2,
    )

    names = ensemble.get_feature_names_out()
    assert set(names) == {"x0", "x1", "afe_pair", "afe_pair__2"}
    assert len(set(names)) == len(names)
    assert set(ensemble.accepted_bundles_[0].names) == {"afe_pair", "afe_pair__2"}


def test_feat_like_is_reproducible_for_fixed_seed():
    X, y = _feat_bundle_data()
    config = _feat_bundle_config()

    first = FEATLikeFeatureEngineer(config, random_state=41).fit(X, y)
    second = FEATLikeFeatureEngineer(config, random_state=41).fit(X, y)

    assert [item.expression for item in first.accepted_proposals_] == [
        item.expression for item in second.accepted_proposals_
    ]
    assert first.report_["evaluations"] == second.report_["evaluations"]
    assert first.report_["bundles"] == second.report_["bundles"]


def test_regressor_runs_feat_like_branch_and_injects_features():
    X, y = _feat_bundle_data()
    model = MySRRegressor(
        formula_type="empirical",
        auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(
            surrogate_engine=SurrogateEngineConfig(enabled=False),
            feat_engine=_feat_bundle_config(),
        ),
    )
    model.feature_names_in_ = np.asarray(["x1", "x2", "noise"])
    model.display_feature_names_in_ = model.feature_names_in_
    model.nout_ = 1

    result = model._pre_transform_training_data(
        X,
        y,
        model.feature_names_in_,
        None,
        None,
        None,
        check_random_state(41),
    )

    assert result[0].shape == (X.shape[0], X.shape[1] + 2)
    assert model.feature_engineering_engine_reports_["feat"]["status"] == "ok"
    assert len(model.engineered_feature_bundles_) == 1
    assert set(model.engineered_feature_expressions_.values()) == {
        "sin(x1)",
        "(x2)^2",
    }


def test_feat_like_rejects_invalid_budget_configuration():
    X, y = _feat_bundle_data()
    config = FEATEngineConfig(
        enabled=True,
        population_size=12,
        max_evaluations=8,
    )

    with pytest.raises(ValueError, match="max_evaluations"):
        FEATLikeFeatureEngineer(config, random_state=0).fit(X, y)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("n_perturbations", 2.5),
        ("max_composition_depth", True),
        ("max_iter", 10.5),
    ],
)
def test_surrogate_rejects_non_integer_budget_configuration(field_name, value):
    config = SurrogateEngineConfig(**{field_name: value})

    with pytest.raises(TypeError, match=field_name):
        SurrogateFeatureEngineer(config, random_state=0).fit(
            _positive_data(9), _positive_data(9)[:, 0]
        )


def test_surrogate_accepts_sequence_hidden_layer_sizes():
    engineer = SurrogateFeatureEngineer(
        SurrogateEngineConfig(enabled=False, hidden_layer_sizes=[8, 8]),
        random_state=0,
    ).fit(_positive_data(11), _positive_data(11)[:, 0])

    assert engineer.report_["status"] == "disabled"


@pytest.mark.parametrize("field_name", ["population_size", "generations", "max_depth"])
def test_feat_like_rejects_non_integer_budget_configuration(field_name):
    X, y = _feat_bundle_data()
    config = FEATEngineConfig(enabled=True, **{field_name: 2.5})

    with pytest.raises(TypeError, match=field_name):
        FEATLikeFeatureEngineer(config, random_state=0).fit(X, y)


def test_surrogate_fit_clears_previous_diagnostics_when_disabled():
    X = _positive_data(10)
    y = X[:, 0] - X[:, 1]
    engineer = SurrogateFeatureEngineer(
        SurrogateEngineConfig(
            candidate_operators=("sub",),
            candidate_unary_operators=(),
            enable_unary_composition=False,
            enable_recursive_composition=False,
            enable_separability=False,
            surrogate_min_r2=0.75,
            invariance_min_score=0.80,
            max_iter=1000,
        ),
        random_state=10,
    ).fit(X, y)
    engineer.parameter_search_report_ = [{"stale": True}]
    engineer.composition_search_layers_ = [{"stale": True}]
    engineer.config = SurrogateEngineConfig(enabled=False)

    engineer.fit(X, y)

    assert engineer.parameter_search_report_ == []
    assert engineer.composition_search_layers_ == []


def test_feat_like_materializes_depth_two_composition_without_random_hit():
    rng = np.random.RandomState(17)
    X = rng.uniform(-2.0, 2.0, size=(500, 4))
    y = np.sin(X[:, 0] - X[:, 1]) + X[:, 2] ** 2
    config = FEATEngineConfig(
        enabled=True,
        population_size=20,
        generations=6,
        max_evaluations=180,
        max_depth=3,
        max_bundle_size=4,
        max_seed_nodes=80,
    )

    engineer = FEATLikeFeatureEngineer(config, random_state=17).fit(
        X, y, variable_names=["x1", "x2", "x3", "noise"]
    )

    assert {item.expression for item in engineer.accepted_proposals_} == {
        "sin((x1 - x2))",
        "(x3)^2",
    }
    assert engineer.report_["bundles"][0]["validation_nmse"] < 1.0e-6


def test_feat_like_residual_beam_recovers_three_component_bundle():
    rng = np.random.RandomState(17)
    X = rng.uniform(-2.0, 2.0, size=(500, 4))
    y = np.sin(X[:, 0]) + X[:, 1] ** 2 + np.log(np.abs(X[:, 2]))
    config = FEATEngineConfig(
        enabled=True,
        population_size=20,
        generations=6,
        max_evaluations=180,
        max_depth=3,
        max_bundle_size=4,
        max_seed_nodes=80,
    )

    engineer = FEATLikeFeatureEngineer(config, random_state=17).fit(
        X, y, variable_names=["x1", "x2", "x3", "noise"]
    )

    assert {item.expression for item in engineer.accepted_proposals_} == {
        "sin(x1)",
        "(x2)^2",
        "log(abs(x3))",
    }
    assert engineer.report_["bundles"][0]["validation_nmse"] < 1.0e-6


def test_literal_profile_refines_archived_weight_under_quintic_response():
    from collections import Counter
    from mysr._literal_profile import refine_literal

    rng = np.random.default_rng(136)
    X = rng.uniform(-1, 1, (600, 4))
    unseen = rng.uniform(-1.2, 1.2, (500, 4))
    train, build, verify = np.split(np.arange(len(X)), [400, 500])
    a, b, c, d = map(FeatureNode.variable, range(4))

    def tree(weight):
        weighted = FeatureNode("mul", (FeatureNode.constant(weight), b))
        return FeatureNode("mul", (FeatureNode("sub", (a, weighted)), FeatureNode("add", (c, d))))

    parent = tree(-1.18)
    truth = tree(-1.327)
    z = truth.evaluate(X)
    y = .4*z - .7*z**3 + .12*z**5
    engine = SurrogateFeatureEngineer()
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(4)
    engine.dimension_spec_ = None
    engine.proposals_ = [FeatureProposal("mul", 0, 1, "parent", parent.signature, 0., 1., 1., True, node=parent)]
    raw = np.column_stack((np.ones(len(y)), X))
    residual = y - raw @ np.linalg.lstsq(raw[train], y[train], rcond=None)[0]
    folds = build, verify
    floor = np.array([residual[ix] @ residual[ix] for ix in folds])
    sums = np.array([np.sum((y[ix] - y[ix].mean())**2) for ix in folds])
    report = dict(budget=8, costs=Counter())
    p = refine_literal(engine, X, y, train, folds, list("abcd"), (raw, residual, floor, sums), report)
    target = truth.evaluate(unseen)
    assert np.linalg.norm(p.node.evaluate(unseen) - target) / np.linalg.norm(target) < 1e-3
    assert sum(report["costs"].values()) <= 8 and min(report["parent_delta"]) > 0


def test_wide_literal_after_weak_search_spends_only_final_balance(monkeypatch):
    from collections import Counter
    from mysr._kernel_archive import _late_archive_literal

    rng = np.random.default_rng(483)
    X = rng.uniform(-1, 1, (600, 5))
    train, build, verify = np.split(np.arange(len(X)), [400, 500])
    a, b, c, d, noise = map(FeatureNode.variable, range(5))
    def tree(k):
        return FeatureNode("mul", (FeatureNode("add", (a, FeatureNode("mul", (FeatureNode.constant(k), b)))),
                                   FeatureNode("sub", (c, d))))
    parent, truth = tree(.84), tree(.9)
    y = truth.evaluate(X) + .08 * X[:, 4]
    raw = np.column_stack((np.ones(len(X)), X))
    residual = y - raw @ np.linalg.lstsq(raw[train], y[train], rcond=None)[0]
    folds = (build, verify)
    bg = (raw, residual, np.array([residual[h] @ residual[h] for h in folds]),
          np.array([np.sum((y[h] - y[h].mean())**2) for h in folds]))
    eng = SurrogateFeatureEngineer()
    eng.dimension_spec_ = None
    eng.complexity_spec_ = FeatureComplexitySpec.from_user(5)
    parents = [FeatureNode("mul", (noise, FeatureNode("add", (v, FeatureNode.constant(.8)))))
               for v in (a, c)] + [parent]
    eng.proposals_ = [FeatureProposal(n.operator, 0, 1, n.signature, n.signature, 0., 1., 1.,
                                      True, node=n) for n in parents]
    monkeypatch.setattr(eng, "_archive_output_proposals", lambda proposals, seed: eng.proposals_.extend(proposals))
    limit = eng.config.max_composition_candidates
    receipt = dict(global_balance=limit + 20, spent=limit - 6, budget=limit - 6, costs=Counter())
    args = (eng, X, y, train, folds, list("abcde"), 1, bg, receipt, set())
    assert _late_archive_literal(*args) is None and receipt["spent"] == limit - 6
    receipt["spent"] = receipt["budget"] = limit - 23
    proposal = _late_archive_literal(*args)
    detail = receipt["late_literal_refinement"]
    assert proposal is eng.proposals_[-1] and detail["parent"] == parent.signature
    assert detail["budget"] == 23 and detail["costs"]["training_screens"] == 3
    assert detail["spent"] == sum(detail["costs"].values()) == 11
    assert receipt["spent"] == limit - 23 + 11
    shift = rng.uniform(-1.3, 1.4, (120, 5))
    np.testing.assert_allclose(proposal.node.evaluate(shift), truth.evaluate(shift), atol=.001)


def test_wide_weak_gradient_columns_recover_marginally_hidden_pair(monkeypatch):
    from collections import Counter
    from mysr._kernel_archive import _discover_blocks

    rng = np.random.default_rng(194)
    other = np.repeat(rng.normal(size=(90, 10)), 4, axis=0)
    signs = np.tile([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], (90, 1))
    training = np.column_stack((other, signs))[rng.permutation(len(other))]
    X = np.vstack((training, rng.normal(size=(80, 12))))
    y = X[:, :8] @ np.linspace(.45, .85, 8) + 1.2 * X[:, 10] * X[:, 11]
    train, build, verify = np.split(np.arange(len(X)), [360, 400])
    eng = SurrogateFeatureEngineer()
    eng.proposals_ = []
    eng.dimension_spec_ = None
    eng.complexity_spec_ = FeatureComplexitySpec.from_user(12)
    monkeypatch.setattr(eng, "_archive_output_proposals", lambda pool, seed: eng.proposals_.extend(pool))
    receipt = dict(budget=60, costs=Counter())
    _discover_blocks(eng, X, y, train, (build, verify), [f"x{i}" for i in range(12)], 1, 93, receipt)
    original, chosen = (receipt["gradient_columns"][key] for key in ("moment", "chosen"))
    assert chosen[:4] == original[:4]
    assert {10, 11}.isdisjoint(original) and {10, 11}.issubset(chosen)
    assert len(set(chosen)) == 8 and all(type(i) is int for i in chosen)
    assert receipt["costs"]["kernel_fits"] == receipt["costs"]["gradient_batches"] == 1
    assert receipt["spent"] <= receipt["budget"]


def test_weak_kernel_fits_residual_and_restores_linear_gradient(monkeypatch):
    from collections import Counter
    from mysr import _kernel_archive as kernel

    rng = np.random.default_rng(301)
    X = rng.uniform(-1, 1, (128, 2))
    y = X @ [2., -3.] + X[:, 0]*X[:, 1]
    train, build, verify = np.split(np.arange(len(y)), [86, 107])
    raw = np.column_stack((np.ones(len(y)), X))
    coef = np.linalg.lstsq(raw[train], y[train], rcond=None)[0]
    points = X[train[:84]]
    full = points[:, ::-1] + [2., -3.]

    def gradient(x, target, query, seed):
        np.testing.assert_allclose(target, y[train] - raw[train] @ coef)
        np.testing.assert_array_equal(query, points)
        return full - coef[1:]

    captured = []
    monkeypatch.setattr(kernel, "_kernel_gradient", gradient)
    monkeypatch.setattr(kernel, "_stable_pair_weight",
                        lambda a, b, costs: captured.append(np.column_stack((a, b))))
    eng = SurrogateFeatureEngineer()
    eng.proposals_ = []
    eng.dimension_spec_ = None
    eng.complexity_spec_ = FeatureComplexitySpec.from_user(2)
    monkeypatch.setattr(eng, "_archive_output_proposals", lambda pool, seed: None)
    report = dict(budget=60, costs=Counter())
    kernel._discover_blocks(eng, X, y, train, (build, verify), ["a", "b"], 1, 73, report)
    assert len(captured) == 1
    order = np.argsort(captured[0].mean(axis=0))
    np.testing.assert_allclose(captured[0][:, order], full[:, np.argsort(full.mean(axis=0))])
    assert report["costs"]["background"] == report["costs"]["kernel_fits"] == 1


def test_two_literal_archive_only_uses_post_handoff_balance(monkeypatch):
    from mysr import _kernel_archive as kernel

    rng = np.random.default_rng(132)
    X = rng.uniform(-1, 1, (600, 4))
    shift = rng.uniform(-1.13, 1.22, (500, 4))
    train, build, valid = np.split(rng.permutation(len(X)), [400, 500])
    folds = build, valid
    a, b, c = map(FeatureNode.variable, range(3))
    def tree(weight, offset):
        numerator = FeatureNode("add", (a, FeatureNode("mul", (FeatureNode.constant(weight), b))))
        return FeatureNode("div", (numerator, FeatureNode("add", (FeatureNode.constant(offset), c))))

    parent, truth = tree(.8, 2.6), tree(.73, 2.72)
    z = truth.evaluate(X)
    y = np.sin(z) + .2*z*z + .3*X[:, 3]
    raw = np.column_stack((np.ones(len(y)), X))
    residual = y - raw @ np.linalg.lstsq(raw[train], y[train], rcond=None)[0]
    background = raw, residual, np.array([residual[ix]@residual[ix] for ix in folds]), np.array([y[ix].var()*len(ix) for ix in folds])
    original = FeatureProposal("div", 0, 1, "parent", parent.signature, 0., 1., 1., True, node=parent)
    def discover(*args, selected, background_out):
        receipt = args[-1]
        receipt.update(spent=130, discovery_spent=128, handoff_spent=2)
        receipt["costs"].update(terminal_attempts=128, handoff_readouts=2)
        background_out.append(background)
        return selected[0]

    monkeypatch.setattr(kernel, "_discover_blocks", discover)
    for spare in (9, 10):
        eng = SurrogateFeatureEngineer()
        eng.proposals_ = [original]
        eng.complexity_spec_ = FeatureComplexitySpec.from_user(4)
        eng.dimension_spec_ = None
        eng.report_ = dict(observed_extension_counts={}, projected_surrogate={},
                           candidate_budgets={"structural":1024-4-130-spare},
                           observed_shifted_ratio={"readouts":0}, support_split={"attempts":0})
        monkeypatch.setattr(eng, "_archive_output_proposals", lambda pool, seed: eng.proposals_.extend(pool))
        winner = kernel.archive_kernel_blocks(eng, X, y, train, folds, list("abcd"), 1, 23, 112, selected=[original])
        receipt = eng.report_["weak_kernel_archive"]
        detail = receipt["two_literal_refinement"]
        assert winner is original and detail["budget"] == spare
        assert receipt["literal_refinement"]["spent"] == 0
        assert receipt["spent"] == sum(receipt["costs"].values()) == 130 + detail["spent"]
        assert receipt["spent"] <= receipt["budget"] <= receipt["global_balance"]
        if spare == 9:
            assert detail["spent"] == 0 and eng.proposals_ == [original]
        else:
            assert detail["passed"] == 1 and detail["costs"] == dict(
                dual_replay=4, profile_fit=2, joint_step=2, terminal_replay=1, terminal_fit=1)
            t = truth.evaluate(shift)
            assert np.linalg.norm(eng.proposals_[-1].node.evaluate(shift)-t)/np.linalg.norm(t) < 1e-3


def test_accepted_numerator_ratio_uses_selected_order_and_paid_column_order():
    from collections import Counter
    from mysr._accepted_ratio import accepted_ratio

    rng = np.random.default_rng(148)
    X = rng.uniform(-1, 1, (512, 5))
    shift = rng.uniform(-1.2, 1.25, (420, 5))
    train, build, verify = np.split(rng.permutation(512), [358, 435])
    a, b, _, denominator, _ = map(FeatureNode.variable, range(5))
    numerator = FeatureNode("mul", (a, b))
    other = FeatureNode("sub", (a, b))
    def proposal(node):
        return FeatureProposal(node.operator, 0, 1, node.signature, node.signature, 0., 1., 1., True, node=node)
    eng = SurrogateFeatureEngineer()
    eng.dimension_spec_ = None
    eng.complexity_spec_ = FeatureComplexitySpec.from_user(5)
    eng.proposals_ = [proposal(other)]
    chosen = [proposal(numerator)]
    target = lambda inputs: numerator.evaluate(inputs) / (denominator.evaluate(inputs) + 2.43)
    detail = dict(budget=11, costs=Counter())
    result = accepted_ratio(eng, X, np.sin(target(X)), train, (build, verify), list("abcde"),
                            chosen, [3, 0, 1, 2, 4], detail)
    assert chosen[0].node is numerator and eng.proposals_[0].node is other
    assert result is not None and detail["numerator"] == numerator.signature
    assert detail["denominator"] == denominator.signature and min(detail["relative"]) >= .35
    assert sum(detail["costs"].values()) <= detail["budget"]
    t = target(shift)
    assert np.linalg.norm(result.node.evaluate(shift)-t)/np.linalg.norm(t) <= 1e-3


@pytest.mark.parametrize("room", [2, 3])
def test_accepted_ratio_slot_after_archive_winner(monkeypatch, room):
    from functools import partial
    from mysr import _kernel_archive as kernel, _accepted_ratio

    rng = np.random.default_rng(65)
    X = rng.uniform(-1, 1, (500, 3))
    train, build, verify = np.split(rng.permutation(len(X)), [350, 425])
    a, b, c = map(FeatureNode.variable, range(3))
    num = FeatureNode("mul", (a, b))
    ratio = FeatureNode("div", (num, FeatureNode("add", (c, FeatureNode.constant(2.3)))))
    def prop(n):
        return FeatureProposal(n.operator, 0, 1, n.signature, n.signature, 0., 1., 1., True, node=n)
    first, appended, challenger = map(prop, (FeatureNode("sub", (a,b)), num, ratio))
    eng = SurrogateFeatureEngineer()
    eng.proposals_ = [first]
    eng.accepted_proposals_ = [first]
    eng.report_ = dict(observed_extension_counts={}, projected_surrogate={}, support_split={"attempts":0},
                       observed_shifted_ratio={"readouts":0}, candidate_budgets={"structural":1024-3-128-12-room})
    y = ratio.evaluate(X) + first.transform(X)
    sums = np.array([len(ix)*y[ix].var() for ix in (build,verify)])
    def discover(*args, selected, background_out):
        assert selected == [first]
        receipt = args[-1]
        receipt.update(spent=128, discovery_spent=128)
        receipt["costs"]["terminal_attempts"] = 128
        background_out.append((X, y, sums, sums))
        eng.proposals_.append(appended)
        return appended
    def admitted(engine, x, target, tr, folds, names, final, order, detail):
        assert final == [first, appended]
        detail["costs"]["existing_attempts"] = 12
        return challenger
    monkeypatch.setattr(kernel, "_discover_blocks", discover)
    monkeypatch.setattr(_accepted_ratio, "accepted_ratio", admitted)
    monkeypatch.setattr(eng, "_archive_output_proposals", lambda pool, seed: eng.proposals_.extend(pool))
    eng._assembly_context = {"archive":partial(kernel.archive_kernel_blocks, eng, X, y, train,
                                               (build,verify), list("abc"), 1, 23, 112)}
    ensemble = FeatureEngineeringEnsemble([("surrogate",eng)],list("abc"),max_generated_features=2)
    receipt = eng.report_["weak_kernel_archive"]
    slot = receipt["accepted_numerator_output_slot"]
    assert eng.proposals_ == [first, appended, challenger]
    assert slot["budget"] == room and slot["spent"] == (3 if room==3 else 0)
    assert receipt["spent"] == sum(receipt["costs"].values()) == 140 + slot["spent"]
    assert receipt["spent"] <= receipt["global_balance"]
    output = [first, appended]
    if room == 3:
        assert slot["replaced"] and min(slot["relative"]) >= .15
        output[slot["index"]] = challenger
    assert ensemble.get_feature_names_out() == list("abc") + [p.name for p in output]
    np.testing.assert_allclose(ensemble.transform(X[:12])[:,3:], np.column_stack([p.transform(X[:12]) for p in output]))


def test_nonlinear_background_recovers_secondary_product():
    rng = np.random.RandomState(923)
    X = rng.uniform(-1, 1, (512, 4))
    weak = X[:, 1] * X[:, 3]
    y = 3 * X[:, 0]**2 + weak
    original = y.copy()
    config = FeatureEngineeringConfig()
    ensemble = _fit_feature_engines(
        X, y, ["a", "b", "c", "d"], config, seed=37,
        complexity_spec=FeatureComplexitySpec.from_user(4),
        dimension_spec=None, exponent_policy=None,
    )
    engine = ensemble.engines_[0][1]
    report = engine.report_["nonlinear_background"]
    assert report["removed"] and report["column"] == 0
    assert (report["screening_fits"], report["full_training_fits"]) == (16, 1)
    assert any(np.allclose(p.node.evaluate(X), weak) for p in engine.proposals_
               if p.accepted and p.node is not None)
    np.testing.assert_array_equal(y, original)
    for control in (6 * X[:, 0] + weak, rng.normal(size=len(X))):
        residual, report = engine._nonlinear_background(X, control, np.arange(358))
        assert residual is control and not report["removed"]
        assert report["full_training_fits"] == 0


def test_relative_nonlinear_background_replays_selected_weak_product():
    rng = np.random.default_rng(31741)
    main, left, right, *_ = rng.permutation(6)
    X = rng.uniform(-1, 1, (512, 6))
    iid = rng.uniform(-1, 1, (384, 6))
    shifted = rng.uniform(-1.17, 1.28, (384, 6))
    y = (2.8 * X[:, main] + .52 * X[:, main]**2
         + .14 * X[:, left] * X[:, right] + .025 * rng.normal(size=len(X)))
    fit_rng = np.random.RandomState(31741)
    fit_rng.randint(0, 2**31 - 1)
    ensemble = _fit_feature_engines(
        X, y, [f"x{i}" for i in range(6)], FeatureEngineeringConfig(),
        seed=fit_rng.randint(0, 2**31 - 1), kernel_seed=31741,
        complexity_spec=FeatureComplexitySpec.from_user(6),
        dimension_spec=None, exponent_policy=None,
    )
    receipt = ensemble.engines_[0][1].report_["nonlinear_background"]
    assert receipt["removed"] and receipt["column"] == main
    assert min(receipt["oof_nonlinear_gain"]) < .05
    assert min(receipt["linear_oof"]) >= .95 and min(receipt["relative_gain"]) >= .35
    assert (receipt["screening_fits"], receipt["full_training_fits"]) == (24, 1)
    iid_features = ensemble.transform(iid)[:, 6:]
    shifted_features = ensemble.transform(shifted)[:, 6:]
    assert any(np.allclose(a, iid[:, left] * iid[:, right])
               and np.allclose(b, shifted[:, left] * shifted[:, right])
               for a, b in zip(iid_features.T, shifted_features.T))


def test_paid_variance_partner_uses_last_nine_units_and_replays_in_open_slot(monkeypatch):
    # Keep the original nine-unit balance by making the optional binary donation ineligible.
    monkeypatch.setattr(SurrogateFeatureEngineer, "_residual_split_min_budget",
                        staticmethod(lambda width, anchor_count: 129))
    seed = 48131
    rng = np.random.default_rng(seed)
    a, b, c, d, e, f, g, _ = rng.permutation(8)
    X = rng.uniform(-1, 1, (512, 8))
    iid = rng.uniform(-1, 1, (384, 8))
    shifted = rng.uniform(-1.15, 1.25, (384, 8))

    def coordinate(Z):
        return Z[:, a]*Z[:, b]*Z[:, c] - Z[:, d]*Z[:, e]*Z[:, f]

    y = coordinate(X) + .24*X[:, g] + .016*rng.normal(size=len(X))
    seeds = np.random.RandomState(seed)
    seeds.randint(0, 2**31-1)
    ensemble = _fit_feature_engines(
        X, y, [f"x{i}" for i in range(8)], FeatureEngineeringConfig(),
        seed=seeds.randint(0, 2**31-1), kernel_seed=seed,
        complexity_spec=FeatureComplexitySpec.from_user(8), dimension_spec=None, exponent_policy=None,
    )
    engine = ensemble.engines_[0][1]
    archive = engine.report_["weak_kernel_archive"]
    detail = archive["variance_partner"]
    assert detail["passed"] == 1
    assert detail["initial_room"] == 9 and not detail["after_old_tail"]
    assert detail["available_before"] == detail["spent"] == sum(detail["costs"].values()) == 9
    assert archive["spent"] == sum(archive["costs"].values()) == archive["global_balance"]
    assert archive["literal_refinement"]["budget"] == 0
    proposal, = [p for p in engine.proposals_ if p.relation_kind == "variance_partner"]
    assert detail["archived_signature"] == proposal.node.signature
    assert ensemble.get_feature_names_out()[-1] == proposal.name
    orientation = np.sign(proposal.transform(iid)[0] * coordinate(iid)[0])
    for Z in (iid, shifted):
        np.testing.assert_allclose(ensemble.transform(Z)[:, -1], orientation * coordinate(Z), atol=1e-12)


@pytest.mark.parametrize("room,has_beta,after,at_call,reason", [
    (10, False, False, 10, "no_paid_background"),
    (14, True, False, 14, "paid_dictionary"),
    (15, True, True, 8, "balance"),
    (16, True, True, 9, "paid_dictionary"),
])
def test_variance_partner_respects_old_tail(room, has_beta, after, at_call, reason, monkeypatch):
    from mysr import _kernel_archive as kernel, _literal_profile
    from mysr._variance_partner import PaidWords

    X = np.ones((32, 6))
    train = np.arange(24)
    paid = PaidWords(X, train)
    if has_beta:
        paid.beta = np.zeros(7)
    engine = SurrogateFeatureEngineer()
    engine.report_ = dict(observed_extension_counts={}, projected_surrogate={}, support_split={"attempts":0},
                          observed_shifted_ratio={"readouts":0}, candidate_budgets={"structural":1024-6-128-room})

    def discover(*args, selected, background_out):
        receipt = args[-1]
        receipt["costs"]["terminal_attempts"] = receipt["spent"] = 128
        background_out.append(None)

    def literal(*args):
        args[-1]["costs"]["fits"] = 7

    monkeypatch.setattr(kernel, "_discover_blocks", discover)
    monkeypatch.setattr(_literal_profile, "refine_literal", literal)
    kernel.archive_kernel_blocks(engine, X, X[:,0], train, ([], []), list("abcdef"), 1, 2, 112,
                                 paid_words=paid)
    receipt = engine.report_["weak_kernel_archive"]
    detail = receipt["variance_partner"]
    assert (detail["initial_room"], detail["after_old_tail"], detail["available_before"]) == (room, after, at_call)
    assert detail["reason"] == reason and detail["spent"] == 0
    assert receipt["spent"] == sum(receipt["costs"].values()) == 135


@pytest.mark.parametrize("cap,duplicate", [(3, False), (2, False), (3, True)])
def test_variance_append_after_weak_winner_and_replacement(cap, duplicate):
    a, b = map(FeatureNode.variable, range(2))
    def proposal(op):
        node = FeatureNode(op, (a, b))
        return FeatureProposal(op, 0, 1, op, node.signature, 0., 1., 1., True, node=node)
    old, winner, replacement, variance = map(proposal, ("sub", "mul", "add", "div"))
    if duplicate:
        variance = replacement
    engine = SurrogateFeatureEngineer()
    engine.proposals_ = [old]
    engine.accepted_proposals_ = [old]
    engine.report_ = {}
    def archive(*, selected, assembled, on_replace):
        assert assembled == selected == [old]
        working = (old.node.signature, winner.node.signature)
        on_replace((working, 0, replacement))
        engine.proposals_.extend([winner, replacement, variance])
        engine.report_["weak_kernel_archive"] = {"variance_partner": {"archived_signature": variance.node.signature}}
        return winner
    engine._assembly_context = {"archive": archive}
    ensemble = FeatureEngineeringEnsemble([("surrogate", engine)], ["x", "y"], max_generated_features=cap)
    expected = [replacement, winner]
    if cap == 3 and not duplicate:
        expected.append(variance)
    assert ensemble.get_feature_names_out() == ["x", "y"] + [p.name for p in expected]
    X = np.array([[1., 2.], [4., 3.]])
    np.testing.assert_allclose(ensemble.transform(X)[:, 2:], np.column_stack([p.transform(X) for p in expected]))


def test_residual_compact_split_pays_for_background_and_finds_missing_product():
    rng = np.random.default_rng(85419)
    X = rng.uniform(-1.4, 1.4, (512, 6))
    train, build, verify = np.split(rng.permutation(len(X)), [358, 435])
    parent = FeatureNode("mul", tuple(map(FeatureNode.variable, [3, 4])))
    anchor = FeatureProposal("mul", 3, 4, "anchor", "x3*x4", 0., 1., 1., True, node=parent)
    y = 3.1*parent.evaluate(X) + .82*X[:, 2]*X[:, 5]
    engine = SurrogateFeatureEngineer()
    engine.dimension_spec_ = None
    engine.complexity_spec_ = FeatureComplexitySpec.from_user(6)

    def run(target, parents):
        return engine._residual_compact_split(X, target, train, (build, verify), list("abcdef"), parents, 128)

    winner, receipt = run(y, [anchor])
    assert receipt["min_gain"] >= .5
    assert sum(receipt["costs"].values()) == 128
    assert receipt["costs"]["moment_associations"] == 24
    assert winner.relation_kind == "residual_support_split"
    shift = rng.uniform(-1.65, 1.5, (192, 6))
    np.testing.assert_allclose(winner.transform(shift), shift[:, 2]*shift[:, 5])
    moderate = .9*parent.evaluate(X) + X[:, 2]*X[:, 5]
    winner, receipt = run(moderate, [anchor])
    assert .35 < receipt["min_gain"] < .5 and winner is None
    assert sum(receipt["costs"].values()) == 5
    assert receipt["costs"]["frozen_fit"] == receipt["costs"]["split_attempts"] == 0
    assert sum(run(y, [])[1]["costs"].values()) == 0
    winner, receipt = run(X[:, 0], [anchor])
    assert winner is None and sum(receipt["costs"].values()) == 2


@pytest.mark.parametrize("cap,expected", [(3, ["old", "variance", "residual"]), (2, ["old", "variance"])])
def test_residual_split_archives_after_variance_append(cap, expected):
    from types import SimpleNamespace

    a, b = map(FeatureNode.variable, range(2))
    def proposal(op, name):
        node = FeatureNode(op, (a, b))
        return FeatureProposal(op, 0, 1, name, node.signature, 0., 1., 1., True, node=node)
    old, variance, residual = (proposal(op, name) for op, name in
                               (("add", "old"), ("mul", "variance"), ("sub", "residual")))
    receipt = {}
    engine = SimpleNamespace(accepted_proposals_=[old], proposals_=[old], report_={
        "projected_surrogate": {"compact": {"residual_split": receipt}},
        "weak_kernel_archive": {"variance_partner": {"archived_signature": variance.node.signature}}})
    def old_archive(**kwargs):
        engine.proposals_.append(variance)
    engine._archive_output_proposals = lambda pool, seed: engine.proposals_.extend(pool)
    engine._assembly_context = {"archive": old_archive, "residual_split": (residual, 1)}
    ensemble = FeatureEngineeringEnsemble([("surrogate", engine)], ["a", "b"], max_generated_features=cap)
    assert ensemble.get_feature_names_out() == ["a", "b", *expected]
    assert engine.proposals_ == [old, variance, residual]
    assert receipt == {"archived": True, "appended": cap == 3}


def test_late_split_uses_assembled_order_and_actual_kernel_remainder():
    from types import SimpleNamespace

    a, b = map(FeatureNode.variable, range(2))
    def proposal(op):
        node = FeatureNode(op, (a, b))
        return FeatureProposal(op, 0, 1, op, node.signature, 0., 1., 1., True, node=node)
    old, variance, residual = map(proposal, ("add", "mul", "sub"))
    kernel = dict(global_balance=102, budget=88, spent=88, costs={"original": 88},
                  variance_partner={"archived_signature": variance.node.signature})
    engine = SimpleNamespace(accepted_proposals_=[old], proposals_=[old], report_={
        "weak_kernel_archive": kernel, "observed_extension_counts": {"ordinary": {"residual_funded": 30}}})
    def archive(**kwargs):
        engine.proposals_.append(variance)
    def search(assembled, budget):
        assert assembled == [old, variance]
        assert budget == 14
        return residual, {"costs": {"fitted": 11}}
    engine._archive_output_proposals = lambda pool, seed: engine.proposals_.extend(pool)
    engine._assembly_context = {"archive": archive, "late_residual_split": (search, 1)}
    ensemble = FeatureEngineeringEnsemble([("surrogate", engine)], ["a", "b"], max_generated_features=3)
    assert ensemble.get_feature_names_out() == ["a", "b", "add", "mul", "sub"]
    assert kernel["spent"] == sum(kernel["costs"].values()) == 99
    assert kernel["late_residual_split"]["appended"]


@pytest.mark.parametrize("width,expected_funding", [(19, True), (20, False)])
def test_binary_donor_checks_the_late_split_minimum(width, expected_funding):
    rng = np.random.default_rng(523)
    X = rng.uniform(-1, 1, (180, width))
    train, build, verify = np.split(np.arange(len(X)), [126, 153])
    eng = SurrogateFeatureEngineer()
    eng.dimension_spec_ = None
    eng.complexity_spec_ = FeatureComplexitySpec.from_user(width)
    receipt = {}
    eng._observed_structural_candidates(
        X, X[:, 0]*X[:, 1], train, build, verify, [f"x{i}" for i in range(width)],
        32, 200, ordinary_handoff_slots=4, allow_residual_donor=True, extension_report=receipt)
    assert receipt["ordinary"]["funded_tail"] == 4
    assert (receipt["ordinary"]["residual_funded"] > 0) == expected_funding
    if expected_funding:
        protected = {}
        eng._observed_structural_candidates(
            X, X[:, 0]*X[:, 1], train, build, verify, [f"x{i}" for i in range(width)],
            32, 200, ordinary_handoff_slots=4, extension_report=protected)
        assert protected["ordinary"]["residual_funded"] == 0
        assert protected["ordinary"]["funded_tail"] == 4
        assert protected["moment"] == receipt["moment"]
        assert (protected["ordinary"]["attempted"] - receipt["ordinary"]["attempted"]
                == receipt["ordinary"]["residual_funded"])


@pytest.mark.parametrize("room,signal,reserved", [(128, True, 3), (61, True, 0), (62, False, 3)])
def test_full_late_residual_slot_spends_only_after_search(room, signal, reserved):
    from functools import partial

    rng = np.random.default_rng(85419)
    X = rng.uniform(-1.4, 1.4, (512, 6))
    train, h, v = np.split(rng.permutation(len(X)), [358, 435])
    def prior(i, j):
        node = FeatureNode("mul", tuple(map(FeatureNode.variable, (i, j))))
        return FeatureProposal("mul", i, j, node.signature, node.signature, 0., 1., 1., True, node=node)
    anchor, other = prior(3, 4), prior(0, 1)
    y = 3.1*anchor.transform(X) + .82*X[:, 2]*X[:, 5] if signal else X[:, 0]
    eng = SurrogateFeatureEngineer()
    eng.dimension_spec_ = None
    eng.complexity_spec_ = FeatureComplexitySpec.from_user(6)
    eng.accepted_proposals_ = [anchor, other]
    eng.proposals_ = [anchor, other]
    kernel = dict(global_balance=200, spent=200-room, budget=200-room, costs={"original": 200-room})
    names = list("abcdef")
    eng.report_ = {"weak_kernel_archive": kernel, "observed_extension_counts": {"ordinary": {"residual_funded": room}}}
    eng._archive_output_proposals = lambda pool, seed: eng.proposals_.extend(pool)
    eng._assembly_context = {
        "late_residual_split": (partial(eng._residual_compact_split, X, y, train, (h,v), names, assembled=True), 1),
        "compare_late_split": partial(eng._late_split_output_slot, X, y, train, (h,v))}
    ensemble = FeatureEngineeringEnsemble([("surrogate", eng)], names, max_generated_features=2)
    detail = kernel["late_residual_split"]
    assert (detail["budget"], detail["slot_reserved"]) == (room-reserved, reserved)
    assert kernel["spent"] == sum(kernel["costs"].values()) <= 200
    if room == 128:
        slot = kernel["late_residual_output_slot"]
        assert slot["replaced"] and slot["spent"] == 3 and min(slot["relative"]) >= .15
        assert anchor.name in ensemble.get_feature_names_out() and other.name not in ensemble.get_feature_names_out()
        shift = rng.uniform(-1.65, 1.5, (192, 6))
        np.testing.assert_allclose(eng.proposals_[-1].transform(shift), shift[:,2]*shift[:,5])
    else:
        assert "late_residual_output_slot" not in kernel
        assert set(ensemble.get_feature_names_out()[-2:]) == {anchor.name, other.name}


@pytest.mark.parametrize("qualified", [True, False])
def test_projected_qualification_excludes_ordinary_residual_donation(monkeypatch, qualified):
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(93429)
    X = rng.normal(size=(180, 16))
    y = X[:, 0]
    eng = SurrogateFeatureEngineer(random_state=21)
    eng._assembly_context = {}
    def surrogate(points, target, seed):
        eng._last_surrogate_retry_count = 0
        model = LinearRegression() if qualified and points.shape[1] == 4 else DummyRegressor()
        return model.fit(points, target)
    monkeypatch.setattr(eng, "_fit_surrogate", surrogate)
    class ReachedObserved(Exception):
        pass
    def observed(*args, **kwargs):
        assert kwargs["ordinary_handoff_slots"] == 4
        assert kwargs["allow_residual_donor"] is (not qualified)
        raise ReachedObserved
    monkeypatch.setattr(eng, "_observed_structural_candidates", observed)
    with pytest.raises(ReachedObserved):
        eng.fit(X, y)
