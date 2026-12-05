"""Frozen legacy coverage, random padding and bounded construction regressions."""

import hashlib
import json

import numpy as np
import pytest

import mysr.feat_engine as module
from mysr.feat_engine import FEATLikeFeatureEngineer
from mysr.feature_engineering import (
    FEATEngineConfig,
    FeatureComplexitySpec,
    FeatureNode,
)

# Captured from the immutable eager implementation on independent input arrays.
BASELINES = [
    {
        "case": {
            "nfeatures": 1,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 12,
                "max_depth": 1,
                "seed_layout": "balanced",
                "unary_operators": ["sin", "square"],
                "binary_operators": ["add", "mul"],
            },
        },
        "signature_sha256": "a0a1b5741728595b8d14e78428a46415e8455ac50c8c77facb7b59006fc4414c",
        "seed_count": 4,
    },
    {
        "case": {
            "nfeatures": 1,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 12,
                "max_depth": 3,
                "seed_layout": "balanced",
                "unary_operators": ["sin", "square"],
                "binary_operators": ["add", "mul"],
            },
        },
        "signature_sha256": "d1be4c13e523519980e3ab849ee027844dfcfd84719ab452843e1c75627345fc",
        "seed_count": 12,
    },
    {
        "case": {
            "nfeatures": 1,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 96,
                "max_depth": 3,
                "seed_layout": "balanced",
            },
        },
        "signature_sha256": "9c4ea847f634a75898352119aa8791671f53bed4cd86b8e7e1e3fd455a0158e4",
        "seed_count": 96,
    },
    {
        "case": {
            "nfeatures": 3,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 12,
                "max_depth": 2,
                "seed_layout": "balanced",
            },
        },
        "signature_sha256": "8342c375a05180e1bfa0b3093bc55925420ae17a07e4aa4ae71f4f23d4addf39",
        "seed_count": 12,
    },
    {
        "case": {
            "nfeatures": 3,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 96,
                "max_depth": 3,
                "seed_layout": "balanced",
            },
        },
        "signature_sha256": "bbebb6ce7c5a9028d3b5a933ce138b012e8c65f6d0d7e7695a310d4517d7ba69",
        "seed_count": 96,
    },
    {
        "case": {
            "nfeatures": 6,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 12,
                "max_depth": 2,
                "seed_layout": "balanced",
                "unary_operators": ["sin", "square"],
                "binary_operators": ["add", "mul"],
            },
        },
        "signature_sha256": "9838499804d4fd8c383862c72df331f5850717252b66f6e17dc7b2e84b11a047",
        "seed_count": 12,
    },
    {
        "case": {
            "nfeatures": 6,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 96,
                "max_depth": 3,
                "seed_layout": "balanced",
            },
        },
        "signature_sha256": "6547bbc0265c2fbd2d4a1e760c519d0331a7df6d94dce074e1729519a00a2ac0",
        "seed_count": 96,
    },
    {
        "case": {
            "nfeatures": 12,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 12,
                "max_depth": 3,
                "seed_layout": "balanced",
                "unary_operators": ["sin", "square"],
                "binary_operators": ["add", "mul"],
            },
        },
        "signature_sha256": "9838499804d4fd8c383862c72df331f5850717252b66f6e17dc7b2e84b11a047",
        "seed_count": 12,
    },
    {
        "case": {
            "nfeatures": 12,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 96,
                "max_depth": 3,
                "seed_layout": "balanced",
                "unary_operators": ["sin", "square"],
                "binary_operators": ["add", "mul"],
            },
        },
        "signature_sha256": "a17f2a85d695b1eb5c5427eae80ac1182d842f3eb7ecbb5acc667484b30cc8eb",
        "seed_count": 96,
    },
    {
        "case": {
            "nfeatures": 12,
            "configuration": {
                "enabled": True,
                "max_seed_nodes": 96,
                "max_depth": 3,
                "seed_layout": "balanced",
            },
        },
        "signature_sha256": "4bf16afaa9b0415aeeff0e06ac6ff8471c15facb8ce40e2d7f74e78b5fd54210",
        "seed_count": 96,
    },
    {
        "case": {
            "nfeatures": 1,
            "configuration": {
                "unary_operators": [],
                "binary_operators": [],
                "enabled": True,
                "max_seed_nodes": 12,
                "max_depth": 3,
                "seed_layout": "legacy",
            },
        },
        "signature_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        "seed_count": 0,
    },
    {
        "case": {
            "nfeatures": 1,
            "configuration": {
                "unary_operators": ["reciprocal", "exp"],
                "binary_operators": ["div", "sub", "normalized_sub"],
                "enabled": True,
                "max_seed_nodes": 12,
                "max_depth": 3,
                "seed_layout": "legacy",
            },
        },
        "signature_sha256": "ba68fd66d1a5014dab37a9f1a1f29214284da7e48ea773186f81790d8985689f",
        "seed_count": 8,
    },
    {
        "case": {
            "nfeatures": 1,
            "configuration": {
                "unary_operators": ["reciprocal", "exp"],
                "binary_operators": ["div", "sub", "normalized_sub"],
                "enabled": True,
                "max_seed_nodes": 256,
                "max_depth": 3,
                "seed_layout": "legacy",
            },
        },
        "signature_sha256": "f797cdc9974901ef035cc6d18139f35ae09858dd01ef9c022a990c5745b81745",
        "seed_count": 64,
    },
    {
        "case": {
            "nfeatures": 3,
            "configuration": {
                "unary_operators": [],
                "binary_operators": [],
                "enabled": True,
                "max_seed_nodes": 12,
                "max_depth": 3,
                "seed_layout": "legacy",
            },
        },
        "signature_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        "seed_count": 0,
    },
    {
        "case": {
            "nfeatures": 3,
            "configuration": {
                "unary_operators": ["reciprocal", "exp"],
                "binary_operators": ["div", "sub", "normalized_sub"],
                "enabled": True,
                "max_seed_nodes": 12,
                "max_depth": 3,
                "seed_layout": "legacy",
            },
        },
        "signature_sha256": "f1ff74d0a6460353282a889e5f94fbefeab543c3a98c9b5164e3beddbb82fa77",
        "seed_count": 12,
    },
    {
        "case": {
            "nfeatures": 3,
            "configuration": {
                "unary_operators": ["reciprocal", "exp"],
                "binary_operators": ["div", "sub", "normalized_sub"],
                "enabled": True,
                "max_seed_nodes": 256,
                "max_depth": 3,
                "seed_layout": "legacy",
            },
        },
        "signature_sha256": "22277278685627f038697ed7a867aa4327208cc9c427f13100730661141902e3",
        "seed_count": 191,
    },
    {
        "case": {
            "nfeatures": 3,
            "data": "constant",
            "configuration": {
                "enabled": True,
                "max_depth": 1,
                "max_seed_nodes": 24,
                "seed_layout": "balanced",
            },
        },
        "signature_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        "seed_count": 0,
    },
    {
        "case": {
            "nfeatures": 3,
            "data": "duplicate_columns",
            "configuration": {
                "enabled": True,
                "max_depth": 3,
                "max_seed_nodes": 24,
                "seed_layout": "balanced",
            },
        },
        "signature_sha256": "9b005ef50dedaa90395f9d7fa36d1d4ac05da696bacc72cd3491668842d319e8",
        "seed_count": 24,
    },
    {
        "case": {
            "nfeatures": 12,
            "configuration": {
                "enabled": True,
                "max_depth": 3,
                "max_seed_nodes": 96,
                "seed_layout": "legacy",
                "unary_operators": ["sin", "square", "sin"],
                "binary_operators": ["sub", "div", "normalized_sub"],
            },
        },
        "signature_sha256": "f4ab14ca40fe7fa97256aeb0bd1b13bdccfcee7007a32ed60618a160d105ba5e",
        "seed_count": 96,
    },
]


def _engine(X, **configuration):
    e = FEATLikeFeatureEngineer(FEATEngineConfig(**configuration), random_state=19351)
    e.n_features_in_ = X.shape[1]
    e.complexity_spec_ = FeatureComplexitySpec.from_user(X.shape[1])
    e.dimension_spec_ = None
    return e


@pytest.mark.parametrize("baseline", BASELINES)
def test_library_matches_frozen_eager_implementation(baseline):
    case = baseline["case"]
    X = np.random.default_rng(19350).uniform(-1.4, 1.4, (32, case["nfeatures"]))
    if case.get("data") == "constant":
        X[:] = 0
    if case.get("data") == "duplicate_columns":
        X[:, 1:] = X[:, :1]
    e = _engine(X, **case["configuration"])
    nodes = e._make_seed_nodes(X, np.random.RandomState(19351))
    actual = hashlib.sha256(
        json.dumps([n.signature for n in nodes]).encode()
    ).hexdigest()
    assert actual == baseline["signature_sha256"]
    assert len(nodes) == baseline["seed_count"]


@pytest.mark.parametrize(
    "n,unary,binary,expected",
    [
        (1, ("sin", "square"), ("add", "mul"), 5),
        (3, ("sin", "square"), ("add", "mul"), 57),
        (6, ("sin", "square"), ("add", "mul"), 240),
        (12, ("sin", "square"), ("add", "mul"), 984),
        (6, None, None, 8130),
        (12, None, None, 33036),
        (3, ("sin", "sin", "square"), ("sub", "mul", "sub", "normalized_sub"), 207),
        (3, (), ("normalized_sub",), 6),
        (3, (), (), 3),
    ],
)
def test_unfiltered_cardinality_preserves_legacy_padding_threshold(
    n, unary, binary, expected
):
    changes = {}
    if unary is not None:
        changes["unary_operators"] = unary
    if binary is not None:
        changes["binary_operators"] = binary
    e = _engine(np.ones((4, n)), **changes)
    assert e._deterministic_seed_count() == expected


@pytest.mark.parametrize("nfeatures", [128, 1024])
@pytest.mark.parametrize("layout", ["legacy", "balanced"])
def test_small_library_never_materializes_the_quadratic_unused_pool(
    monkeypatch, nfeatures, layout
):
    X = np.random.default_rng(19354).uniform(0.2, 1.2, (32, nfeatures))
    e = _engine(X, enabled=True, max_seed_nodes=96, seed_layout=layout)
    count = [0]

    def charge():
        count[0] += 1
        assert count[0] <= 192, "unused candidates were materialized before filtering"

    class BoundedNode:
        def __new__(cls, *args, **kwargs):
            charge()
            return FeatureNode(*args, **kwargs)

        @staticmethod
        def variable(index):
            charge()
            return FeatureNode.variable(index)

    monkeypatch.setattr(module, "FeatureNode", BoundedNode)
    nodes = e._make_seed_nodes(X, np.random.RandomState(19351))
    assert len(nodes) == 96 and count[0] == 107


@pytest.mark.parametrize("capacity,expected_draws", [(2, 1), (1000, 500)])
def test_padding_draws_happen_before_a_deterministic_prefix_can_stop(
    monkeypatch, capacity, expected_draws
):
    X = np.linspace(0.2, 1.2, 32)[:, None]
    e = _engine(
        X,
        unary_operators=("sin", "square"),
        binary_operators=(),
        max_seed_nodes=capacity,
    )
    rng, control = np.random.RandomState(19351), np.random.RandomState(19351)
    calls = []

    def padding(state, depth):
        calls.append(int(state.randint(100)))
        return FeatureNode.variable(0)

    monkeypatch.setattr(e, "_random_node", padding)
    nodes = e._make_seed_nodes(X, rng)
    expected = [int(control.randint(100)) for _ in range(expected_draws)]
    assert calls == expected and len(nodes) == 2
    np.testing.assert_array_equal(
        rng.randint(2**30, size=16), control.randint(2**30, size=16)
    )


def test_depth_pruning_does_not_change_the_original_padding_decision(monkeypatch):
    X = np.random.default_rng(19350).uniform(-1.4, 1.4, (32, 3))
    e = _engine(
        X,
        unary_operators=("sin", "square"),
        binary_operators=("add", "mul"),
        max_seed_nodes=24,
        max_depth=1,
    )

    def unexpected(*args):
        raise AssertionError("depth pruning invented random padding")

    monkeypatch.setattr(e, "_random_node", unexpected)
    assert len(e._make_seed_nodes(X, np.random.RandomState(19351))) == 12


def test_signature_sorting_keeps_the_original_numeric_child_order():
    X = np.random.default_rng(19350).uniform(-1.4, 1.4, (32, 12))
    e = _engine(
        X,
        unary_operators=("sin", "square"),
        binary_operators=("add",),
        max_seed_nodes=96,
        max_depth=2,
    )
    nodes = e._make_seed_nodes(X, np.random.RandomState(19351))
    assert [n.signature for n in nodes[24:30]] == [
        "square(add(x0,x1))",
        "sin(add(x0,x1))",
        "square(add(x0,x10))",
        "sin(add(x0,x10))",
        "square(add(x0,x11))",
        "sin(add(x0,x11))",
    ]
    witness = next(n for n in nodes if n.signature == "sin(add(x10,x2))")
    assert [n.index for n in witness.children[0].children] == [2, 10]
    np.testing.assert_array_equal(witness.evaluate(X), np.sin(X[:, 2] + X[:, 10]))
