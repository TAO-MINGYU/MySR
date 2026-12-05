"""Structure-level, profile-local learning without changing legacy callbacks."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from mysr.rnn_gpsr import (
    TorchRNNConfig,
    TorchRNNGenerator,
    _grammar_token_mask,
    _language_batch,
    _make_policy,
    _profile_policy_loss,
    _profile_training_corpus,
    _sample_expression_batch,
    make_julia_rnn_generator,
)


def _corpus():
    return [
        [1],
        [2],
        [3, 1, 1],
        [3, 1, 2],
        [3, 2, 1],
        [3, 2, 2],
        [3, 3, 1, 1, 2],
        [3, 1, 3, 2, 2],
        [3, 3, 2, 1, 1],
        [3, 2, 3, 1, 2],
    ]


def _context(**kwargs):
    return dict(
        version=1,
        strategy="profile_diverse",
        output=2,
        profile="specialist",
        allowed_token_mask=[True, True, True],
        **kwargs,
    )


def _generator(**kwargs):
    return TorchRNNGenerator(
        TorchRNNConfig(
            hidden_size=8,
            embedding_size=4,
            epochs=2,
            patience=2,
            min_validation_spearman=-1.0,
            **kwargs,
        )
    )


def _call(generator, sequences=None, costs=None, context=None):
    sequences = _corpus() if sequences is None else sequences
    costs = np.arange(len(sequences), dtype=float) if costs is None else costs
    return generator(
        sequences,
        costs,
        [0, 0, 2],
        12,
        7,
        41,
        "empirical",
        1,
        "backend_bootstrap",
        True,
        _context() if context is None else context,
    )


def test_structure_labels_use_best_finite_numeric_instance():
    rows = [[1], [2], [1], [1], [2], [3, 1, 2]]
    sequences, costs, report = _profile_training_corpus(
        rows, [5.0, np.inf, 2.0, np.nan, 4.0, 3.0], [0, 0, 2], 7, [True] * 3
    )
    assert sequences == [[1], [2], [3, 1, 2]]
    np.testing.assert_array_equal(costs, [2.0, 4.0, 3.0])
    assert report == {
        "raw_training_count": 6,
        "unique_structure_count": 3,
        "finite_training_count": 4,
        "finite_unique_structure_count": 3,
        "invalid_training_count": 0,
    }


def test_unique_structure_split_does_not_leak_or_duplicate_training_rows():
    rows = _corpus() * 3
    generator = _generator()
    result = _call(generator, rows)
    report = generator.diagnostics_[-1]
    assert report["raw_training_count"] == 30
    assert report["training_count"] == 10
    assert report["train_validation_structure_overlap"] == 0
    assert report["training_split_count"] + report["validation_count"] == 10
    assert report["token_epochs"] == report["actual_epochs"] * sum(map(len, _corpus()))
    assert (
        report["token_epochs"]
        == report["training_token_epochs"] + report["validation_token_epochs"]
    )
    assert report["output"] == 2 and report["profile"] == "specialist"
    assert report["cpu_seconds"] > 0
    assert len(result) == len(set(map(tuple, result)))


def test_insufficient_unique_corpus_falls_back_without_importing_torch(monkeypatch):
    import mysr.rnn_gpsr as module

    monkeypatch.setattr(
        module, "ensure_torch_available", lambda: pytest.fail("should not load torch")
    )
    generator = _generator()
    result = _call(generator, [[1], [2]] * 8)
    assert result == [[1], [2]]
    report = generator.diagnostics_[-1]
    assert report["fallback_reason"] == "insufficient_unique_structures"
    assert report["actual_epochs"] == 0 and report["training_count"] == 2


@pytest.mark.parametrize("cost", [np.nan, np.inf, -np.inf])
def test_all_nonfinite_has_empty_diagnostic_fallback(cost):
    generator = _generator()
    assert _call(generator, costs=[cost] * 10) == []
    report = generator.diagnostics_[-1]
    assert report["fallback_reason"] == "no_finite_legal_structures"
    assert report["finite_training_count"] == 0 and not report["accepted"]
    assert np.isnan(report["validation_spearman"])


def test_all_ties_does_not_invent_validation_acceptance():
    generator = _generator()
    assert _call(generator, costs=[2.0] * 10)
    report = generator.diagnostics_[-1]
    assert report["fallback_reason"] == "all_costs_tied"
    assert report["actual_epochs"] == 0 and not report["accepted"]
    assert np.isnan(report["validation_spearman"])


@pytest.mark.parametrize("budget", [0, 1, 35, 70])
def test_token_epoch_budget_caps_training_and_validation(budget):
    generator = _generator()
    _call(generator, context=_context(max_token_epochs=budget))
    report = generator.diagnostics_[-1]
    assert report["token_epochs"] <= budget
    assert report["actual_epochs"] <= budget // sum(map(len, _corpus()))


def test_incomplete_unknown_and_forbidden_tokens_never_train():
    rows = [[3, 1], [1, 2], [0], [4], [], [2], [1]]
    sequences, costs, report = _profile_training_corpus(
        rows, np.arange(7), [0, 0, 2], 7, [True, False, True]
    )
    assert sequences == [[1]] and costs.tolist() == [6.0]
    assert report["invalid_training_count"] == 6


def test_training_rows_bound_uses_configured_epochs_and_refuses_overflow():
    generator = _generator()
    _call(generator, context=_context(max_training_rows=10))
    report = generator.diagnostics_[-1]
    assert report["max_token_epochs"] == 10 * 7 * generator.config.epochs
    assert report["token_epochs"] <= report["max_token_epochs"]
    _call(generator, context=_context(max_training_rows=9))
    report = generator.diagnostics_[-1]
    assert report["fallback_reason"] == "training_row_budget_exceeded"
    assert report["token_epochs"] == 0


@pytest.mark.parametrize("leaf", [1, 2])
def test_masked_regularizers_have_finite_gradients_and_ignore_illegal_logits(leaf):
    torch = pytest.importorskip("torch")
    rows = [[1], [3, 1, 1], [3, 3, 1, 1, 1], [3, 1, 3, 1, 1]]
    rows = [[leaf if token == 1 else token for token in row] for row in rows]
    forbidden = 2 - leaf
    inputs, targets, mask = _language_batch(torch, rows, 4, torch.device("cpu"))
    legal = _grammar_token_mask(
        torch, rows, [0, 0, 2], 7, torch.device("cpu"), mask_length=inputs.shape[1]
    )
    legal[:, :, forbidden] = False
    config = TorchRNNConfig(entropy_weight=0.2, diversity_weight=0.3)
    losses, gradients = [], []
    for forbidden_logit in (-100.0, 100.0):
        logits = torch.zeros(4, inputs.shape[1], 3)
        logits[:, :, forbidden] = forbidden_logit
        logits.requires_grad_()
        loss = _profile_policy_loss(
            torch,
            logits,
            targets,
            mask,
            torch.tensor([1.0, 0.5, 0.0, -1.0]),
            config,
            legal,
        )
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
        assert torch.count_nonzero(logits.grad[:, :, forbidden]) == 0
        losses.append(loss.item())
        gradients.append(logits.grad.clone())
    assert losses[0] == losses[1]
    torch.testing.assert_close(*gradients)


def test_masked_sampling_obeys_hard_features_and_remains_complete():
    torch = pytest.importorskip("torch")
    model, bos = _make_policy(
        torch, 3, TorchRNNConfig(hidden_size=8, embedding_size=4), "empirical"
    )
    samples = _sample_expression_batch(
        torch,
        model,
        bos,
        [0, 0, 2],
        7,
        torch.Generator().manual_seed(3),
        40,
        allowed_token_mask=[True, False, True],
    )
    assert all(row is not None and 2 not in row for row in samples)
    for row in samples:
        assert sum([0, 0, 2][token - 1] - 1 for token in row) == -1


def test_new_sampling_and_replay_are_deterministic():
    first, second = _generator(), _generator()
    assert _call(first) == _call(second)
    a, b = first.diagnostics_[0], second.diagnostics_[0]
    assert {k: v for k, v in a.items() if k != "cpu_seconds"} == {
        k: v for k, v in b.items() if k != "cpu_seconds"
    }
    assert (
        a["neural_novel_count"] + a["structural_replay_count"] == a["generated_count"]
    )


@pytest.mark.parametrize("failure", ["loss", "gradient", "parameters"])
def test_nonfinite_training_stops_with_explicit_reason(monkeypatch, failure):
    import mysr.rnn_gpsr as module

    torch = pytest.importorskip("torch")
    if failure == "loss":
        monkeypatch.setattr(
            module,
            "_profile_policy_loss",
            lambda *args: torch.tensor(float("nan"), requires_grad=True),
        )
    elif failure == "gradient":
        original = module._make_policy

        def bad_gradient(*args):
            model, bos = original(*args)
            next(model.parameters()).register_hook(
                lambda gradient: gradient * float("nan")
            )
            return model, bos

        monkeypatch.setattr(module, "_make_policy", bad_gradient)
    else:
        original = torch.optim.AdamW.step

        def bad_step(optimizer, *args, **kwargs):
            result = original(optimizer, *args, **kwargs)
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].fill_(float("nan"))
            return result

        monkeypatch.setattr(torch.optim.AdamW, "step", bad_step)
    generator = _generator()
    result = _call(generator)
    report = generator.diagnostics_[-1]
    assert report["fallback_reason"] == "nonfinite_training_" + failure
    assert not report["accepted"] and report["sampling_attempts"] == 0
    assert len(result) == 10 and len(set(map(tuple, result))) == 10


def test_julia_context_adapter_and_legacy_arity():
    from mysr.julia_import import jl

    class RecordingGenerator:
        def __init__(self):
            self.calls = []

        def __call__(self, *args):
            self.calls.append(args)
            return [[1]]

    generator = RecordingGenerator()
    adapter = make_julia_rnn_generator(jl, generator)
    read_afe = jl.seval("f -> f(Val(:rnn_afe_enabled))")
    assert not read_afe(adapter)
    assert read_afe(make_julia_rnn_generator(jl, generator, afe_enabled=True))
    call = jl.seval("""f -> begin
        args = ([[1]], [1.], [0, 0, 2], 2, 7, 4, :empirical, 1, :bootstrap, true)
        f(args...)
        f(args..., (version=1, strategy=:profile_diverse, output=2, profile=:a,
                    allowed_token_mask=Bool[true, false, true], max_token_epochs=32))
        f(Val(:initialization_report), [Dict(:output => 2, :profile => :a,
            :counts => Dict(:requested => 3, :actual => 2), :sources => [:bootstrap, :control])])
    end""")
    call(adapter)
    assert len(generator.calls[0]) == 10
    assert len(generator.calls[1]) == 11
    assert generator.calls[1][-1] == {
        "version": 1,
        "strategy": "profile_diverse",
        "output": 2,
        "profile": "a",
        "allowed_token_mask": [True, False, True],
        "max_token_epochs": 32,
        "max_training_rows": None,
    }
    assert generator.initialization_report_ == [
        {
            "output": 2,
            "profile": "a",
            "counts": {"requested": 3, "actual": 2},
            "sources": ["bootstrap", "control"],
        }
    ]


def test_legacy_neural_path_matches_frozen_before_source():
    path = (
        Path(__file__).resolve().parents[3]
        / "rnn-gpsr-validation/before-source/MySR/mysr/rnn_gpsr.py"
    )
    if not path.exists():
        pytest.skip("source baseline is a session validation artifact")
    spec = importlib.util.spec_from_file_location("frozen_legacy_rnn_gpsr", path)
    before = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = before
    spec.loader.exec_module(before)
    kwargs = {
        "hidden_size": 8,
        "embedding_size": 4,
        "epochs": 2,
        "patience": 2,
        "min_validation_spearman": -1.0,
    }
    old = before.TorchRNNGenerator(before.TorchRNNConfig(**kwargs))
    current = TorchRNNGenerator(TorchRNNConfig(**kwargs))
    args = (
        _corpus(),
        np.arange(10),
        [0, 0, 2],
        12,
        7,
        41,
        "empirical",
        1,
        "backend_bootstrap",
        True,
    )
    assert current(*args) == old(*args)
    assert current.diagnostics_ == old.diagnostics_


def test_afe_subtree_metadata_uses_actual_column_positions():
    from types import SimpleNamespace
    from mysr.feature_engineering import FeatureNode
    from mysr.rnn_gpsr import _accepted_subtree_keys

    a, b = FeatureNode.variable(0), FeatureNode.variable(1)
    accepted = [
        SimpleNamespace(name="actual_alias", node=FeatureNode("mul", (a, b))),
        SimpleNamespace(name="square_alias", node=FeatureNode("square", (b,))),
    ]
    assert _accepted_subtree_keys(accepted, ["a","b"], ["b","actual_alias","a"]) == {
        2: "mul(v1,v3)"
    }
    assert _accepted_subtree_keys(accepted, ["a","b"], ["a","actual_alias"]) == {}
