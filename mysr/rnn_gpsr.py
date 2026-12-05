"""PyTorch expression generator for MySRCore RNN-GPSR population seeding.

The neural policy stays on the Python side so MySRCore remains a pure Julia
package. MySRCore owns the expression grammar, constraints, real loss, and GP
evolution; this module learns an autoregressive distribution over backend token
sequences and returns syntax-complete proposals.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from time import process_time
from typing import Any, Literal

import numpy as np

FormulaType = Literal["empirical", "semi_theoretical", "theoretical"]
_FORMULA_TYPES = {"empirical", "semi_theoretical", "theoretical"}
_SAMPLING_BATCH_SIZE = 256
_SAMPLING_STALL_LIMIT = 3


def _normalize_formula_type(value: Any) -> FormulaType:
    """Validate the dimensional policy carried by the RNN-GPSR callback."""

    normalized = str(value).strip().lower().lstrip(":")
    if normalized not in _FORMULA_TYPES:
        raise ValueError(
            "RNN-GPSR formula_type must be one of "
            "'empirical', 'semi_theoretical', or 'theoretical'"
        )
    return normalized  # type: ignore[return-value]


@dataclass(frozen=True)
class TorchRNNConfig:
    """Training configuration for the recurrent expression policy."""

    cell: str = "lstm"
    hidden_size: int = 32
    embedding_size: int = 16
    num_layers: int = 1
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    epochs: int = 64
    validation_fraction: float = 0.2
    min_validation_spearman: float = 0.05
    top_fraction: float = 0.2
    patience: int = 12
    entropy_weight: float = 0.005
    rank_loss_weight: float = 0.35
    elite_supervision_weight: float = 0.15
    diversity_weight: float = 0.02
    length_penalty: float = 0.0
    sampling_temperature: float = 1.0
    sampling_top_k: int = 0
    sampling_top_p: float = 1.0
    replay_fraction: float = 0.25

    def __post_init__(self) -> None:
        """Reject configurations that would produce invalid/empty training runs."""

        if self.cell not in {"lstm", "gru"}:
            raise ValueError("RNN-GPSR cell must be 'lstm' or 'gru'")
        for name in ("hidden_size", "embedding_size", "num_layers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"RNN-GPSR {name} must be positive")
        for name in ("epochs", "patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"RNN-GPSR {name} must be positive")
        if self.learning_rate <= 0 or not np.isfinite(self.learning_rate):
            raise ValueError("RNN-GPSR learning_rate must be finite and positive")
        if self.weight_decay < 0 or not np.isfinite(self.weight_decay):
            raise ValueError("RNN-GPSR weight_decay must be finite and non-negative")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("RNN-GPSR validation_fraction must be in (0, 1)")
        if not 0 < self.top_fraction <= 1:
            raise ValueError("RNN-GPSR top_fraction must be in (0, 1]")
        if not -1 <= self.min_validation_spearman <= 1:
            raise ValueError("RNN-GPSR min_validation_spearman must be in [-1, 1]")
        for name in (
            "entropy_weight",
            "rank_loss_weight",
            "elite_supervision_weight",
            "diversity_weight",
            "length_penalty",
            "sampling_temperature",
            "sampling_top_p",
            "replay_fraction",
        ):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"RNN-GPSR {name} must be finite")
        for name in (
            "entropy_weight",
            "rank_loss_weight",
            "elite_supervision_weight",
            "diversity_weight",
            "length_penalty",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"RNN-GPSR {name} must be non-negative")
        if not 0 < self.sampling_temperature or not np.isfinite(self.sampling_temperature):
            raise ValueError("RNN-GPSR sampling_temperature must be finite and positive")
        if not 0 < self.sampling_top_p <= 1:
            raise ValueError("RNN-GPSR sampling_top_p must be in (0, 1]")
        if not 0 <= self.replay_fraction <= 1:
            raise ValueError("RNN-GPSR replay_fraction must be in [0, 1]")
        if not isinstance(self.sampling_top_k, int) or self.sampling_top_k < 0:
            raise ValueError("RNN-GPSR sampling_top_k must be a non-negative integer")


def ensure_torch_available() -> Any:
    """Import PyTorch lazily and provide an actionable optional-dependency error."""

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the active environment
        raise ImportError(
            "RNN-GPSR seeding requires PyTorch. Install the optional dependency "
            "with `python -m pip install 'mysr[rnn]'`, then retry."
        ) from exc
    return torch


def _as_sequences(values: Iterable[Iterable[Any]]) -> list[list[int]]:
    sequences = [[int(token) for token in sequence] for sequence in values]
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError("RNN-GPSR token sequences must be non-empty")
    if any(token <= 0 for sequence in sequences for token in sequence):
        raise ValueError("RNN-GPSR tokens must be positive; zero is reserved for padding")
    return sequences


def _validate_sequences(
    sequences: Sequence[Sequence[int]], arities: Sequence[int], max_length: int
) -> None:
    """Validate prefix-encoded trees before constructing teacher-forced batches."""

    for sequence in sequences:
        if len(sequence) > max_length:
            raise ValueError("RNN-GPSR max_length must cover every training expression")
        dangling = 1
        for position, token in enumerate(sequence):
            if token < 1 or token > len(arities):
                raise ValueError("RNN-GPSR training data contains an unknown token")
            dangling += int(arities[token - 1]) - 1
            if dangling <= 0 and position != len(sequence) - 1:
                raise ValueError("RNN-GPSR training sequences must be valid prefix trees")
        # Training corpora may intentionally contain truncated prefixes (the
        # backend can complete them during proposal seeding); only reject a
        # sequence that closes before its final token.


def _rank_targets(costs: np.ndarray) -> np.ndarray:
    """Map lower costs to tied-aware targets in ``[-1, 1]``.

    Structural bootstrap corpora frequently contain equal-complexity examples.
    A stable index-based ranking would manufacture a false preference among
    ties and inject noise into the RNN feedback loop, so equal finite costs
    (and all non-finite costs) receive the same target.
    """

    values = np.asarray(costs, dtype=np.float64)
    normalized = np.where(np.isfinite(values), values, np.inf)
    order = np.argsort(normalized, kind="stable")
    targets = np.empty(len(values), dtype=np.float32)
    if len(values) == 1:
        targets[0] = 1.0
        return targets
    groups: list[np.ndarray] = []
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and normalized[order[end]] == normalized[order[start]]:
            end += 1
        groups.append(order[start:end])
        start = end
    levels = (
        np.zeros(1, dtype=np.float32)
        if len(groups) == 1
        else np.linspace(1.0, -1.0, len(groups), dtype=np.float32)
    )
    for level, group in zip(levels, groups):
        targets[group] = level
    return targets


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return deterministic average ranks, including ties."""

    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def _spearman(predictions: np.ndarray, targets: np.ndarray) -> float:
    pred_ranks = _average_ranks(np.asarray(predictions, dtype=np.float64))
    target_ranks = _average_ranks(np.asarray(targets, dtype=np.float64))
    pred_ranks -= pred_ranks.mean()
    target_ranks -= target_ranks.mean()
    denominator = float(
        np.sqrt(np.dot(pred_ranks, pred_ranks) * np.dot(target_ranks, target_ranks))
    )
    if denominator == 0.0:
        return float("nan")
    return float(np.dot(pred_ranks, target_ranks) / denominator)


def _validation_indices(targets: np.ndarray, fraction: float) -> np.ndarray:
    """Select a deterministic validation set spread across the quality ranks."""

    count = min(max(4, round(len(targets) * fraction)), len(targets) - 4)
    order = np.argsort(targets, kind="stable")
    positions = np.linspace(0, len(targets) - 1, count, dtype=int)
    return np.unique(order[positions])


def _language_batch(
    torch: Any,
    sequences: Sequence[Sequence[int]],
    bos_token: int,
    device: Any,
):
    max_length = max(len(sequence) for sequence in sequences)
    inputs = torch.zeros((len(sequences), max_length), dtype=torch.long, device=device)
    targets = torch.zeros_like(inputs)
    mask = torch.zeros((len(sequences), max_length), dtype=torch.bool, device=device)
    for index, sequence in enumerate(sequences):
        length = len(sequence)
        inputs[index, 0] = bos_token
        if length > 1:
            inputs[index, 1:length] = torch.as_tensor(
                sequence[:-1], dtype=torch.long, device=device
            )
        targets[index, :length] = torch.as_tensor(
            sequence, dtype=torch.long, device=device
        )
        mask[index, :length] = True
    return inputs, targets, mask


def _grammar_token_mask(
    torch: Any,
    sequences: Sequence[Sequence[int]],
    arities: Sequence[int],
    max_length: int,
    device: Any,
    mask_length: int | None = None,
):
    """Build per-prefix legality masks for teacher-forced RNN training.

    Sampling already applies the prefix grammar mask. Applying the same mask to
    the training logits prevents the policy from spending probability mass on
    tokens that could never complete a tree, which is especially important when
    the vocabulary contains many unary/binary operators.
    """

    # ``max_length`` is the configured completion ceiling.  The returned
    # tensor must instead use the batch's actual time dimension so it can be
    # applied to teacher-forced logits when the longest training sequence is
    # shorter than that ceiling.
    output_length = max_length if mask_length is None else int(mask_length)
    if output_length < 1 or output_length > max_length:
        raise ValueError("RNN-GPSR mask_length must be in [1, max_length]")
    vocabulary_size = len(arities)
    masks = torch.ones(
        (len(sequences), output_length, vocabulary_size),
        dtype=torch.bool,
        device=device,
    )
    for row, sequence in enumerate(sequences):
        dangling = 1
        for position, token in enumerate(sequence):
            remaining = max_length - position - 1
            valid = [
                0 <= dangling - 1 + arity <= remaining for arity in arities
            ]
            masks[row, position] = torch.as_tensor(
                valid, dtype=torch.bool, device=device
            )
            dangling += int(arities[token - 1]) - 1
    return masks


def _formula_type_bos_token(
    vocabulary_size: int, formula_type: FormulaType
) -> int:
    # A distinct BOS token makes formula_type part of the recurrent policy's
    # actual input, rather than diagnostics-only metadata. The backend remains
    # the hard dimensional authority after decoding.
    offsets = {"empirical": 1, "semi_theoretical": 2, "theoretical": 3}
    return vocabulary_size + offsets[formula_type]


def _make_policy(
    torch: Any,
    vocabulary_size: int,
    config: TorchRNNConfig,
    formula_type: FormulaType,
):
    nn = torch.nn
    bos_token = _formula_type_bos_token(vocabulary_size, formula_type)

    class ExpressionPolicyRNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(
                vocabulary_size + 4,
                config.embedding_size,
                padding_idx=0,
            )
            recurrent_type = nn.LSTM if config.cell == "lstm" else nn.GRU
            self.recurrent = recurrent_type(
                config.embedding_size,
                config.hidden_size,
                num_layers=config.num_layers,
                batch_first=True,
            )
            self.output_layer = nn.Linear(config.hidden_size, vocabulary_size)

        def forward(self, inputs):
            recurrent_output, _ = self.recurrent(self.embedding(inputs))
            return self.output_layer(recurrent_output)

        def step(self, token, hidden):
            recurrent_output, hidden = self.recurrent(self.embedding(token), hidden)
            return self.output_layer(recurrent_output[:, -1, :]), hidden

    return ExpressionPolicyRNN(), bos_token


def _sequence_log_probabilities(
    torch: Any,
    logits,
    targets,
    mask,
    *,
    normalize_by_length: bool = True,
    valid_token_mask: Any = None,
):
    if valid_token_mask is not None:
        logits = logits.masked_fill(~valid_token_mask, -torch.inf)
    token_losses = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        (targets.reshape(-1) - 1).clamp_min(0),
        reduction="none",
    ).reshape_as(targets)
    token_losses = torch.where(mask, token_losses, 0.0)
    sequence_log_probabilities = -token_losses.sum(dim=1)
    if normalize_by_length:
        sequence_log_probabilities = (
            sequence_log_probabilities / mask.sum(dim=1).clamp_min(1)
        )
    return sequence_log_probabilities


def _policy_loss(
    torch: Any,
    logits,
    targets,
    mask,
    quality_targets,
    top_fraction: float,
    entropy_weight: float,
    rank_loss_weight: float = 0.35,
    diversity_weight: float = 0.02,
    length_penalty: float = 0.0,
    elite_supervision_weight: float = 0.15,
    valid_token_mask: Any = None,
):
    sequence_log_probabilities = _sequence_log_probabilities(
        torch,
        logits,
        targets,
        mask,
        normalize_by_length=False,
        valid_token_mask=valid_token_mask,
    )
    lengths = mask.sum(dim=1).to(sequence_log_probabilities.dtype)
    normalized_lengths = lengths / lengths.new_tensor(max(1, mask.shape[1]))
    effective_quality = quality_targets - length_penalty * normalized_lengths
    threshold = torch.quantile(effective_quality, 1.0 - top_fraction)
    elite_mask = effective_quality >= threshold
    advantages = (effective_quality - threshold).clamp_min(0.0)
    elite_advantages = advantages[elite_mask]
    risk_seeking_loss = -(
        sequence_log_probabilities[elite_mask] * elite_advantages.detach()
    ).sum() / elite_advantages.sum().clamp_min(1.0e-6)

    # Pairwise ranking uses all non-tied training examples.  This is more
    # informative than throwing away the lower-cost tail and stabilizes the
    # policy when a feedback round contains only a few elites.
    quality_delta = effective_quality[:, None] - effective_quality[None, :]
    score_delta = sequence_log_probabilities[:, None] - sequence_log_probabilities[None, :]
    pair_mask = torch.triu(torch.ones_like(quality_delta, dtype=torch.bool), diagonal=1)
    pair_mask &= quality_delta.abs() > 1.0e-6
    pair_sign = torch.sign(quality_delta[pair_mask])
    pair_weight = quality_delta[pair_mask].abs().detach()
    pairwise_loss = torch.nn.functional.softplus(-pair_sign * score_delta[pair_mask])
    pairwise_loss = (pairwise_loss * pair_weight).sum() / pair_weight.sum().clamp_min(1.0e-6)

    # Priority-queue-style supervised pressure on the best expressions.  The
    # risk-seeking term learns a quality-weighted score, while this normalized
    # likelihood term directly increases the probability of elite trajectories.
    # It remains finite when all examples tie (then every example is an elite).
    normalized_log_probabilities = _sequence_log_probabilities(
        torch,
        logits,
        targets,
        mask,
        valid_token_mask=valid_token_mask,
    )
    elite_supervision_loss = -normalized_log_probabilities[elite_mask].mean()

    probabilities = torch.softmax(logits, dim=-1)
    log_probabilities = torch.log_softmax(logits, dim=-1)
    token_entropy = -(probabilities * log_probabilities).sum(dim=-1)
    entropy = token_entropy[mask].mean()
    marginal = probabilities[mask].mean(dim=0)
    marginal_entropy = -(marginal * torch.log(marginal.clamp_min(1.0e-8))).sum()
    return (
        risk_seeking_loss
        + rank_loss_weight * pairwise_loss
        + elite_supervision_weight * elite_supervision_loss
        - entropy_weight * entropy
        - diversity_weight * marginal_entropy
    )


def _sample_expression(
    torch: Any,
    model: Any,
    bos_token: int,
    arities: Sequence[int],
    max_length: int,
    generator: Any,
) -> list[int] | None:
    device = next(model.parameters()).device
    previous_token = torch.as_tensor([[bos_token]], dtype=torch.long, device=device)
    hidden = None
    dangling = 1
    sequence: list[int] = []
    for position in range(max_length):
        logits, hidden = model.step(previous_token, hidden)
        remaining = max_length - position - 1
        valid = []
        for arity in arities:
            next_dangling = dangling - 1 + arity
            valid.append(0 <= next_dangling <= remaining)
        valid_mask = torch.as_tensor(valid, dtype=torch.bool, device=device)
        if not bool(valid_mask.any()):
            return None
        constrained_logits = logits[0].masked_fill(~valid_mask, -torch.inf)
        probabilities = torch.softmax(constrained_logits, dim=-1)
        token = int(torch.multinomial(probabilities, 1, generator=generator).item()) + 1
        sequence.append(token)
        dangling += int(arities[token - 1]) - 1
        if dangling == 0:
            return sequence
        previous_token = torch.as_tensor([[token]], dtype=torch.long, device=device)
    return None


def _sample_expression_batch(
    torch: Any,
    model: Any,
    bos_token: int,
    arities: Sequence[int],
    max_length: int,
    generator: Any,
    batch_size: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    *,
    allowed_token_mask: Sequence[bool] | None = None,
) -> list[list[int] | None]:
    """Sample several expressions in parallel with one recurrent pass per step.

    The previous sampler called the recurrent module once for every proposal.
    Keeping the unfinished expressions in a batch removes that Python↔PyTorch
    call overhead while preserving the same grammar feasibility mask.
    """

    if batch_size < 1:
        return []
    device = next(model.parameters()).device
    arity_tensor = torch.as_tensor(arities, dtype=torch.long, device=device)
    previous_token = torch.full(
        (batch_size, 1), bos_token, dtype=torch.long, device=device
    )
    hidden = None
    dangling = torch.ones(batch_size, dtype=torch.long, device=device)
    active = torch.ones(batch_size, dtype=torch.bool, device=device)
    sequences: list[list[int]] = [[] for _ in range(batch_size)]

    for position in range(max_length):
        logits, hidden = model.step(previous_token, hidden)
        remaining = max_length - position - 1
        next_dangling = dangling[:, None] - 1 + arity_tensor[None, :]
        valid_mask = (next_dangling >= 0) & (next_dangling <= remaining)
        if allowed_token_mask is not None:
            valid_mask &= torch.as_tensor(
                allowed_token_mask, dtype=torch.bool, device=device
            )[None, :]
            if not bool(torch.isfinite(logits[active]).all()):
                return [None] * batch_size
        active_before = active.clone()
        no_valid = active_before & ~valid_mask.any(dim=1)
        active[no_valid] = False

        # Inactive rows still participate in the batched recurrent pass. Give
        # them a harmless deterministic choice so multinomial receives a valid
        # probability row; their sampled token is ignored below.
        inactive = ~active
        if bool(inactive.any()):
            valid_mask[inactive] = False
            valid_mask[inactive, 0] = True

        constrained_logits = logits.masked_fill(~valid_mask, -torch.inf)
        if temperature != 1.0:
            constrained_logits = constrained_logits / temperature
        if top_k > 0 and top_k < constrained_logits.shape[1]:
            kth = (
                torch.topk(constrained_logits, top_k, dim=1).values[:, -1].unsqueeze(1)
            )
            constrained_logits = constrained_logits.masked_fill(
                constrained_logits < kth, -torch.inf
            )
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(
                constrained_logits, descending=True, dim=1
            )
            sorted_probabilities = torch.softmax(sorted_logits, dim=1)
            cumulative = torch.cumsum(sorted_probabilities, dim=1)
            remove = cumulative - sorted_probabilities > top_p
            remove[:, 0] = False
            remove_mask = torch.zeros_like(remove).scatter(1, sorted_indices, remove)
            constrained_logits = constrained_logits.masked_fill(remove_mask, -torch.inf)
        probabilities = torch.softmax(constrained_logits, dim=-1)
        sampled = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
        valid_active = active_before & ~no_valid
        if bool(valid_active.any()):
            active_indices = torch.nonzero(valid_active, as_tuple=False).flatten()
            for row in active_indices.tolist():
                token = int(sampled[row].item()) + 1
                sequences[row].append(token)
            dangling[valid_active] += arity_tensor[sampled[valid_active]] - 1
            active[dangling == 0] = False

        previous_token = (sampled + 1).unsqueeze(1)
        if not bool(active.any()):
            break

    return [
        sequence if not active[index] and dangling[index] == 0 else None
        for index, sequence in enumerate(sequences)
    ]


def _rank_replay_indices(
    costs: np.ndarray | Sequence[float],
    sequences: Sequence[Sequence[int]],
) -> list[int]:
    """Order training expressions by quality with a length-diversity bias."""

    cost_array = np.asarray(costs, dtype=float)
    sequence_lengths = np.fromiter((len(sequence) for sequence in sequences), dtype=float)
    if cost_array.size == 0:
        return []
    finite_cost = np.isfinite(cost_array)
    if sequence_lengths.size == 0:
        sequence_lengths = np.array([], dtype=float)
    median_length = float(np.median(sequence_lengths)) if sequence_lengths.size else 0.0
    return sorted(
        range(len(cost_array)),
        key=lambda index: (
            0 if finite_cost[index] else 1,
            float(cost_array[index]) if finite_cost[index] else float("inf"),
            abs(sequence_lengths[index] - median_length),
            sequence_lengths[index],
            index,
        ),
    )


def _profile_training_corpus(sequences, costs, arities, max_length, allowed):
    """One complete, legal row per structure, labeled by its best finite cost.

    Constants are collapsed by the backend token vocabulary. The target is the
    best observed numeric instance, not an estimate of constants by the policy.
    """

    best: dict[tuple[int, ...], float] = {}
    invalid_count = 0
    finite_count = 0
    for sequence, cost in zip(sequences, costs):
        dangling = 1
        valid = bool(sequence) and len(sequence) <= max_length
        for token in sequence:
            if not valid or not 1 <= token <= len(arities) or not allowed[token - 1]:
                valid = False
                break
            if dangling == 0:
                valid = False
                break
            dangling += arities[token - 1] - 1
        if not valid or dangling != 0:
            invalid_count += 1
            continue
        if not np.isfinite(cost):
            continue
        finite_count += 1
        key = tuple(sequence)
        if key not in best or cost < best[key]:
            best[key] = float(cost)
    return (
        [list(key) for key in best],
        np.asarray(list(best.values()), dtype=np.float64),
        {
            "raw_training_count": len(sequences),
            "unique_structure_count": len(set(map(tuple, sequences))),
            "finite_training_count": finite_count,
            "finite_unique_structure_count": len(best),
            "invalid_training_count": invalid_count,
        },
    )


def _profile_policy_loss(
    torch, logits, targets, mask, quality_targets, config, valid_token_mask
):
    """Use the legal distribution for every objective, excluding padding.

    Keep the legacy positional loss contract and its behavior untouched. The
    masked logarithm is replaced before multiplication so zero probabilities
    never multiply negative infinity, including in the backward pass.
    """

    objective = _policy_loss(
        torch,
        logits,
        targets,
        mask,
        quality_targets,
        config.top_fraction,
        0.0,
        rank_loss_weight=config.rank_loss_weight,
        diversity_weight=0.0,
        length_penalty=config.length_penalty,
        elite_supervision_weight=config.elite_supervision_weight,
        valid_token_mask=valid_token_mask,
    )
    legal_logits = logits.masked_fill(~valid_token_mask, -torch.inf)
    probabilities = torch.softmax(legal_logits, dim=-1)
    log_probabilities = torch.log_softmax(legal_logits, dim=-1)
    safe_log_probabilities = torch.where(valid_token_mask, log_probabilities, 0.0)
    entropy = -(probabilities * safe_log_probabilities).sum(dim=-1)[mask].mean()
    marginal = probabilities[mask].mean(dim=0)
    marginal_entropy = -(marginal * torch.log(marginal.clamp_min(1.0e-8))).sum()
    return (
        objective
        - config.entropy_weight * entropy
        - config.diversity_weight * marginal_entropy
    )


class TorchRNNGenerator:
    """Train an LSTM/GRU policy and generate grammar-complete expressions.

    The policy uses a risk-seeking autoregressive objective over the best-cost
    quantile of its current training set, adapted from Deep Symbolic
    Optimization. The first round may use a grammar/dimension-aware structural
    bootstrap corpus; later rounds use real costs from MySRCore lightweight GPSR
    elites. MySRCore separately remains responsible for dimensional acceptance,
    candidate evaluation, and GP evolution.

    formula_type is part of the callback contract and selects a distinct policy
    input token. The RNN is a proposal distribution, not the dimensional
    authority: for semi_theoretical and theoretical the backend supplies an
    independently generated corpus that passed the corresponding dimensional
    gate and rejects every generated tree again before GPSR. This keeps the
    neural policy useful without weakening the backend guarantee.
    """

    def __init__(self, config: TorchRNNConfig):
        self.config = config
        self.diagnostics_: list[dict[str, Any]] = []

    def _validate_config(self) -> None:
        config = self.config
        if (
            config.rank_loss_weight < 0
            or config.elite_supervision_weight < 0
            or config.diversity_weight < 0
        ):
            raise ValueError("RNN-GPSR auxiliary loss weights must be non-negative")
        if config.length_penalty < 0:
            raise ValueError("RNN-GPSR length_penalty must be non-negative")
        if config.sampling_temperature <= 0:
            raise ValueError("RNN-GPSR sampling_temperature must be positive")
        if config.sampling_top_k < 0:
            raise ValueError("RNN-GPSR sampling_top_k must be non-negative")
        if not 0 < config.sampling_top_p <= 1:
            raise ValueError("RNN-GPSR sampling_top_p must be in (0, 1]")
        if not 0 <= config.replay_fraction <= 1:
            raise ValueError("RNN-GPSR replay_fraction must be in [0, 1]")

    def __call__(
        self,
        training_sequences: Iterable[Iterable[Any]],
        training_costs: Iterable[Any],
        token_arities: Iterable[Any],
        proposal_count: Any,
        max_length: Any,
        seed: Any,
        formula_type: Any = "empirical",
        feedback_round: Any = 1,
        training_source: Any = "bootstrap_structural",
        backend_costs_used: Any = False,
        context: Any = None,
    ) -> list[list[int]]:
        if (
            context is not None
            and str(context.get("strategy", "legacy")).lstrip(":") == "profile_diverse"
        ):
            return self._call_profile(
                training_sequences,
                training_costs,
                token_arities,
                proposal_count,
                max_length,
                seed,
                formula_type,
                feedback_round,
                training_source,
                backend_costs_used,
                context,
            )
        torch = ensure_torch_available()
        self._validate_config()
        formula_type_value = _normalize_formula_type(formula_type)
        sequences = _as_sequences(training_sequences)
        costs = np.asarray([float(cost) for cost in training_costs], dtype=np.float64)
        arities = [int(arity) for arity in token_arities]
        requested_count = int(proposal_count)
        maximum_length = int(max_length)
        if requested_count <= 0:
            raise ValueError("RNN-GPSR proposal_count must be positive")
        if maximum_length <= 0:
            raise ValueError("RNN-GPSR max_length must be positive")
        if len(sequences) != len(costs):
            raise ValueError("RNN-GPSR training sequences and costs have different lengths")
        if len(sequences) < 8:
            raise ValueError("PyTorch RNN-GPSR requires at least eight training expressions")
        if not arities or any(arity < 0 for arity in arities):
            raise ValueError("RNN-GPSR token arities must be non-negative")
        _validate_sequences(sequences, arities, maximum_length)

        seed_value = int(seed) % (2**31 - 1)
        quality_targets = _rank_targets(costs)
        validation_indices = _validation_indices(
            quality_targets, self.config.validation_fraction
        )
        validation_mask = np.zeros(len(quality_targets), dtype=bool)
        validation_mask[validation_indices] = True
        training_indices = np.flatnonzero(~validation_mask)

        device = torch.device("cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_value)
            model, bos_token = _make_policy(
                torch, len(arities), self.config, formula_type_value
            )
            model = model.to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
            inputs, targets, sequence_mask = _language_batch(
                torch, sequences, bos_token, device
            )
            grammar_mask = _grammar_token_mask(
                torch,
                sequences,
                arities,
                maximum_length,
                device,
                mask_length=inputs.shape[1],
            )
            quality_tensor = torch.as_tensor(
                quality_targets, dtype=torch.float32, device=device
            )
            train_index_tensor = torch.as_tensor(
                training_indices, dtype=torch.long, device=device
            )
            validation_index_tensor = torch.as_tensor(
                validation_indices, dtype=torch.long, device=device
            )

            best_state = None
            best_spearman = -np.inf
            best_epoch = 0
            epochs_without_improvement = 0
            for epoch in range(self.config.epochs):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs[train_index_tensor])
                loss = _policy_loss(
                    torch,
                    logits,
                    targets[train_index_tensor],
                    sequence_mask[train_index_tensor],
                    quality_tensor[train_index_tensor],
                    self.config.top_fraction,
                    self.config.entropy_weight,
                    rank_loss_weight=self.config.rank_loss_weight,
                    diversity_weight=self.config.diversity_weight,
                    length_penalty=self.config.length_penalty,
                    elite_supervision_weight=self.config.elite_supervision_weight,
                    valid_token_mask=grammar_mask[train_index_tensor],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    validation_logits = model(inputs[validation_index_tensor])
                    validation_scores = _sequence_log_probabilities(
                        torch,
                        validation_logits,
                        targets[validation_index_tensor],
                        sequence_mask[validation_index_tensor],
                        valid_token_mask=grammar_mask[validation_index_tensor],
                    ).cpu().numpy()
                validation_spearman = _spearman(
                    validation_scores, quality_targets[validation_indices]
                )
                comparison_value = (
                    validation_spearman
                    if np.isfinite(validation_spearman)
                    else -np.inf
                )
                if comparison_value > best_spearman + 1.0e-8:
                    best_spearman = comparison_value
                    best_epoch = epoch + 1
                    best_state = {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if epochs_without_improvement >= self.config.patience:
                    break

            if best_state is None:
                # Keep a deterministic non-empty fallback policy even when
                # validation quality is too noisy to establish a strict best.
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }

            accepted = bool(
                best_state is not None
                and np.isfinite(best_spearman)
                and best_spearman >= self.config.min_validation_spearman
            )
            diagnostics = {
                **asdict(self.config),
                "formula_type": formula_type_value,
                "dimension_policy": {
                    "empirical": "ignore",
                    "semi_theoretical": "compatible",
                    "theoretical": "strict",
                }[formula_type_value],
                "seed": seed_value,
                "training_count": len(sequences),
                "training_source": str(training_source),
                "feedback_round": int(feedback_round),
                "backend_costs_used": bool(backend_costs_used),
                "proposal_count": requested_count,
                "validation_count": len(validation_indices),
                "best_epoch": best_epoch,
                "validation_spearman": float(best_spearman),
                "accepted": accepted,
                "generated_count": 0,
            }
            self.diagnostics_.append(diagnostics)

            if not accepted:
                # Keep search moving even when the validation score is weak.
                # Fallback to high-ranked training expressions instead of
                # dropping the RNN seeding channel entirely.
                fallback_generated: list[list[int]] = []
                fallback_seen: set[tuple[int, ...]] = set()
                for index in _rank_replay_indices(costs, sequences):
                    if len(fallback_generated) >= requested_count:
                        break
                    candidate = list(sequences[index])
                    key = tuple(candidate)
                    if key in fallback_seen:
                        continue
                    fallback_seen.add(key)
                    fallback_generated.append(candidate)
                diagnostics["fallback_generated_count"] = len(fallback_generated)
                diagnostics["generated_count"] = len(fallback_generated)
                diagnostics["sampling_attempts"] = 0
                return fallback_generated

            model.load_state_dict(best_state)
            model.eval()
            torch_generator = torch.Generator(device=device)
            torch_generator.manual_seed(seed_value + 1)
            generated: list[list[int]] = []
            seen: set[tuple[int, ...]] = set()
            max_attempts = max(20, 12 * requested_count)
            attempts = 0
            stalled_batches = 0
            with torch.inference_mode():
                while attempts < max_attempts and len(generated) < requested_count:
                    batch_size = min(_SAMPLING_BATCH_SIZE, max_attempts - attempts)
                    generated_before = len(generated)
                    sequences_batch = _sample_expression_batch(
                        torch,
                        model,
                        bos_token,
                        arities,
                        maximum_length,
                        torch_generator,
                        batch_size,
                        self.config.sampling_temperature,
                        self.config.sampling_top_k,
                        self.config.sampling_top_p,
                    )
                    attempts += batch_size
                    for sequence in sequences_batch:
                        if sequence is None:
                            continue
                        key = tuple(sequence)
                        if key in seen:
                            continue
                        seen.add(key)
                        generated.append(sequence)
                        if len(generated) >= requested_count:
                            break
                    stalled_batches = (
                        stalled_batches + 1
                        if len(generated) == generated_before
                        else 0
                    )
                    if stalled_batches >= _SAMPLING_STALL_LIMIT:
                        break
            sampled_count = len(generated)
            replay_count = min(
                requested_count,
                round(requested_count * self.config.replay_fraction),
            )
            if replay_count:
                replay_indices = _rank_replay_indices(costs, sequences)
                replayed: list[list[int]] = []
                replay_keys: set[tuple[int, ...]] = set()
                for index in replay_indices:
                    sequence = sequences[index]
                    key = tuple(sequence)
                    if key in replay_keys:
                        continue
                    replay_keys.add(key)
                    replayed.append(list(sequence))
                    if len(replayed) >= replay_count:
                        break
                generated = replayed + [
                    sequence
                    for sequence in generated
                    if tuple(sequence) not in replay_keys
                ]
                generated = generated[:requested_count]
                # The replay prefix is now part of the returned population.  Mark
                # it as seen before fallback filling, otherwise a replayed elite
                # can be appended a second time when sampling under-fills.
                seen.update(replay_keys)
            if len(generated) < requested_count:
                for index in _rank_replay_indices(costs, sequences):
                    if len(generated) >= requested_count:
                        break
                    sequence = list(sequences[index])
                    key = tuple(sequence)
                    if key in seen:
                        continue
                    seen.add(key)
                    generated.append(sequence)
            actual_replay_count = min(len(generated), replay_count)
            diagnostics["sampled_count"] = sampled_count
            diagnostics["replay_count"] = actual_replay_count
            diagnostics["fallback_generated_count"] = 0
            diagnostics["generated_count"] = len(generated)
            diagnostics["sampling_attempts"] = attempts
            return generated

    def _call_profile(
        self,
        training_sequences,
        training_costs,
        token_arities,
        proposal_count,
        max_length,
        seed,
        formula_type,
        feedback_round,
        training_source,
        backend_costs_used,
        context,
    ) -> list[list[int]]:
        """Isolated profile strategy; no policy or optimizer persists across calls."""

        started = process_time()
        self._validate_config()
        if context.get("version") != 1:
            raise ValueError("Unsupported RNN-GPSR callback context version")
        formula_type_value = _normalize_formula_type(formula_type)
        raw_sequences = [[int(token) for token in row] for row in training_sequences]
        raw_costs = np.asarray(
            [float(cost) for cost in training_costs], dtype=np.float64
        )
        arities = [int(arity) for arity in token_arities]
        requested_count, maximum_length = int(proposal_count), int(max_length)
        if requested_count <= 0 or maximum_length <= 0:
            raise ValueError("RNN-GPSR proposal_count and max_length must be positive")
        if len(raw_sequences) != len(raw_costs):
            raise ValueError(
                "RNN-GPSR training sequences and costs have different lengths"
            )
        if not arities or any(arity < 0 for arity in arities):
            raise ValueError("RNN-GPSR token arities must be non-negative")
        allowed = [
            bool(value)
            for value in context.get("allowed_token_mask", [True] * len(arities))
        ]
        if len(allowed) != len(arities):
            raise ValueError("RNN-GPSR allowed_token_mask must match the vocabulary")
        sequences, costs, corpus_diagnostics = _profile_training_corpus(
            raw_sequences, raw_costs, arities, maximum_length, allowed
        )
        seed_value = int(seed) % (2**31 - 1)
        diagnostics = {
            **asdict(self.config),
            **corpus_diagnostics,
            "stage": "neural_training",
            "context_version": 1,
            "strategy": "profile_diverse",
            "output": int(context.get("output", 1)),
            "profile": str(context.get("profile", "default")),
            "formula_type": formula_type_value,
            "dimension_policy": {
                "empirical": "ignore",
                "semi_theoretical": "compatible",
                "theoretical": "strict",
            }[formula_type_value],
            "seed": seed_value,
            "training_count": len(sequences),
            "training_source": str(training_source),
            "feedback_round": int(feedback_round),
            "backend_costs_used": bool(backend_costs_used),
            "proposal_count": requested_count,
            "validation_count": 0,
            "training_split_count": 0,
            "train_validation_structure_overlap": 0,
            "best_epoch": 0,
            "actual_epochs": 0,
            "token_epochs": 0,
            "training_token_epochs": 0,
            "validation_token_epochs": 0,
            "validation_spearman": float("nan"),
            "accepted": False,
            "generated_count": 0,
            "sampled_count": 0,
            "replay_count": 0,
            "structural_replay_count": 0,
            "neural_novel_count": 0,
            "sampling_attempts": 0,
            "fallback_generated_count": 0,
        }
        self.diagnostics_.append(diagnostics)

        def finish(generated, reason=None):
            known = set(map(tuple, sequences))
            diagnostics["generated_count"] = len(generated)
            diagnostics["structural_replay_count"] = sum(
                tuple(row) in known for row in generated
            )
            diagnostics["neural_novel_count"] = sum(
                tuple(row) not in known for row in generated
            )
            diagnostics["cpu_seconds"] = process_time() - started
            if reason is not None:
                diagnostics["fallback_reason"] = reason
                diagnostics["fallback_generated_count"] = len(generated)
            return generated

        replay_indices = _rank_replay_indices(costs, sequences)
        fallback = [
            list(sequences[index]) for index in replay_indices[:requested_count]
        ]
        if len(sequences) < 8:
            reason = (
                "no_finite_legal_structures"
                if not sequences
                else "insufficient_unique_structures"
            )
            return finish(fallback, reason)
        quality_targets = _rank_targets(costs)
        validation_indices = _validation_indices(
            quality_targets, self.config.validation_fraction
        )
        validation_mask = np.zeros(len(sequences), dtype=bool)
        validation_mask[validation_indices] = True
        training_indices = np.flatnonzero(~validation_mask)
        training_keys = {tuple(sequences[index]) for index in training_indices}
        validation_keys = {tuple(sequences[index]) for index in validation_indices}
        diagnostics["validation_count"] = len(validation_indices)
        diagnostics["training_split_count"] = len(training_indices)
        diagnostics["train_validation_structure_overlap"] = len(
            training_keys & validation_keys
        )
        if np.ptp(quality_targets) == 0:
            return finish(fallback, "all_costs_tied")
        if (
            len(validation_indices) < 2
            or np.ptp(quality_targets[validation_indices]) == 0
        ):
            return finish(fallback, "validation_quality_tied_or_insufficient")

        train_tokens = sum(len(sequences[index]) for index in training_indices)
        validation_tokens = sum(len(sequences[index]) for index in validation_indices)
        tokens_per_epoch = train_tokens + validation_tokens
        row_budget = context.get("max_training_rows")
        if row_budget is not None:
            row_budget = int(row_budget)
            if row_budget < 0:
                raise ValueError("RNN-GPSR max_training_rows must be non-negative")
            diagnostics["max_training_rows"] = row_budget
            if len(sequences) > row_budget:
                return finish(fallback, "training_row_budget_exceeded")
        budget = context.get("max_token_epochs")
        if budget is None:
            budget = (
                tokens_per_epoch if row_budget is None else row_budget * maximum_length
            ) * self.config.epochs
        budget = int(budget)
        if budget < 0:
            raise ValueError("RNN-GPSR max_token_epochs must be non-negative")
        diagnostics["max_token_epochs"] = budget
        if budget < tokens_per_epoch:
            return finish(fallback, "token_epoch_budget_exhausted")

        torch = ensure_torch_available()
        device = torch.device("cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_value)
            model, bos_token = _make_policy(
                torch, len(arities), self.config, formula_type_value
            )
            model = model.to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
            inputs, targets, sequence_mask = _language_batch(
                torch, sequences, bos_token, device
            )
            grammar_mask = _grammar_token_mask(
                torch,
                sequences,
                arities,
                maximum_length,
                device,
                mask_length=inputs.shape[1],
            )
            grammar_mask &= torch.as_tensor(allowed, dtype=torch.bool, device=device)[
                None, None, :
            ]
            quality_tensor = torch.as_tensor(
                quality_targets, dtype=torch.float32, device=device
            )
            train_index = torch.as_tensor(
                training_indices, dtype=torch.long, device=device
            )
            validation_index = torch.as_tensor(
                validation_indices, dtype=torch.long, device=device
            )
            best_state, best_spearman, epochs_without_improvement = None, -np.inf, 0
            for epoch in range(min(self.config.epochs, budget // tokens_per_epoch)):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs[train_index])
                diagnostics["actual_epochs"] += 1
                diagnostics["training_token_epochs"] += train_tokens
                diagnostics["token_epochs"] += train_tokens
                loss = _profile_policy_loss(
                    torch,
                    logits,
                    targets[train_index],
                    sequence_mask[train_index],
                    quality_tensor[train_index],
                    self.config,
                    grammar_mask[train_index],
                )
                if not bool(torch.isfinite(loss)):
                    return finish(fallback, "nonfinite_training_loss")
                loss.backward()
                if any(
                    parameter.grad is not None
                    and not bool(torch.isfinite(parameter.grad).all())
                    for parameter in model.parameters()
                ):
                    return finish(fallback, "nonfinite_training_gradient")
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if any(
                    not bool(torch.isfinite(parameter).all())
                    for parameter in model.parameters()
                ):
                    return finish(fallback, "nonfinite_training_parameters")
                model.eval()
                with torch.no_grad():
                    validation_logits = model(inputs[validation_index])
                    diagnostics["validation_token_epochs"] += validation_tokens
                    diagnostics["token_epochs"] += validation_tokens
                    validation_scores = (
                        _sequence_log_probabilities(
                            torch,
                            validation_logits,
                            targets[validation_index],
                            sequence_mask[validation_index],
                            valid_token_mask=grammar_mask[validation_index],
                        )
                        .cpu()
                        .numpy()
                    )
                if not np.isfinite(validation_scores).all():
                    return finish(fallback, "nonfinite_validation_scores")
                spearman = _spearman(
                    validation_scores, quality_targets[validation_indices]
                )
                if np.isfinite(spearman) and spearman > best_spearman + 1.0e-8:
                    best_spearman = spearman
                    diagnostics["best_epoch"] = epoch + 1
                    best_state = {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if epochs_without_improvement >= self.config.patience:
                    break
            diagnostics["validation_spearman"] = (
                float(best_spearman) if np.isfinite(best_spearman) else float("nan")
            )
            diagnostics["accepted"] = bool(
                best_state is not None
                and best_spearman >= self.config.min_validation_spearman
            )
            if not diagnostics["accepted"]:
                return finish(fallback, "validation_rejected")
            model.load_state_dict(best_state)
            model.eval()
            torch_generator = torch.Generator(device=device)
            torch_generator.manual_seed(seed_value + 1)
            replay_count = min(
                requested_count, round(requested_count * self.config.replay_fraction)
            )
            generated = [
                list(sequences[index]) for index in replay_indices[:replay_count]
            ]
            diagnostics["replay_count"] = len(generated)
            seen = set(map(tuple, generated))
            attempts, stalled_batches = 0, 0
            max_attempts = max(20, 12 * requested_count)
            with torch.inference_mode():
                while attempts < max_attempts and len(generated) < requested_count:
                    batch_size = min(_SAMPLING_BATCH_SIZE, max_attempts - attempts)
                    previous_count = len(generated)
                    sampled = _sample_expression_batch(
                        torch,
                        model,
                        bos_token,
                        arities,
                        maximum_length,
                        torch_generator,
                        batch_size,
                        self.config.sampling_temperature,
                        self.config.sampling_top_k,
                        self.config.sampling_top_p,
                        allowed_token_mask=allowed,
                    )
                    attempts += batch_size
                    for row in sampled:
                        if row is None or tuple(row) in seen:
                            continue
                        seen.add(tuple(row))
                        generated.append(row)
                        diagnostics["sampled_count"] += 1
                        if len(generated) >= requested_count:
                            break
                    stalled_batches = (
                        stalled_batches + 1 if len(generated) == previous_count else 0
                    )
                    if stalled_batches >= _SAMPLING_STALL_LIMIT:
                        break
            diagnostics["sampling_attempts"] = attempts
            for index in replay_indices:
                if len(generated) >= requested_count:
                    break
                if tuple(sequences[index]) not in seen:
                    seen.add(tuple(sequences[index]))
                    generated.append(list(sequences[index]))
                    diagnostics["fallback_generated_count"] += 1
            return finish(generated)


def _accepted_subtree_keys(proposals, raw_names, search_names):
    """Encode transparent accepted feature trees in final input-column coordinates."""
    positions = {str(name): i for i, name in enumerate(search_names, 1)}
    def binary(op, left, right):
        if left is None or right is None:
            return None
        if op in ("add", "mul") and right < left:
            left, right = right, left
        return f"{op}({left},{right})"

    def variable(i):
        pos = positions.get(str(raw_names[i]))
        return f"v{pos}" if pos is not None else None

    def encode(n):
        op = n.operator
        if op == "variable":
            return variable(n.index)
        if op == "constant":
            return "c" + format(np.float64(n.value).view(np.uint64).item(), "064b")
        children = [encode(c) for c in n.children]
        if any(c is None for c in children):
            return None
        if op in ("add", "sub", "mul", "div"):
            return binary(op, *children)
        if op == "square":
            return binary("mul", children[0], children[0])
        if op in ("abs", "sin", "cos", "exp"):
            return f"{op}({children[0]})"
        return None

    keys = {}
    for proposal in proposals:
        if proposal.name not in positions:
            continue
        if proposal.node is not None:
            key = encode(proposal.node)
        elif proposal.operator in ("add", "sub", "mul", "div"):
            key = binary(proposal.operator, variable(proposal.left_index), variable(proposal.right_index))
        else:
            continue
        if key is not None:
            keys[positions[proposal.name]] = key
    return keys


def make_julia_rnn_generator(
    jl: Any, generator: TorchRNNGenerator, *, afe_enabled: bool = False, raw_columns=None
) -> Any:
    """Wrap the Python policy as a Julia function returning native token vectors."""

    adapter = jl.seval(
        """
        (py_generator, afe_enabled, raw_columns, afe_subtrees) -> begin
          adapter(::Val{:rnn_afe_enabled}) = afe_enabled
          adapter(::Val{:rnn_raw_columns}) = raw_columns
          adapter(::Val{:rnn_afe_subtrees}) = afe_subtrees
          function adapter(
            training_sequences,
            training_costs,
            token_arities,
            proposal_count,
            max_length,
            seed,
            formula_type,
            feedback_round,
            training_source,
            backend_costs_used,
            context=nothing,
        )
            python_context = if context === nothing
                nothing
            else
                PythonCall.pybuiltins.dict(;
                    version=Int(context.version),
                    strategy=string(context.strategy),
                    output=Int(context.output),
                    profile=string(context.profile),
                    allowed_token_mask=PythonCall.pylist(context.allowed_token_mask),
                    max_token_epochs=hasproperty(context, :max_token_epochs) ? Int(context.max_token_epochs) : nothing,
                    max_training_rows=hasproperty(context, :max_training_rows) ? Int(context.max_training_rows) : nothing,
                )
            end
            args = (
                training_sequences,
                training_costs,
                token_arities,
                proposal_count,
                max_length,
                seed,
                formula_type,
                feedback_round,
                training_source,
                backend_costs_used,
            )
            result = context === nothing ? py_generator(args...) : py_generator(args..., python_context)
            return PythonCall.pyconvert(Vector{Vector{Int}}, result)
          end
          function to_python(value)
            if value isa AbstractDict || value isa NamedTuple
                result = PythonCall.pybuiltins.dict()
                for (key, item) in pairs(value)
                    result[string(key)] = to_python(item)
                end
                return result
            elseif value isa AbstractVector || value isa Tuple
                return PythonCall.pylist([to_python(item) for item in value])
            else
                return value isa Symbol ? string(value) : value
            end
          end
          function adapter(::Val{:initialization_report}, reports)
            py_generator.initialization_report_ = to_python(reports)
            return nothing
          end
          adapter
        end
        """
    )
    return adapter(generator, afe_enabled, raw_columns, getattr(generator, "_afe_subtrees", None))
