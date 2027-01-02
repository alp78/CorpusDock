"""Qwen3 inference through MLX, Apple's array framework, on an Apple GPU.

Sentence Transformers stays the reference runtime and decides what a model is and how
its text is prepared. This module only computes the same hidden states faster: on an
M2 Pro it embeds two to three times as many passages a second, with a cosine of at least
0.9997 to the vectors of the reference. Without the optional ``mlx`` extra, or for any
other model or device, nothing here is used.
"""

from __future__ import annotations

from collections.abc import Sequence
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any


# Padding is wasted work, so a batch is a number of tokens and not of texts. More than
# this made nothing faster and took more memory.
TOKENS_PER_BATCH = 3500


def mlx_supports(model_path: Path, device: str) -> bool:
    """Return whether MLX is installed and can run this model on this device."""

    if sys.platform != "darwin" or not device.startswith("mps"):
        return False
    if any(importlib.util.find_spec(name) is None for name in ("mlx", "mlx_lm")):
        return False
    return _json_file(model_path / "config.json").get("model_type") == "qwen3"


def pools_last_token(model_path: Path) -> bool:
    """Return whether the embedding is the last token's state and nothing more."""

    modules = _json_file(model_path / "modules.json")
    kinds = [str(module.get("type", "")).rpartition(".")[2] for module in modules or ()]
    pooling = _json_file(model_path / "1_Pooling" / "config.json")
    return (
        kinds == ["Transformer", "Pooling", "Normalize"]
        and pooling.get("pooling_mode_lasttoken") is True
    )


class MLXQwen3Encoder:
    """The hidden state of the last token of each text, for a local Qwen3 model."""

    def __init__(self, model_path: Path) -> None:
        import mlx.core as mx
        from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model

        self._mx = mx
        weights: dict[str, Any] = {}
        for file in sorted(model_path.glob("*.safetensors")):
            weights.update(mx.load(str(file)))
        weights = {
            name.removeprefix("model."): value.astype(mx.float16)
            for name, value in weights.items()
        }
        self._output = weights.pop("lm_head.weight", weights["embed_tokens.weight"])
        self._model = Qwen3Model(
            ModelArgs.from_dict(_json_file(model_path / "config.json"))
        )
        self._model.load_weights(list(weights.items()))
        mx.eval(self._model.parameters(), self._output)

    def last_states(
        self, sequences: Sequence[Sequence[int]], *, show_progress: bool = False
    ) -> Any:
        """Return one row per token sequence, in the order given."""

        return self._run(sequences, lambda states: states, show_progress)

    def logit_differences(
        self, sequences: Sequence[Sequence[int]], true_token: int, false_token: int
    ) -> Any:
        """Return how much more likely one next token is than another."""

        direction = (self._output[true_token], self._output[false_token])
        return self._run(
            sequences,
            lambda states: (states @ direction[0] - states @ direction[1])[:, None],
            False,
        )[:, 0]

    def _run(
        self, sequences: Sequence[Sequence[int]], reduce: Any, show_progress: bool
    ) -> Any:
        import numpy as np

        mx = self._mx
        rows: list[Any] = [None] * len(sequences)
        batches = batches_by_length([len(sequence) for sequence in sequences])
        if show_progress:
            from tqdm.auto import tqdm

            batches = tqdm(batches, desc="Batches")
        for batch in batches:
            longest = max(len(sequences[index]) for index in batch)
            tokens = np.zeros((len(batch), longest), dtype="int32")
            for row, index in enumerate(batch):
                tokens[row, : len(sequences[index])] = sequences[index]
            # A causal model never looks ahead, so padding on the right changes nothing
            # in the states before it.
            states = self._model(mx.array(tokens))
            last = mx.array([len(sequences[index]) - 1 for index in batch])
            result = np.array(
                reduce(states[mx.arange(len(batch)), last]).astype(mx.float32)
            )
            for row, index in enumerate(batch):
                rows[index] = result[row]
        return np.stack(rows)


def batches_by_length(
    lengths: Sequence[int], tokens_per_batch: int = TOKENS_PER_BATCH
) -> list[list[int]]:
    """Group texts of similar length, longest first, within a budget of tokens."""

    order = sorted(range(len(lengths)), key=lambda index: (-lengths[index], index))
    batches: list[list[int]] = []
    while order:
        size = max(1, tokens_per_batch // max(1, lengths[order[0]]))
        batches.append(order[:size])
        order = order[size:]
    return batches


def _json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


__all__ = [
    "MLXQwen3Encoder",
    "batches_by_length",
    "mlx_supports",
    "pools_last_token",
]
