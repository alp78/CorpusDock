from __future__ import annotations

import json
from pathlib import Path

import pytest

from corpusdock import apple_silicon
from corpusdock.apple_silicon import batches_by_length, mlx_supports, pools_last_token


def _model_files(path: Path, *, model_type: str = "qwen3", last_token: bool = True) -> None:
    (path / "1_Pooling").mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (path / "modules.json").write_text(
        json.dumps(
            [
                {"type": f"sentence_transformers.models.{kind}"}
                for kind in ("Transformer", "Pooling", "Normalize")
            ]
        ),
        encoding="utf-8",
    )
    (path / "1_Pooling" / "config.json").write_text(
        json.dumps({"pooling_mode_lasttoken": last_token}), encoding="utf-8"
    )


def test_batches_hold_texts_of_similar_length_within_a_budget() -> None:
    batches = batches_by_length([10, 50, 20, 40, 5_000], tokens_per_batch=100)

    assert batches == [[4], [1, 3], [2, 0]]
    assert batches_by_length([], tokens_per_batch=100) == []


def test_mlx_is_used_only_for_a_model_and_device_it_was_checked_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model_files(tmp_path / "qwen")
    _model_files(tmp_path / "other", model_type="bert", last_token=False)
    monkeypatch.setattr(apple_silicon.sys, "platform", "darwin")
    monkeypatch.setattr(apple_silicon.importlib.util, "find_spec", lambda name: object())

    assert mlx_supports(tmp_path / "qwen", "mps:0")
    assert not mlx_supports(tmp_path / "qwen", "cpu")
    assert not mlx_supports(tmp_path / "other", "mps")
    assert not mlx_supports(tmp_path / "missing", "mps")
    assert pools_last_token(tmp_path / "qwen")
    assert not pools_last_token(tmp_path / "other")
    monkeypatch.setattr(apple_silicon.importlib.util, "find_spec", lambda name: None)
    assert not mlx_supports(tmp_path / "qwen", "mps")
    monkeypatch.setattr(apple_silicon.sys, "platform", "linux")
    assert not mlx_supports(tmp_path / "qwen", "mps")


def test_mlx_computes_the_states_of_the_reference_library(tmp_path: Path) -> None:
    pytest.importorskip("mlx_lm")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(1)
    reference = transformers.Qwen3ForCausalLM(config).eval()
    reference.save_pretrained(tmp_path)
    sequences = [[3, 4, 5], [7], [9, 8, 7, 6, 5, 4]]

    encoder = apple_silicon.MLXQwen3Encoder(tmp_path)
    states = encoder.last_states(sequences)
    differences = encoder.logit_differences(sequences, 2, 1)

    with torch.no_grad():
        for row, sequence in enumerate(sequences):
            output = reference(torch.tensor([sequence]), output_hidden_states=True)
            expected = output.hidden_states[-1][0, -1].numpy()
            assert states[row] == pytest.approx(expected, abs=2e-2)
            logits = output.logits[0, -1]
            assert differences[row] == pytest.approx(
                float(logits[2] - logits[1]), abs=2e-2
            )
