from __future__ import annotations

import json
from pathlib import Path

import pytest

from corpusdock.contracts import CitationLocator, EvidenceResult
from corpusdock.embeddings import EmbeddingError
from corpusdock.hybrid import fuse_rankings
from corpusdock.reranking import (
    _answer_tokens,
    _default_prompt,
    _prompt_holds_both,
    _template_name,
    rerank,
)


def _evidence(token: str) -> EvidenceResult:
    source_id = f"src-{token * 64}"
    locator = CitationLocator(
        source_id=source_id,
        locator_type="text_line",
        label="line 1",
        line_start=1,
        line_end=1,
        start_offset=0,
        end_offset=1,
    )
    return EvidenceResult(
        evidence_id=f"ev-{token * 64}",
        excerpt=token,
        citation=f"Citation {token}",
        locator=locator,
        source_path=f"{token}.txt",
        verification_status="artifact-anchor-confirmed",
        score=0.5,
        chunk_id=f"chk-{token * 64}",
        locators=(locator,),
    )


class _Reader:
    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores
        self.questions: list[str] = []

    def scores(self, question: str, texts):  # type: ignore[no-untyped-def]
        self.questions.append(question)
        return [self._scores[text] for text in texts if text in self._scores]


def _order(results: tuple[EvidenceResult, ...]) -> str:
    return "".join(result.excerpt for result in results)


def test_reranker_decides_the_order_and_ties_keep_the_order_of_the_search() -> None:
    candidates = [_evidence(token) for token in "abcd"]
    reader = _Reader({"a": 0.2, "b": -1.5, "c": 0.2, "d": 0.8})

    results = rerank("the question", candidates, reader, limit=3)

    assert _order(results) == "dac"
    assert reader.questions == ["the question"]
    assert [result.score for result in results] == [0.8, 0.2, 0.2]
    assert candidates[0].score == 0.5  # The candidates themselves are left as they were.


def test_reranker_that_loses_passages_is_refused() -> None:
    with pytest.raises(EmbeddingError, match="1 scores for 2 passages"):
        rerank("q", [_evidence("a"), _evidence("b")], _Reader({"a": 1.0}), limit=2)


def test_fused_rankings_weigh_each_list_and_break_ties_by_the_first() -> None:
    a, b, c = (_evidence(token) for token in "abc")

    assert _order(fuse_rankings([[a, b], [b, c]], [1.0, 1.0], limit=3)) == "bac"
    assert _order(fuse_rankings([[a], [b]], [1.0, 1.0], limit=2)) == "ab"
    assert _order(fuse_rankings([[a], [b]], [0.3, 1.0], limit=2)) == "ba"
    assert _order(fuse_rankings([[a, b, c]], [1.0], limit=1)) == "a"
    with pytest.raises(ValueError):
        fuse_rankings([[a]], [1.0, 1.0], limit=1)


def test_model_files_name_the_answer_tokens_and_the_instruction(tmp_path: Path) -> None:
    assert _answer_tokens(tmp_path) is None
    assert _default_prompt(tmp_path) is None
    (tmp_path / "1_LogitScore").mkdir()
    (tmp_path / "1_LogitScore" / "config.json").write_text(
        json.dumps({"true_token_id": 7, "false_token_id": 9}), encoding="utf-8"
    )
    (tmp_path / "config_sentence_transformers.json").write_text(
        json.dumps({"default_prompt_name": "query", "prompts": {"query": "Judge."}}),
        encoding="utf-8",
    )

    assert _answer_tokens(tmp_path) == (7, 9)
    assert _default_prompt(tmp_path) == "Judge."


def test_a_model_may_keep_its_template_for_pairs_under_a_name(tmp_path: Path) -> None:
    assert _template_name(tmp_path) is None
    config = tmp_path / "sentence_bert_config.json"
    config.write_text(json.dumps({"transformer_task": "text-generation"}), "utf-8")
    assert _template_name(tmp_path) is None
    config.write_text(
        json.dumps({"processing_kwargs": {"chat_template": {"chat_template": "pairs"}}}),
        "utf-8",
    )
    assert _template_name(tmp_path) == "pairs"


def test_a_template_that_drops_the_passage_is_noticed() -> None:
    assert _prompt_holds_both(lambda question, text: f"Q: {question} D: {text}")
    assert not _prompt_holds_both(lambda question, text: f"Q: {question}")
    assert not _prompt_holds_both(lambda question, text: "")
