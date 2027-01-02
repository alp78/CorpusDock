"""A second, closer reading of the first results by a small local model.

An embedding compares a question and a passage that were each reduced to one vector. A
reranker reads the two together. That is too slow for a whole corpus and quick for fifty
candidates, so it reorders what another search found and never finds anything itself.

On 105 questions over two private corpora a passage with the full answer stood first for
86 % with four extra phrasings and the default reranker, and for 65 % without it. Six
rerankers were compared there on the same candidates; the README shows the figures. The
one tried on hundreds of candidates did not tell useful passages from others well enough
to filter them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import json
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from corpusdock.apple_silicon import MLXQwen3Encoder, mlx_supports
from corpusdock.contracts import EvidenceResult
from corpusdock.embeddings import (
    EmbeddingError,
    _embedding_dependencies,
    _reject_custom_model_code,
    _resolve_model,
)


DEFAULT_RERANKER_MODEL = "Yuanbao-Search/Yuanbao-Reranker-0.6B"
# More candidates cost time in proportion and were not measured to help.
DEFAULT_RERANK_CANDIDATES = 50


class RerankProvider(Protocol):
    """Anything that scores how well passages answer one question, higher is better."""

    def scores(self, question: str, texts: Sequence[str]) -> Sequence[float]: ...


@dataclass(frozen=True, slots=True)
class RerankerInfo:
    model_id: str
    model_revision: str
    model_fingerprint: str
    runtime: str
    device: str


class CrossEncoderRerankProvider:
    """Local-only-by-default adapter for a standard Sentence Transformers cross-encoder."""

    def __init__(
        self,
        model: str | Path = DEFAULT_RERANKER_MODEL,
        *,
        revision: str | None = None,
        cache_dir: Path | str | None = None,
        allow_download: bool = False,
        device: str = "cpu",
        batch_size: int = 4,
    ) -> None:
        _, model_info, snapshot_download = _embedding_dependencies()
        path, model_id, resolved_revision, fingerprint = _resolve_model(
            str(model),
            revision=revision,
            cache_dir=cache_dir,
            allow_download=allow_download,
            model_info=model_info,
            snapshot_download=snapshot_download,
        )
        _reject_custom_model_code(path)
        self._batch_size = batch_size
        # Two threads that use one model on an Apple GPU together can hang.
        self._inference = Lock()
        answers = _answer_tokens(path)
        use_mlx = answers is not None and mlx_supports(path, device)
        try:
            write = _prompt_writer(path) if use_mlx else None
            # A template that leaves out the question or the passage is one this code does
            # not know how to fill in. The reference runtime does.
            use_mlx = write is not None and _prompt_holds_both(write)
            self._score: Callable[[str, Sequence[str]], Sequence[float]] = (
                _mlx_scorer(path, write, *answers)
                if use_mlx and write is not None and answers is not None
                else _cross_encoder_scorer(path, device, batch_size)
            )
        except Exception as error:
            raise EmbeddingError(
                "reranker_model_load_failed",
                f"Could not load the local reranker without remote code: {error}.",
            ) from error
        self.info = RerankerInfo(
            model_id=model_id,
            model_revision=resolved_revision,
            model_fingerprint=fingerprint,
            runtime="mlx" if use_mlx else "sentence-transformers",
            device=device,
        )

    def scores(self, question: str, texts: Sequence[str]) -> Sequence[float]:
        if not texts:
            return []
        try:
            with self._inference:
                return [float(score) for score in self._score(question, texts)]
        except Exception as error:
            raise EmbeddingError(
                "reranker_inference_failed", f"Local reranking failed: {error}."
            ) from error


def rerank(
    question: str,
    candidates: Sequence[EvidenceResult],
    reranker: RerankProvider,
    *,
    limit: int,
) -> tuple[EvidenceResult, ...]:
    """Reorder candidates by the reranker's scores. Equal scores keep the first order.

    The order of the first search is not mixed in. With the newer rerankers that lowered
    the quality of the ranking on 105 questions: 80.5 by nDCG alone, 78.6 when fused.
    """

    scores = reranker.scores(question, [item.excerpt for item in candidates])
    if len(scores) != len(candidates):
        raise EmbeddingError(
            "reranker_scores_invalid",
            f"The reranker returned {len(scores)} scores for {len(candidates)} passages.",
        )
    order = sorted(range(len(candidates)), key=lambda index: (-scores[index], index))
    return tuple(
        replace(candidates[index], score=float(scores[index])) for index in order[:limit]
    )


def _cross_encoder_scorer(
    path: Path, device: str, batch_size: int
) -> Callable[[str, Sequence[str]], Sequence[float]]:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        str(path), device=device, trust_remote_code=False, local_files_only=True
    )
    return lambda question, texts: model.predict(
        [(question, text) for text in texts],
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )


def _prompt_writer(path: Path) -> Callable[[str, str], str]:
    """Write a question and a passage the way the model was trained to read them.

    The model's own template does it, so a question is never confused with the
    instruction or with the passage. Some models keep that template under a name.
    """

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    prompt, name = _default_prompt(path), _template_name(path)

    def write(question: str, text: str) -> str:
        return str(
            tokenizer.apply_chat_template(
                [
                    *([{"role": "system", "content": prompt}] if prompt else []),
                    {"role": "query", "content": question},
                    {"role": "document", "content": text},
                ],
                tokenize=False,
                **({"chat_template": name} if name else {}),
            )
        )

    return write


def _prompt_holds_both(write: Callable[[str, str], str]) -> bool:
    written = write("QUESTION-PROBE", "PASSAGE-PROBE")
    return "QUESTION-PROBE" in written and "PASSAGE-PROBE" in written


def _mlx_scorer(
    path: Path, write: Callable[[str, str], str], true_token: int, false_token: int
) -> Callable[[str, Sequence[str]], Sequence[float]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    encoder = MLXQwen3Encoder(path)

    def score(question: str, texts: Sequence[str]) -> Any:
        sequences = [
            tokenizer(write(question, text), add_special_tokens=False)["input_ids"]
            for text in texts
        ]
        return encoder.logit_differences(sequences, true_token, false_token)

    return score


def _answer_tokens(path: Path) -> tuple[int, int] | None:
    """Return the tokens for yes and no of a model that answers with one word."""

    try:
        config = json.loads(
            (path / "1_LogitScore" / "config.json").read_text(encoding="utf-8")
        )
        return int(config["true_token_id"]), int(config["false_token_id"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _template_name(path: Path) -> str | None:
    """Return the name of the template for pairs, when it is not the model's ordinary one."""

    try:
        config = json.loads(
            (path / "sentence_bert_config.json").read_text(encoding="utf-8")
        )
        name = config["processing_kwargs"]["chat_template"]["chat_template"]
        return name if isinstance(name, str) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _default_prompt(path: Path) -> str | None:
    try:
        config = json.loads(
            (path / "config_sentence_transformers.json").read_text(encoding="utf-8")
        )
        return config["prompts"][config["default_prompt_name"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


__all__ = [
    "CrossEncoderRerankProvider",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_RERANK_CANDIDATES",
    "RerankProvider",
    "RerankerInfo",
    "rerank",
]
