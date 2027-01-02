from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import pytest

from corpusdock.analysis_contracts import parse_and_validate_analysis
from corpusdock.analysis_store import AnalysisStore
from corpusdock.chunking import (
    RuleSentenceProcessor,
    chunk_extraction_artifact,
    write_chunk_artifact,
)
from corpusdock.cli import build_parser
from corpusdock.concept_graph import build_concept_graph
from corpusdock.embeddings import EmbeddingError, EmbeddingModelInfo
from corpusdock.extraction import extract_source, write_extraction_artifact
from corpusdock.manifest import ManifestStore
from corpusdock.mcp_server import (
    MAX_NEIGHBOURS,
    CorpusQueryError,
    CorpusReader,
    _title,
    build_server,
)
from corpusdock.retrieval import SQLiteSearchBackend, build_search_index
from corpusdock.semantic_index import build_semantic_index


TIMESTAMP = "2026-08-11T12:00:00Z"
AXES = ("harbor", "telescope", "garden")


class _KeywordProvider:
    """Place a text on the axis of each subject it names."""

    def __init__(self) -> None:
        self.info = EmbeddingModelInfo(
            provider="fixture",
            runtime="fixture-runtime",
            runtime_version="1",
            model_id="project-authored-fixture",
            model_revision="fixture-v1",
            model_fingerprint="sha256:" + "a" * 64,
            model_size_bytes=1_024,
            dimension=4,
            max_sequence_tokens=512,
            device="cpu",
            dtype="float32",
            normalized=True,
            remote_code_trusted=False,
            download_allowed=False,
            query_prompt_name="query",
            document_prompt_name="passage",
            batch_size=4,
            load_ms=1.0,
        )

    def embed_documents(self, texts):  # type: ignore[no-untyped-def]
        return [self._vector(text) for text in texts]

    def embed_queries(self, texts):  # type: ignore[no-untyped-def]
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        lowered = text.casefold().replace("ships", "harbor")
        return [float(axis in lowered) for axis in AXES] + [0.1]


def _add_document(project_root: Path, folder: Path, name: str, text: str) -> None:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    for registration in ManifestStore(project_root, now=lambda: TIMESTAMP).register(
        [path]
    ):
        artifact = extract_source(
            registration.source, registration.source_path, now=lambda: TIMESTAMP
        )
        write_extraction_artifact(project_root, artifact)
        write_chunk_artifact(
            project_root,
            chunk_extraction_artifact(
                artifact.to_dict(),
                RuleSentenceProcessor(),
                target_characters=80,
                max_characters=120,
                overlap_sentences=0,
                now=lambda: TIMESTAMP,
            ),
        )


HARBOR = " ".join(
    f"Harbor note {number} says that crane {number} is inspected before loading starts."
    for number in range(1, 7)
)


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, Path]:
    project_root, folder = tmp_path / "project", tmp_path / "books"
    folder.mkdir()
    _add_document(project_root, folder, "harbor.txt", HARBOR)
    _add_document(
        project_root, folder, "sky.txt", "The telescope rests while the wind is high."
    )
    build_search_index(project_root, now=lambda: TIMESTAMP)
    return project_root, folder


def _reader(project_root: Path, loads: list[str] | None = None) -> CorpusReader:
    def provider_for(descriptor):  # type: ignore[no-untyped-def]
        if loads is not None:
            loads.append(descriptor.model_id)
        return _KeywordProvider()

    return CorpusReader(project_root, provider_for)


def _first_id(text: str) -> str:
    return text.split("[", 1)[1].split("]", 1)[0]


def _build_concept_graph(project_root: Path) -> int:
    """Analyse each passage as naming one concept. Return how many name the crane."""

    store = AnalysisStore(project_root)
    run = store.begin_run(
        {
            "provider": "fixture_local",
            "runtime": "fixture-runtime",
            "runtime_version": "1",
            "model_id": "project-authored-fixture",
            "model_revision": "fixture-v1",
            "model_fingerprint": "sha256:" + "e" * 64,
            "device": "cpu",
            "remote_code_trusted": False,
        },
        prompt_version="analysis-extraction-v1",
        prompt_sha256="f" * 64,
        scope={
            "source_ids": [],
            "limit": None,
            "selected_evidence": len(store.snapshot.evidence),
        },
        now=lambda: TIMESTAMP,
    )
    analyses = []
    for evidence in store.snapshot.evidence:
        label = "crane" if "crane" in evidence.excerpt else "telescope"
        payload = {
            "schema_version": 3,
            "concepts": [
                {
                    "local_id": "c1",
                    "label": label,
                    "description": f"The {label} the passage is about.",
                    "concept_type": "equipment",
                    "confidence": 0.9,
                    "support": {"unit_ids": ["u1"]},
                }
            ],
            "claims": [],
            "relations": [],
        }
        analyses.append(
            parse_and_validate_analysis(
                json.dumps(payload), evidence, run_id=run.run_id
            )
        )
    store.write_batch(run.run_id, analyses)
    store.finish_run(run.run_id, now=lambda: TIMESTAMP)
    build_concept_graph(project_root, now=lambda: TIMESTAMP)
    return sum("crane" in evidence.excerpt for evidence in store.snapshot.evidence)


def test_model_loads_once_and_only_when_a_query_needs_it(
    corpus: tuple[Path, Path],
) -> None:
    project_root, _ = corpus
    build_semantic_index(project_root, _KeywordProvider(), now=lambda: TIMESTAMP)
    loads: list[str] = []
    reader = _reader(project_root, loads)

    reader.sources()
    reader.search("crane", retrieval="lexical")
    assert loads == []

    # "ships" is in no document: only the vectors can find the harbor.
    assert "Harbor note" in reader.search("ships", limit=1)
    reader.search("telescope", retrieval="semantic")
    assert loads == ["project-authored-fixture"]


def test_running_reader_follows_a_rebuilt_corpus_without_reloading_the_model(
    corpus: tuple[Path, Path],
) -> None:
    project_root, folder = corpus
    build_semantic_index(project_root, _KeywordProvider(), now=lambda: TIMESTAMP)
    loads: list[str] = []
    reader = _reader(project_root, loads)
    assert "garden" not in reader.search("garden", retrieval="semantic")
    assert "garden" not in reader.sources()

    _add_document(
        project_root, folder, "garden.txt", "The garden is mulched in autumn."
    )
    build_search_index(project_root)
    build_semantic_index(project_root, _KeywordProvider())

    assert "mulched" in reader.search("garden", limit=1, retrieval="semantic")
    assert "garden" in reader.sources()
    assert len(loads) == 1


@pytest.mark.parametrize("retrieval", ["semantic", "hybrid"])
def test_running_reader_searches_inside_a_book_added_under_it(
    corpus: tuple[Path, Path], retrieval: str
) -> None:
    project_root, folder = corpus
    build_semantic_index(project_root, _KeywordProvider(), now=lambda: TIMESTAMP)
    loads: list[str] = []
    reader = _reader(project_root, loads)
    # The reader now holds the vectors of the corpus as it was.
    reader.search("telescope", retrieval=retrieval)

    _add_document(
        project_root, folder, "garden.txt", "The garden is mulched in autumn."
    )
    build_search_index(project_root)
    build_semantic_index(project_root, _KeywordProvider())
    garden = next(
        line.split()[0]
        for line in reader.sources().splitlines()
        if "  garden " in line
    )

    # Its first search since then names the new book, which those vectors lack.
    assert "mulched" in reader.search("garden", source=garden, retrieval=retrieval)
    assert len(loads) == 1


@pytest.mark.parametrize("retrieval", ["semantic", "hybrid"])
def test_search_says_when_it_used_words_only(
    corpus: tuple[Path, Path], retrieval: str
) -> None:
    project_root, _ = corpus
    reader = _reader(project_root)

    answer = reader.search("crane inspected", retrieval=retrieval)
    assert answer.startswith("Searched by words only:")
    assert "Harbor note" in answer


def test_search_falls_back_when_the_model_cannot_load(
    corpus: tuple[Path, Path],
) -> None:
    project_root, _ = corpus
    build_semantic_index(project_root, _KeywordProvider(), now=lambda: TIMESTAMP)

    def missing(descriptor):  # type: ignore[no-untyped-def]
        raise EmbeddingError("embedding_model_unavailable", "The model is not cached.")

    answer = CorpusReader(project_root, missing).search("crane inspected")
    assert "Searched by words only: The model is not cached." in answer


class _Reranker:
    """Prefer passages that name a word, and remember what was asked."""

    def __init__(self, word: str) -> None:
        self.word = word
        self.calls: list[tuple[str, int]] = []

    def scores(self, question: str, texts):  # type: ignore[no-untyped-def]
        self.calls.append((question, len(texts)))
        return [float(self.word in text) for text in texts]


@pytest.mark.parametrize("retrieval", ["semantic", "hybrid", "lexical"])
def test_phrasings_of_one_question_give_one_list(
    corpus: tuple[Path, Path], retrieval: str
) -> None:
    project_root, _ = corpus
    build_semantic_index(project_root, _KeywordProvider(), now=lambda: TIMESTAMP)
    reader = _reader(project_root)

    answer = reader.search(
        "telescope",
        limit=7,
        retrieval=retrieval,  # type: ignore[arg-type]
        phrasings=["harbor crane", "telescope", " "],
    )

    ids = [part.split("]", 1)[0] for part in answer.split("[")[1:]]
    assert len(ids) == len(set(ids)) > 2
    assert "telescope rests" in answer and "crane" in answer
    with pytest.raises(CorpusQueryError, match="at most 8"):
        reader.search("telescope", phrasings=["another way"] * 9)


def test_reranker_loads_once_and_reads_the_question_itself(
    corpus: tuple[Path, Path],
) -> None:
    project_root, _ = corpus
    build_semantic_index(project_root, _KeywordProvider(), now=lambda: TIMESTAMP)
    third = _reader(project_root).find("ships", limit=3)[0][2].excerpt
    loaded: list[_Reranker] = []

    def reranker_for() -> _Reranker:
        loaded.append(_Reranker(third))
        return loaded[-1]

    reader = CorpusReader(project_root, lambda _: _KeywordProvider(), reranker_for)
    first = reader.search("ships", limit=2, phrasings=["harbor"])
    reader.search("ships", limit=2)
    unread, _ = reader.find("ships", limit=2, reranked=False)

    assert third in first and third not in [item.excerpt for item in unread]
    assert len(loaded) == 1
    assert [question for question, _ in loaded[0].calls] == ["ships", "ships"]
    assert all(count > 1 for _, count in loaded[0].calls)


def test_search_says_when_the_reranker_cannot_load(corpus: tuple[Path, Path]) -> None:
    project_root, _ = corpus
    build_semantic_index(project_root, _KeywordProvider(), now=lambda: TIMESTAMP)

    def reranker_for():  # type: ignore[no-untyped-def]
        raise EmbeddingError("embedding_model_not_cached", "The model is not cached.")

    answer = CorpusReader(
        project_root, lambda _: _KeywordProvider(), reranker_for
    ).search("ships", limit=2)

    assert answer.startswith("Not reranked: The model is not cached.")
    assert "crane" in answer


def test_read_returns_neighbours_in_document_order(corpus: tuple[Path, Path]) -> None:
    project_root, _ = corpus
    reader = _reader(project_root)
    hit = _first_id(reader.search("note 3", limit=1, retrieval="lexical"))

    window = reader.read(hit, before=1, after=2)
    positions = [window.index(f"Harbor note {number} ") for number in (2, 3, 4, 5)]
    assert positions == sorted(positions)
    assert "Harbor note 1 " not in window
    assert "Harbor note 6 " not in window

    first = _first_id(reader.search("note 1", limit=1, retrieval="lexical"))
    assert reader.read(first, before=MAX_NEIGHBOURS, after=0).count("Harbor note") == 1
    with pytest.raises(CorpusQueryError):
        reader.read(hit, before=MAX_NEIGHBOURS + 1)


def test_source_filter_and_identifiers(corpus: tuple[Path, Path]) -> None:
    project_root, _ = corpus
    reader = _reader(project_root)
    sky = next(
        line.split()[0] for line in reader.sources().splitlines() if "  sky " in line
    )

    assert "No passage matches." in reader.search(
        "crane", source=sky, retrieval="lexical"
    )
    assert "telescope" in reader.search("telescope", source=sky, retrieval="lexical")
    for bad in ("ev-", "ev-xyz", "", "ev-123"):
        with pytest.raises(CorpusQueryError):
            reader.read(bad)
    with pytest.raises(CorpusQueryError, match="No passage has the ID"):
        reader.read("ev-" + "0" * 12)
    for limit in (0, 21):
        with pytest.raises(CorpusQueryError):
            reader.search("crane", limit=limit)


@pytest.mark.parametrize(
    ("identity", "expected"),
    [
        ("Ada Author. A Real Title", "Ada Author. A Real Title"),
        ("Unknown. 123456789", "Sky Atlas 2nd ed"),
        ("PDF source Sky Atlas 2nd ed.pdf", "Sky Atlas 2nd ed"),
    ],
)
def test_title_a_reader_can_recognise(
    corpus: tuple[Path, Path], identity: str, expected: str
) -> None:
    project_root, _ = corpus
    hit = SQLiteSearchBackend(project_root).search("telescope").results[0]
    hit = replace(
        hit,
        citation=f"{identity} [{hit.locator.source_id}], line 1",
        source_path="/books/Sky Atlas 2nd ed.pdf",
    )

    assert _title(hit) == expected


def test_verify_reports_the_original_and_a_changed_file(
    corpus: tuple[Path, Path],
) -> None:
    project_root, folder = corpus
    reader = _reader(project_root)
    hit = _first_id(reader.search("telescope", retrieval="lexical"))
    full_id = (
        SQLiteSearchBackend(project_root).search("telescope").results[0].evidence_id
    )

    report = reader.verify(hit)
    assert report.startswith("source-anchor-confirmed")
    assert full_id in report

    (folder / "sky.txt").write_text("Something else.", encoding="utf-8")
    server = build_server(reader, name="fixture")
    result = _call(server, "verify", {"evidence_id": hit})
    assert result.is_error
    assert "do not match" in result.content[0].text


def test_server_lists_what_the_corpus_can_do(corpus: tuple[Path, Path]) -> None:
    project_root, _ = corpus
    server = build_server(_reader(project_root), name="fixture")

    names, instructions = asyncio.run(_describe(server))
    # No analysis run exists, so the graph tool has nothing to answer from.
    assert names == {"search", "read", "sources", "contents", "section", "verify"}
    assert "- harbor" in instructions and "- sky" in instructions

    result = _call(server, "search", {"query": "crane", "retrieval": "lexical"})
    assert not result.is_error
    assert "Harbor note" in result.content[0].text
    source = _call(server, "sources", {}).content[0].text.split()[0]
    for tool, arguments in (
        ("contents", {"source": source}),
        ("section", {"evidence_id": _first_id(result.content[0].text)}),
    ):
        without_titles = _call(server, tool, arguments)
        assert without_titles.is_error
        assert "carries no table of contents" in without_titles.content[0].text
    refused = _call(server, "search", {"query": "crane", "limit": 50})
    assert refused.is_error
    assert "between 1 and 20" in refused.content[0].text


def test_concepts_are_found_with_their_counts_and_passages(
    corpus: tuple[Path, Path],
) -> None:
    project_root, _ = corpus
    crane_passages = _build_concept_graph(project_root)
    reader = _reader(project_root)

    headline, *support = reader.concepts("crane").splitlines()
    assert headline == f"crane (equipment), {crane_passages} mentions in 1 sources"
    # Each supporting passage is given by the short ID that `read` takes.
    assert support and all(" harbor, " in line for line in support)
    assert "Harbor note" in reader.read(support[0].split()[0], before=0, after=0)
    assert reader.concepts("gantry") == "No concept matches."
    with pytest.raises(CorpusQueryError, match="between 1 and 20"):
        reader.concepts("crane", limit=50)

    # A corpus with a graph offers the tool, and the tool answers.
    server = build_server(reader, name="fixture")
    names, _ = asyncio.run(_describe(server))
    assert {"search", "read", "concepts"} <= names
    result = _call(server, "concepts", {"query": "telescope"})
    assert not result.is_error
    assert result.content[0].text.startswith(
        "telescope (equipment), 1 mentions in 1 sources"
    )


def test_server_starts_without_an_index_and_says_why(tmp_path: Path) -> None:
    project_root = tmp_path / "empty"
    ManifestStore(project_root, now=lambda: TIMESTAMP).initialize()
    server = build_server(_reader(project_root), name="fixture")

    _, instructions = asyncio.run(_describe(server))
    assert "cannot be read" in instructions
    result = _call(server, "sources", {})
    assert result.is_error
    assert "corpusdock index" in result.content[0].text


def test_mcp_parser_keeps_downloads_off_by_default() -> None:
    args = build_parser().parse_args(["mcp", "--project", "corpus", "--device", "mps"])

    assert args.command == "mcp"
    assert args.device == "mps"
    assert args.name is None
    assert args.allow_model_download is False


async def _describe(server) -> tuple[set[str], str]:  # type: ignore[no-untyped-def]
    from mcp import Client

    async with Client(server) as client:
        tools = await client.list_tools()
        return {tool.name for tool in tools.tools}, client.instructions or ""


def _call(server, name: str, arguments: dict[str, object]):  # type: ignore[no-untyped-def]
    from mcp import Client

    async def run():  # type: ignore[no-untyped-def]
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(run())
