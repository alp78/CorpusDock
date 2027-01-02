from __future__ import annotations

import json
from pathlib import Path
import zipfile

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, Fit, NameObject
import pytest

from corpusdock.contents import (
    ContentsEntry,
    Section,
    clean_title,
    nested_titles,
    place_in,
    section_of,
    sections_from,
    sections_from_metadata,
    title_offset,
)
from corpusdock.extraction import artifact_path_for, extract_source
from corpusdock.manifest import ManifestStore
from corpusdock.mcp_server import CorpusQueryError, CorpusReader
from corpusdock.retrieval import RetrievalError, SQLiteSearchBackend, build_search_index
from corpusdock.synchronization import configure_input_mirror, synchronize_input_mirror


TIMESTAMP = "2026-08-10T12:00:00Z"
PAGE_HEIGHT = 792


def _write_pdf(path: Path, pages: list[list[str]], bookmarks: list[tuple]) -> None:
    """Write pages of lines, and bookmarks of (level, title, page, line or None)."""

    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for lines in pages:
        page = writer.add_blank_page(612, PAGE_HEIGHT)
        shown = " T* ".join(f"({line}) Tj" for line in lines)
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 80 TL 72 740 Td {shown} ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
    parents: dict[int, object] = {}
    for level, title, page_number, line in bookmarks:
        fit = Fit.fit() if line is None else Fit.xyz(top=752 - 80 * line)
        parents[level] = writer.add_outline_item(
            title, page_number, parent=parents.get(level - 1), fit=fit
        )
    with path.open("wb") as file:
        writer.write(file)


def _sentence(subject: str) -> str:
    return f"The {subject} is checked each morning before the workshop opens."


BOOK = [
    ["Cover"],
    ["Part One Tools", _sentence("cover of part one")],
    ["1 Clamps", _sentence("iron clamp"), "1.1 Small clamps", _sentence("small clamp")],
    ["1.2 Large clamps 4", _sentence("small clamp again"), "1.2 Large clamps", _sentence("large clamp")],
    ["2 Glue", _sentence("glue pot"), _sentence("glue brush")],
]
BOOKMARKS = [
    (0, "Part One: Tools", 1, 0),
    (1, "1 Clamps", 2, 0),
    (2, "1.1 Small \x00clamps", 2, 2),
    (2, "1.2 Large clamps", 3, 2),
    (1, "2 Glue", 4, 0),
]


def _project(tmp_path: Path, pages=BOOK, bookmarks=BOOKMARKS) -> tuple[Path, Path]:  # type: ignore[no-untyped-def]
    mirror = tmp_path / "input"
    mirror.mkdir()
    _write_pdf(mirror / "workshop.pdf", pages, bookmarks)
    project = tmp_path / "project"
    ManifestStore(project).initialize()
    config = configure_input_mirror(
        project,
        mirror,
        sentence_processor="rule",
        target_characters=60,
        max_characters=90,
        overlap_sentences=0,
    )
    synchronize_input_mirror(project, config)
    return project, mirror


def _places(project: Path) -> dict[str, str]:
    return {
        item.excerpt.strip(): item.locator.label
        for item in SQLiteSearchBackend(project).corpus_snapshot().evidence
    }


def _place_of(project: Path, words: str) -> str:
    return next(label for text, label in _places(project).items() if words in text)


def test_titles_are_nested_by_level_and_cleaned() -> None:
    assert nested_titles([(0, "A"), (1, "B"), (3, "C"), (1, "D"), (0, "E")]) == [
        ("A",),
        ("A", "B"),
        ("A", "B", "C"),
        ("A", "D"),
        ("E",),
    ]
    assert clean_title(" The\xa0first\r\n  title\x00 \ufeff") == "The first title"
    assert clean_title(None) == ""
    assert len(clean_title("word " * 100)) <= 160


def test_sections_cover_the_whole_text_in_order() -> None:
    sections = sections_from(
        [
            ContentsEntry(("B",), 40),
            ContentsEntry(("A",), 10),
            ContentsEntry(("A", "A1"), 10),
            ContentsEntry(("beyond the text",), 200),
        ],
        80,
    )

    assert sections == (
        Section((), 0, 10),
        Section(("A", "A1"), 10, 40),
        Section(("B",), 40, 80),
    )
    stored = {"contents": [section.to_dict() for section in sections]}
    assert sections_from_metadata(json.loads(json.dumps(stored)), 80) == sections
    assert sections_from_metadata({}, 80) == ()


def test_a_table_that_stops_after_the_cover_names_nothing_else() -> None:
    sections = sections_from(
        [ContentsEntry(("Cover",), 0), ContentsEntry(("Copyright",), 5)], 1000
    )

    assert sections == (Section(("Cover",), 0, 5), Section((), 5, 1000))
    assert sections_from([ContentsEntry(("Start",), 0)], 1000) == ()


def test_the_title_of_the_book_is_not_a_chapter() -> None:
    sections = sections_from(
        [
            ContentsEntry(("The Book",), 0),
            ContentsEntry(("The Book", "One"), 5),
            ContentsEntry(("The Book", "Two"), 50),
        ],
        100,
    )

    assert [section.titles for section in sections] == [("The Book",), ("One",), ("Two",)]


def test_a_passage_belongs_to_the_section_that_holds_most_of_it() -> None:
    sections = (Section(("A",), 0, 50), Section(("B",), 50, 60), Section(("C",), 60, 99))

    assert section_of(sections, 10, 55) == sections[0]
    assert section_of(sections, 45, 90) == sections[2]
    assert section_of(sections, 50, 60) == sections[1]
    assert section_of((), 0, 10) is None


@pytest.mark.parametrize(
    ("chapter", "heading", "expected"),
    [
        ("5. Memory", "Short term", "5. Memory > Short term"),
        ("Chapter 5: Memory", "MEMORY", "Chapter 5: Memory"),
        ("Memory", "5 Memory", "5 Memory"),
        (None, "Memory", "Memory"),
        (None, None, None),
    ],
)
def test_a_place_says_nothing_twice(
    chapter: str | None, heading: str | None, expected: str | None
) -> None:
    assert place_in(chapter, heading) == expected


def test_a_part_gives_way_to_its_chapter() -> None:
    assert Section(("Part II: Work", "3. Tools", "Clamps"), 0, 1).chapter == "3. Tools"
    assert Section(("Part II: Work",), 0, 1).chapter == "Part II: Work"
    assert Section(("Partners", "First"), 0, 1).chapter == "Partners"


def test_a_title_is_found_through_the_breaks_of_the_text_layer() -> None:
    page = "Intro line.\n5.2 Long-term\nmem ory\nText about memory."

    assert title_offset(page, "5.2 Long-term memory") == page.index("5.2")
    assert title_offset(page, "Chapter 5. Long-term memory") == page.index("5.2")
    # A short word in running text is no title.
    assert title_offset(page, "Text") is None
    assert title_offset(page, "Something else") is None


def test_a_running_header_or_footer_is_not_taken_for_the_title() -> None:
    body = "Older text goes on here.\n" * 6
    header = f"Large clamps 41\n{body}Large clamps\nNew text."
    footer = f"Large clamps\n{body}Last line.\nLarge clamps | 41"

    assert title_offset(header, "Large clamps") == header.index("Large clamps\n")
    assert title_offset(footer, "Large clamps", height=0.05) == 0
    # The title itself may be missing from the text layer: then its height decides.
    only_header = f"Large clamps 41\n{body}New text."
    offset = title_offset(only_header, "Large clamps", height=0.6)
    assert offset is not None and 0.4 < offset / len(only_header) < 0.65


def test_pdf_passages_name_their_chapter_and_section(tmp_path: Path) -> None:
    project, _ = _project(tmp_path)

    assert _place_of(project, "iron clamp") == "p. 3, 1 Clamps"
    assert _place_of(project, "the small clamp is".capitalize()) == (
        "p. 3, 1 Clamps > 1.1 Small clamps"
    )
    # The section goes on at the top of the next page, under the running header of another.
    assert _place_of(project, "small clamp again") == "p. 4, 1 Clamps > 1.1 Small clamps"
    assert _place_of(project, "large clamp is") == "p. 4, 1 Clamps > 1.2 Large clamps"
    assert _place_of(project, "glue pot") == "p. 5, 2 Glue"
    assert _place_of(project, "Cover") == "p. 1"

    backend = SQLiteSearchBackend(project)
    hit = backend.search("glue brush").results[0]
    assert hit.citation.endswith(", p. 5, 2 Glue")
    assert (hit.locator.page, hit.locator.chapter, hit.locator.heading) == (
        5,
        "2 Glue",
        "2 Glue",
    )
    assert backend.verify(hit.evidence_id).evidence.citation == hit.citation


def test_a_pdf_without_bookmarks_is_cited_by_page(tmp_path: Path) -> None:
    project, _ = _project(tmp_path, bookmarks=[])

    assert _place_of(project, "glue pot") == "p. 5"
    reader = CorpusReader(project, lambda descriptor: None)  # type: ignore[arg-type,return-value]
    source = reader.sources().split()[0]
    with pytest.raises(CorpusQueryError, match="no table of contents"):
        reader.contents(source)


def test_damaged_bookmarks_cost_the_titles_and_not_the_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from corpusdock import extraction

    path = tmp_path / "workshop.pdf"
    _write_pdf(path, BOOK, BOOKMARKS)
    source = ManifestStore(tmp_path / "project").register([path])[0].source

    def broken(self):  # type: ignore[no-untyped-def]
        raise RecursionError("bookmarks that contain themselves")

    monkeypatch.setattr(extraction.PdfReader, "outline", property(broken))
    artifact = extract_source(source, path, now=lambda: TIMESTAMP)

    assert artifact.status == "complete"
    assert "glue pot" in artifact.text
    assert artifact.metadata["contents"] == []


def test_a_corpus_gains_the_titles_without_cutting_its_books_again(
    tmp_path: Path,
) -> None:
    project, mirror = _project(tmp_path)
    named = _places(project)
    evidence = SQLiteSearchBackend(project).corpus_snapshot().evidence
    source_id = evidence[0].locator.source_id
    # As an earlier version left it.
    path = artifact_path_for(project, source_id)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["parser"]["algorithm_version"] = 1
    del artifact["metadata"]["contents"]
    path.write_text(json.dumps(artifact), encoding="utf-8")
    build_search_index(project)
    assert _place_of(project, "glue pot") == "p. 5"

    config = configure_input_mirror(
        project,
        mirror,
        sentence_processor="rule",
        target_characters=60,
        max_characters=90,
        overlap_sentences=0,
    )
    summary = synchronize_input_mirror(project, config)

    assert (summary.extracted_sources, summary.chunked_sources) == (1, 0)
    assert summary.reused_chunks == 1
    assert _places(project) == named
    assert [
        item.evidence_id for item in SQLiteSearchBackend(project).corpus_snapshot().evidence
    ] == [item.evidence_id for item in evidence]


def test_contents_that_do_not_fit_the_text_are_refused(tmp_path: Path) -> None:
    project, _ = _project(tmp_path)
    source_id = next(iter(ManifestStore(project).load().sources))
    path = artifact_path_for(project, source_id)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["metadata"]["contents"][-1]["end_offset"] += 1
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(RetrievalError, match="does not fit the text"):
        build_search_index(project)


def _reader(project: Path) -> tuple[CorpusReader, str]:
    reader = CorpusReader(project, lambda descriptor: None)  # type: ignore[arg-type,return-value]
    return reader, reader.sources().split()[0]


def test_contents_lists_titles_with_their_passages(tmp_path: Path) -> None:
    reader, source = _reader(_project(tmp_path)[0])

    listing = reader.contents(source).split("\n\n", 1)[1].splitlines()

    assert [line.split(" [")[0] for line in listing] == [
        "(not named in the table of contents) (1)",
        "Part One: Tools (7)",
        "  1 Clamps (4)",
        "    1.1 Small clamps (2)",
        "    1.2 Large clamps (1)",
        "  2 Glue (2)",
    ]
    glue = listing[-1].split("[")[1].rstrip("]")
    assert "glue pot" in reader.section(glue)
    with pytest.raises(CorpusQueryError, match="Nothing is listed under"):
        reader.contents(source, inside="2.2")


def test_a_long_table_opens_one_part_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from corpusdock import mcp_server

    reader, source = _reader(_project(tmp_path)[0])
    monkeypatch.setattr(mcp_server, "MAX_CONTENTS_LINES", 2)

    upper = reader.contents(source)
    assert upper.splitlines()[-1].startswith("Part One: Tools (7) [ev-")
    assert upper.endswith("4 more under #2")

    middle = reader.contents(source, inside="#2").splitlines()
    assert middle[-2].startswith("  1 Clamps (4) [ev-")
    assert middle[-2].endswith("2 more under #2.1")
    assert reader.contents(source, inside="2.1").splitlines()[-1].startswith(
        "  1.2 Large clamps (1)"
    )


def test_a_word_file_is_listed_by_its_marked_headings(tmp_path: Path) -> None:
    def paragraph(text: str, style: str = "") -> str:
        mark = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        return f"<w:p>{mark}<w:r><w:t>{text}</w:t></w:r></w:p>"

    body = "".join(
        [
            paragraph("Clamps", "Heading1"),
            paragraph(_sentence("iron clamp")),
            paragraph("Small clamps", "Heading2"),
            paragraph(_sentence("small clamp")),
            paragraph("Glue", "Heading1"),
            paragraph(_sentence("glue pot")),
        ]
    )
    mirror, project = tmp_path / "input", tmp_path / "project"
    mirror.mkdir()
    with zipfile.ZipFile(mirror / "workshop.docx", "w") as archive:
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/'
            f'2006/main"><w:body>{body}</w:body></w:document>',
        )
    ManifestStore(project).initialize()
    config = configure_input_mirror(project, mirror, sentence_processor="rule")
    synchronize_input_mirror(project, config)
    reader, source = _reader(project)

    listing = reader.contents(source).split("\n\n", 1)[1].splitlines()

    assert [line.split(" (")[0] for line in listing] == [
        "Clamps",
        "  Small clamps",
        "Glue",
    ]
    small = reader.section(listing[1].split("[")[1].rstrip("]"))
    assert "small clamp is" in small and "iron clamp" not in small


def test_a_section_is_read_whole_and_in_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from corpusdock import mcp_server

    project, _ = _project(tmp_path)
    reader, _ = _reader(project)
    passages = SQLiteSearchBackend(project).corpus_snapshot().evidence
    later = next(item for item in passages if "small clamp again" in item.excerpt)

    whole = reader.section(later.evidence_id[:15])
    assert whole.index("The small clamp is") < whole.index("small clamp again")
    assert "iron clamp" not in whole and "large clamp is" not in whole
    assert whole.splitlines()[0].endswith("1 Clamps > 1.1 Small clamps")
    assert "Next: 1.2 Large clamps [ev-" in whole

    monkeypatch.setattr(mcp_server, "SECTION_PASSAGES", 1)
    assert "Part 1 of 2" in reader.section(later.evidence_id)
    assert "small clamp again" in reader.section(later.evidence_id, part=2)
    with pytest.raises(CorpusQueryError, match="2 part"):
        reader.section(later.evidence_id, part=3)
    cover = next(item for item in passages if "Cover" in item.excerpt)
    with pytest.raises(CorpusQueryError, match="does not name this part"):
        reader.section(cover.evidence_id)
