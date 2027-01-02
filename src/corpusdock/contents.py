"""A book's own table of contents, and the part of the text that each entry covers.

The entries come from the bookmarks of a PDF or from the navigation of an EPUB. They name
passages and show how a book is built. They never decide where a passage is cut, so
passage IDs and embeddings do not depend on them.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import re
from typing import Any
import unicodedata


CONTENTS_KEY = "contents"
MAX_TITLE_CHARACTERS = 160
# Some files list their cover and copyright page and nothing after them. The last entry
# would then lend its title to the whole book, so an entry that covers more than half of
# the text names nothing.
MAX_ENTRY_SHARE = 0.5
# A single entry with nearly the whole text under it is the title of the book.
BOOK_TITLE_SHARE = 0.8
# A short title such as "Memory" also stands in running text, so it counts only on a line
# of its own.
MIN_LETTERS_IN_TEXT = 12
# A title on the first or last line of a page may be the running header or footer. It is
# the title itself when the bookmark points to the top of the page, or close to that line.
TOP_OF_PAGE = 0.15
HEADER_DISTANCE = 0.25

_PART = re.compile(r"part\b", re.IGNORECASE)
_NUMBERING = re.compile(
    r"^\s*(?:(?:chapter|part|section|appendix)\s+\w+|[\dA-Z]{1,3}(?:[.\-]\d+)*)[.:)]?\s+",
    re.IGNORECASE,
)
_NUMBER_ONLY = re.compile(
    r"(?:chapter|part|section|appendix)?[\divxlc]*[a-z]?", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class ContentsEntry:
    """One title of the table, under the titles it belongs to, and where its text starts."""

    titles: tuple[str, ...]
    start_offset: int


@dataclass(frozen=True, slots=True)
class Section:
    """A stretch of the extracted text. Without titles, the table does not cover it."""

    titles: tuple[str, ...]
    start_offset: int
    end_offset: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "titles": list(self.titles),
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
        }

    @property
    def chapter(self) -> str | None:
        """Return the outermost title that says more than which part of the book it is."""

        if not self.titles:
            return None
        inner = [title for title in self.titles if not _PART.match(title)]
        return inner[0] if inner else self.titles[0]

    @property
    def heading(self) -> str | None:
        return self.titles[-1] if self.titles else None


def clean_title(value: object) -> str:
    """Return a title on one line, without the control characters that bookmarks carry."""

    text = "".join(
        " " if unicodedata.category(char) in {"Cc", "Zs", "Zl", "Zp"} else char
        for char in str(value or "")
        if unicodedata.category(char) not in {"Cf", "Cs", "Co"}
    )
    text = " ".join(text.split())
    if len(text) <= MAX_TITLE_CHARACTERS:
        return text
    return text[: MAX_TITLE_CHARACTERS - 1].rstrip() + "…"


def nested_titles(levels: Iterable[tuple[int, str]]) -> list[tuple[str, ...]]:
    """Give each title the titles it stands under, from a list in the table's own order."""

    trail: list[tuple[int, str]] = []
    nested: list[tuple[str, ...]] = []
    for level, title in levels:
        trail = [item for item in trail if item[0] < level]
        trail.append((level, title))
        nested.append(tuple(name for _, name in trail))
    return nested


def sections_from(entries: Iterable[ContentsEntry], text_length: int) -> tuple[Section, ...]:
    """Divide the whole text among the entries of a table of contents."""

    ordered = sorted(
        (
            entry
            for entry in entries
            if entry.titles and 0 <= entry.start_offset < text_length
        ),
        key=lambda entry: entry.start_offset,
    )
    if not ordered:
        return ()
    ends = [entry.start_offset for entry in ordered[1:]] + [text_length]
    spans = [
        Section(entry.titles, entry.start_offset, end)
        for entry, end in zip(ordered, ends, strict=True)
        # Where a chapter and its first section start together, the section has the text.
        if end > entry.start_offset
    ]
    if spans[0].start_offset > 0:
        spans.insert(0, Section((), 0, spans[0].start_offset))
    sections = tuple(
        Section((), span.start_offset, span.end_offset)
        if span.end_offset - span.start_offset > text_length * MAX_ENTRY_SHARE
        else span
        for span in _without_book_title(spans, text_length)
    )
    return sections if any(section.titles for section in sections) else ()


def _without_book_title(spans: Sequence[Section], text_length: int) -> list[Section]:
    covered: dict[str, int] = {}
    for span in spans:
        if len(span.titles) > 1:
            size = span.end_offset - span.start_offset
            covered[span.titles[0]] = covered.get(span.titles[0], 0) + size
    book = {
        title
        for title, size in covered.items()
        if size >= text_length * BOOK_TITLE_SHARE and not _PART.match(title)
    }
    return [
        Section(span.titles[1:], span.start_offset, span.end_offset)
        if len(span.titles) > 1 and span.titles[0] in book
        else span
        for span in spans
    ]


def sections_from_metadata(metadata: dict[str, Any], text_length: int) -> tuple[Section, ...]:
    """Read back the sections that extraction stored, and check that they fit the text."""

    raw = metadata.get(CONTENTS_KEY, [])
    if not isinstance(raw, list):
        raise ValueError("The table of contents must be an array.")
    sections: list[Section] = []
    position = 0
    for item in raw:
        titles = item.get("titles") if isinstance(item, dict) else None
        start = item.get("start_offset") if isinstance(item, dict) else None
        end = item.get("end_offset") if isinstance(item, dict) else None
        if (
            not isinstance(titles, list)
            or any(not isinstance(title, str) or not title for title in titles)
            or type(start) is not int
            or type(end) is not int
            or start != position
            or not start < end <= text_length
        ):
            raise ValueError("A section of the table of contents does not fit the text.")
        sections.append(Section(tuple(titles), start, end))
        position = end
    if sections and position != text_length:
        raise ValueError("The table of contents does not reach the end of the text.")
    return tuple(sections)


def section_of(sections: Sequence[Section], start: int, end: int) -> Section | None:
    """Return the section that holds most of a stretch of text, the first one on a tie."""

    if not sections:
        return None
    index = bisect_right(sections, start, key=lambda section: section.start_offset)
    index = max(0, index - 1)
    best, most = sections[index], 0
    for section in sections[index:]:
        if section.start_offset >= end:
            break
        shared = min(end, section.end_offset) - max(start, section.start_offset)
        if shared > most:
            best, most = section, shared
    return best


def place_in(chapter: str | None, heading: str | None) -> str | None:
    """Name a place by its chapter and its section, and say nothing twice."""

    if not chapter or not heading:
        return chapter or heading
    outer, inner = _letters(chapter)[0], _letters(heading)[0]
    if inner in outer:
        return chapter
    if outer in inner:
        return heading
    return f"{chapter} > {heading}"


def title_offset(
    page: str, title: str, *, after: int = 0, height: float | None = None
) -> int | None:
    """Return where a title stands in the text of its page, or None when it is not shown.

    The text layer of a PDF breaks lines and spaces letters in its own way, so letters and
    digits alone are compared. `height` is how far down the page the bookmark points, from
    0 to 1. It tells a title from a running header or footer that repeats it, and stands
    in for a title that the text layer does not hold.
    """

    letters, places = _letters(page)
    first_line_end = page.find("\n", len(page) - len(page.lstrip()))
    last_line = page.rstrip().rfind("\n") + 1
    alone: list[int] = []
    in_text: list[int] = []
    for needle in dict.fromkeys(
        (_letters(title)[0], _letters(_NUMBERING.sub("", title, count=1))[0])
    ):
        found = letters.find(needle) if len(needle) >= 3 else -1
        while found >= 0:
            start, last = places[found], places[found + len(needle) - 1]
            line = page.rfind("\n", 0, start) + 1
            line_end = page.find("\n", last)
            rest = page[last + 1 : line_end if line_end >= 0 else len(page)]
            if start >= after:
                if _NUMBER_ONLY.fullmatch(_letters(page[line:start])[0]) and not any(
                    map(str.isalpha, rest)
                ):
                    alone.append(max(line, after))
                elif len(needle) >= MIN_LETTERS_IN_TEXT:
                    in_text.append(start)
            found = letters.find(needle, found + 1)
        if alone:
            break
    top = [place for place in alone if place < first_line_end]
    bottom = [place for place in alone if place >= last_line > first_line_end]
    body = [place for place in alone if place not in top and place not in bottom]
    if height is None:
        found_at = body or alone or in_text
        return found_at[0] if found_at else None

    def distance(place: int) -> float:
        return abs(place / max(1, len(page)) - height)

    if top and height <= TOP_OF_PAGE:
        return top[0]
    near = [place for place in top + bottom if distance(place) <= HEADER_DISTANCE]
    found_at = body or near or in_text
    if found_at:
        return min(found_at, key=distance)
    estimate = page.rfind("\n", 0, int(height * len(page))) + 1
    return max(after, estimate) if page.strip() else None


def _letters(text: str) -> tuple[str, list[int]]:
    """Return the letters and digits of a text in lower case, each with its position."""

    letters: list[str] = []
    places: list[int] = []
    for position, char in enumerate(text):
        for plain in unicodedata.normalize("NFKC", char).casefold():
            if plain.isalnum():
                letters.append(plain)
                places.append(position)
    return "".join(letters), places


__all__ = [
    "CONTENTS_KEY",
    "ContentsEntry",
    "Section",
    "clean_title",
    "nested_titles",
    "place_in",
    "section_of",
    "sections_from",
    "sections_from_metadata",
    "title_offset",
]
