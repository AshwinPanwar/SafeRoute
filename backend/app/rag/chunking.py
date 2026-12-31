"""Structure-aware chunking.

Every chunk is an exact slice of the extracted text, so its offsets can always be checked against
the source. Cuts are made at the best boundary that fits: heading, then paragraph, then sentence
or line, then word.
"""

import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from itertools import accumulate

from app.rag.extraction import MARKDOWN, ExtractedText

TokenCounter = Callable[[list[str]], list[int]]

# A paragraph boundary is only worth taking if the chunk would be at least this full.
_MIN_FILL = 0.25
# WordPiece turns any word over 100 characters into a single [UNK]. Counting such a word (a base64
# blob, for example) as one token would produce enormous chunks, so it is split by character.
_MAX_WORD_CHARS = 100
_MAX_HEADING_CHARS = 200

_WORD = re.compile(r"\w+|[^\w\s]")
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")
_HEADING = re.compile(r" {0,3}(#{1,6})[ \t]+(.*)")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")


@dataclass(frozen=True)
class Chunk:
    text: str
    char_start: int
    char_end: int
    token_count: int
    page: int | None
    heading: str | None


@dataclass(frozen=True)
class _Block:
    start: int
    end: int
    heading: str | None
    atomic: bool = False  # a fenced code block or a table
    is_heading: bool = False


def approximate_token_counts(words: list[str]) -> list[int]:
    """For embedders without a local tokenizer: about four characters per token."""
    return [math.ceil(len(word) / 4) for word in words]


def chunk_document(
    document: ExtractedText,
    content_type: str,
    *,
    count_tokens: TokenCounter,
    target_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    if not 0 <= overlap_tokens <= target_tokens // 2:
        raise ValueError("The overlap must be at most half of the chunk size.")
    text = document.text
    words = _WordIndex(text, count_tokens)
    splitter = _Splitter(text, words, target_tokens, overlap_tokens)
    blocks = _markdown_blocks(text) if content_type == MARKDOWN else _paragraphs(text)
    chunks = []
    for section in _sections(blocks):
        for start, end in splitter.split(section):
            chunks.append(
                Chunk(
                    text=text[start:end],
                    char_start=start,
                    char_end=end,
                    token_count=words.tokens(start, end),
                    page=document.page_for(start, end),
                    heading=section.heading,
                )
            )
    return chunks


class _WordIndex:
    """Token counts for any slice of the text that starts and ends between words.

    BERT-style tokenizers never form a token across whitespace or punctuation, so the count for a
    slice is the sum of the counts of its words.
    """

    def __init__(self, text: str, count_tokens: TokenCounter) -> None:
        spans = [match.span() for match in _WORD.finditer(text)]
        unique = list({text[s:e] for s, e in spans if e - s <= _MAX_WORD_CHARS})
        counts = dict(zip(unique, count_tokens(unique), strict=True)) if unique else {}
        self.starts: list[int] = []
        self.ends: list[int] = []
        weights: list[int] = []
        for start, end in spans:
            if end - start > _MAX_WORD_CHARS:
                self.starts.extend(range(start, end))
                self.ends.extend(range(start + 1, end + 1))
                weights.extend([1] * (end - start))
            else:
                self.starts.append(start)
                self.ends.append(end)
                # Tokenizers drop some symbols, such as joiners. A run of them would otherwise cost
                # nothing and produce a chunk of unbounded length.
                weights.append(max(1, counts[text[start:end]]))
        self._totals = [0, *accumulate(weights)]

    def tokens(self, start: int, end: int) -> int:
        return self._totals[bisect_right(self.ends, end)] - self._totals[self._first(start)]

    def furthest_end(self, start: int, budget: int) -> int:
        """End of the last word that keeps `text[start:end]` within `budget` tokens."""
        first = self._first(start)
        last = bisect_right(self._totals, self._totals[first] + budget) - 1
        return self.ends[max(first, last - 1)]  # always make progress by at least one word

    def overlap_start(self, end: int, budget: int) -> int:
        """Start of the earliest word such that `text[start:end]` is within `budget` tokens."""
        last = bisect_right(self.ends, end)
        first = bisect_left(self._totals, self._totals[last] - budget)
        return self.starts[first] if first < last else end

    def _first(self, start: int) -> int:
        return bisect_left(self.starts, start)


class _Section:
    """The blocks under one heading, with fast lookup by position."""

    def __init__(self, blocks: list[_Block]) -> None:
        self.start = blocks[0].start
        self.end = blocks[-1].end
        self.heading = blocks[-1].heading
        self._blocks = blocks
        self._starts = [block.start for block in blocks]
        # A heading must stay with what follows it, so the end of a heading is not a boundary.
        self._ends = [block.end for block in blocks if not block.is_heading]

    def last_boundary(self, after: int, limit: int) -> int | None:
        """The last end of a block in (after, limit]."""
        i = bisect_right(self._ends, limit) - 1
        return self._ends[i] if i >= 0 and self._ends[i] > after else None

    def block_at(self, position: int) -> _Block:
        """The block that contains `position`, or the last one that starts before it."""
        return self._blocks[max(0, bisect_right(self._starts, position) - 1)]


class _Splitter:
    """Cuts a section into overlapping spans of at most `target` tokens."""

    def __init__(self, text: str, words: _WordIndex, target: int, overlap: int) -> None:
        self._text = text
        self._words = words
        self._target = target
        self._overlap = overlap

    def split(self, section: _Section) -> list[tuple[int, int]]:
        words = self._words
        spans: list[tuple[int, int]] = []
        # `covered` is where new text begins; anything between `start` and it is overlap.
        start = covered = section.start
        while words.tokens(start, section.end) > self._target:
            limit = words.furthest_end(start, self._target)
            if limit <= covered:  # one very long word does not fit next to the overlap
                start = covered
                limit = words.furthest_end(start, self._target)
            cut = self._best_cut(section, start, covered, limit)
            spans.append((start, cut))
            covered = self._skip_space(cut)
            if covered >= section.end:
                return spans
            start = self._next_start(section, start, cut, covered)
        spans.append((start, section.end))
        return spans

    def _best_cut(self, section: _Section, start: int, covered: int, limit: int) -> int:
        """The best end position in (covered, limit]."""
        text = self._text
        minimum = max(covered + 1, self._words.furthest_end(start, int(self._target * _MIN_FILL)))
        boundary = section.last_boundary(covered, limit)
        block = section.block_at(limit)
        # Keep code and tables whole when they fit in a chunk, even if this one ends up small.
        if boundary is not None and (boundary >= minimum or self._fits_whole(block)):
            return boundary
        # Searching up to limit + 1 lets the separator itself sit just after the last word.
        if block.atomic:
            line_end = text.rfind("\n", minimum, limit + 1)
            return line_end if line_end != -1 else limit
        cut = limit
        for match in _SENTENCE_END.finditer(text, minimum, limit + 1):
            cut = match.start() + len(match.group().rstrip())  # keep a closing quote or bracket
        return cut

    def _next_start(self, section: _Section, previous: int, cut: int, covered: int) -> int:
        """Up to `overlap` tokens before the cut, at a sentence or line start if there is one."""
        following = section.block_at(covered)
        if following.start == covered and self._fits_whole(following):
            size = self._words.tokens(following.start, following.end)
            if size + self._overlap > self._target:
                return covered  # the overlap would push this code or table over the limit
        earliest = self._words.overlap_start(cut, self._overlap)
        if earliest >= cut or earliest <= previous:
            return covered  # no overlap requested, or it would repeat the whole previous chunk
        for match in _SENTENCE_END.finditer(self._text, earliest, cut):
            if match.end() < cut:
                return match.end()
        return earliest

    def _fits_whole(self, block: _Block) -> bool:
        return block.atomic and self._words.tokens(block.start, block.end) <= self._target

    def _skip_space(self, position: int) -> int:
        while position < len(self._text) and self._text[position].isspace():
            position += 1
        return position


def _sections(blocks: list[_Block]) -> list[_Section]:
    """Group blocks under one heading. A heading without a body joins the section after it."""
    groups: list[list[_Block]] = []
    for block in blocks:
        # Within a group headings come first, so the last block shows whether it has a body yet.
        if not groups or (block.is_heading and not groups[-1][-1].is_heading):
            groups.append([])
        groups[-1].append(block)
    return [_Section(group) for group in groups]


def _paragraphs(text: str) -> list[_Block]:
    return [
        _Block(m.start(), m.end(), None)
        for m in re.finditer(r"\S(?:.*?\S)?(?=[ \t]*\n[ \t]*\n|\s*\Z)", text, re.DOTALL)
    ]


def _markdown_blocks(text: str) -> list[_Block]:
    blocks: list[_Block] = []
    path: list[tuple[int, str]] = []
    lines = [(m.start(), m.group().rstrip()) for m in re.finditer(r".*\n|.+\Z", text)]

    def heading() -> str | None:
        return " > ".join(title for _, title in path) or None

    def add(first: int, last: int, **kind: bool) -> None:
        start, line = lines[first]
        start += len(line) - len(line.lstrip())
        end = lines[last][0] + len(lines[last][1])
        blocks.append(_Block(start, end, heading(), **kind))

    i = 0
    while i < len(lines):
        line = lines[i][1]
        first = i
        if not line.strip():
            i += 1
        elif match := _HEADING.match(line):
            level = len(match[1])
            title = match[2].rstrip("# \t")[:_MAX_HEADING_CHARS]
            path = [entry for entry in path if entry[0] < level] + (
                [(level, title)] if title else []
            )
            add(i, i, is_heading=True)
            i += 1
        elif match := _FENCE.match(line):
            closing = re.compile(rf" {{0,3}}{re.escape(match[1][0])}{{{len(match[1])},}}$")
            i += 1
            while i < len(lines) and not closing.match(lines[i][1]):
                i += 1
            last = min(i, len(lines) - 1)  # an unclosed fence runs to the end of the document
            while not lines[last][1].strip():
                last -= 1
            add(first, last, atomic=True)
            i += 1
        else:
            table = line.lstrip().startswith("|")
            while i < len(lines) and _continues(lines[i][1], table):
                i += 1
            add(first, i - 1, atomic=table)
    return blocks


def _continues(line: str, table: bool) -> bool:
    if table:
        return line.lstrip().startswith("|")
    return bool(line.strip()) and not (
        _HEADING.match(line) or _FENCE.match(line) or line.lstrip().startswith("|")
    )
