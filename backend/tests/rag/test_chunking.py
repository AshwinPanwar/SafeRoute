import random

import pytest

from app.config import Settings
from app.rag.chunking import approximate_token_counts, chunk_document
from app.rag.embeddings import FastEmbedEmbedder
from app.rag.extraction import MARKDOWN, PLAIN, ExtractedText


def words(texts: list[str]) -> list[int]:
    return [1] * len(texts)


def split(text, target=50, overlap=10, kind=MARKDOWN, count=words, pages=()):
    chunks = chunk_document(
        ExtractedText(text, pages),
        kind,
        count_tokens=count,
        target_tokens=target,
        overlap_tokens=overlap,
    )
    for chunk in chunks:
        assert text[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.text == chunk.text.strip()
        assert chunk.token_count <= target
    covered = 0
    for chunk in chunks:  # nothing but whitespace may be lost between chunks
        assert not text[covered : chunk.char_start].strip()
        assert chunk.char_end > covered
        covered = chunk.char_end
    assert not text[covered:].strip()
    return chunks


def sentence(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n - 1)) + "."


def test_headings_start_new_chunks_and_are_recorded():
    text = f"# Guide\n\n## Setup ##\n\n{sentence(10)}\n\n## Use\n\n{sentence(10)}\n\n# End\nBye."
    chunks = split(text)
    assert [c.heading for c in chunks] == ["Guide > Setup", "Guide > Use", "End"]
    assert chunks[0].text.startswith("# Guide\n\n## Setup")


def test_paragraphs_are_kept_whole_when_they_fit():
    paragraphs = [sentence(18, f"p{i}x") for i in range(5)]
    chunks = split("\n\n".join(paragraphs), overlap=0, kind=PLAIN)
    assert [c.text for c in chunks] == [
        "\n\n".join(paragraphs[:2]),
        "\n\n".join(paragraphs[2:4]),
        paragraphs[4],
    ]


def test_overlap_repeats_whole_sentences():
    text = " ".join(sentence(8, f"s{i}x") for i in range(20))
    chunks = split(text, target=50, overlap=12)
    assert len(chunks) > 2
    for previous, following in zip(chunks, chunks[1:], strict=False):
        shared = previous.char_end - following.char_start
        assert shared > 0
        assert words_in(text[following.char_start : previous.char_end]) <= 12
        assert text[following.char_start - 2 : following.char_start] == ". "


def words_in(text: str) -> int:
    return len(text.split())


def test_giant_paragraph_without_sentences_is_cut_between_words():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split(text, kind=PLAIN)
    assert all(set(c.text.split()) <= set(text.split()) for c in chunks)


def test_giant_word_does_not_become_a_giant_chunk():
    chunks = split("intro words. " + "QUJD" * 1000 + " outro.", target=200, overlap=20)
    assert max(len(c.text) for c in chunks) <= 220


@pytest.mark.parametrize("opening", ["```python", "~~~"])
def test_code_block_that_fits_is_not_cut(opening):
    fence = opening[:3]
    code = f"{opening}\n# not a heading\n\n" + "\n".join(f"x{i} = {i}" for i in range(12))
    code += f"\n{fence}"
    chunks = split(f"# T\n\n{sentence(30)}\n\n{code}\n\n{sentence(30)}")
    assert sum(code in c.text for c in chunks) == 1
    assert {c.heading for c in chunks} == {"T"}


def test_table_that_fits_is_not_cut_even_after_a_short_paragraph():
    table = "| Code | Fix |\n|---|---|\n" + "\n".join(f"| E{i} | go |" for i in range(6))
    chunks = split(f"{sentence(5)}\n\n{table}\n\n{sentence(20)}")
    assert sum(table in c.text for c in chunks) == 1


def test_oversized_code_is_cut_at_line_ends():
    lines = [f"call{i} ( a , b )" for i in range(40)]
    chunks = split("```\n" + "\n".join(lines) + "\n```", overlap=0)
    for chunk in chunks:
        assert all(line in [*lines, "```"] for line in chunk.text.split("\n"))


def test_unclosed_fence_and_odd_input():
    assert len(split("```\ncode\n\n# still code")) == 1
    assert split("# Only a heading")[0].heading == "Only a heading"
    assert split("#\n\ntext")[0].heading is None
    assert split("   \n\n") == []


def test_pages_are_assigned():
    first, second = sentence(40, "a"), sentence(40, "b")
    text = f"{first}\n\n{second}"
    chunks = split(text, overlap=0, kind=PLAIN, pages=(0, len(first) + 2))
    assert [c.page for c in chunks] == [1, 2]


def test_long_blank_heading_line_is_fast():
    split("# a" + " x" * 50_000, target=500, overlap=50)
    split("# a" + " " * 200_000 + "b")


def test_random_documents_keep_every_character_and_the_limit():
    rng = random.Random(7)
    pieces = [
        lambda: sentence(rng.randint(2, 90)),
        lambda: "#" * rng.randint(1, 4) + " Title " + str(rng.random()),
        lambda: "```\n" + "\n".join("a = b ;" for _ in range(rng.randint(1, 30))) + "\n```",
        lambda: "\n".join("| a | b |" for _ in range(rng.randint(1, 20))),
        lambda: "x" * rng.randint(90, 400),
        lambda: "- item one\n- item (two)\n\n\n",
        lambda: '"Quoted." (Aside!) \u65e5\u672c\u8a9e\u3002 \U0001f600',
    ]
    for _ in range(150):
        text = "\n\n".join(rng.choice(pieces)() for _ in range(rng.randint(1, 15)))
        target = rng.choice([20, 50, 120])
        split(text, target, rng.choice([0, 5, target // 2]), rng.choice([MARKDOWN, PLAIN]))


def test_overlap_must_leave_room_for_new_text():
    with pytest.raises(ValueError, match="overlap"):
        split("text", target=10, overlap=6)


def test_approximate_counts():
    assert approximate_token_counts(["a", "abcd", "abcde"]) == [1, 1, 2]


@pytest.mark.parametrize("symbol", ["\u200d", "\u0301", "\x01"])
def test_symbols_the_tokenizer_drops_cannot_make_an_endless_chunk(symbol):
    embedder = FastEmbedEmbedder(Settings(_env_file=None).embedding_model)
    assert embedder.count_tokens([symbol]) == [0]
    chunks = split("refund policy " + symbol * 5000, 500, 50, MARKDOWN, embedder.count_tokens)
    assert max(len(c.text) for c in chunks) < 1000


def test_real_tokenizer_never_truncates_a_chunk():
    """The model silently ignores everything past 512 tokens, so check against its own tokenizer."""
    settings = Settings(_env_file=None)
    embedder = FastEmbedEmbedder(settings.embedding_model)
    rng = random.Random(3)
    alphabet = ["ERR-4012", "retry_max_attempts=5", "na\u00efve", "\u65e5\u672c\u8a9e", "5\u20ac",
                "\U0001f600", "a1b2c3d4e5", "{}[]();", "word", "https://x.example/a?b=c&d",
                "Q" * 99, "k9" * 120, "\u0e2a\u0e27\u0e31\u0e2a", "x\u200dy"]  # fmt: skip
    text = " ".join(rng.choice(alphabet) for _ in range(5000))
    chunks = split(
        text,
        settings.chunk_target_tokens,
        settings.chunk_overlap_tokens,
        PLAIN,
        embedder.count_tokens,
    )
    counts = embedder.count_tokens([c.text for c in chunks])
    assert max(counts) <= embedder.max_input_tokens
    assert max(c.token_count for c in chunks) > 400  # the budget is actually used
