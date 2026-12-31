import pytest

from app.rag import extraction
from app.rag.extraction import (
    MARKDOWN,
    PDF,
    PLAIN,
    DocumentError,
    ExtractedText,
    UnsupportedFileError,
    clean_filename,
    detect_type,
    extract,
)
from tests.rag.helpers import encrypt_pdf, make_pdf, make_pdf_with_stream


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\notes.md", "notes.md"),
        ("a\x00b\nc.md", "abc.md"),
        ("invoice\u202efdp.md", "invoicefdp.md"),  # right-to-left override
        ("..", "document"),
        ("", "document"),
        (None, "document"),
        ("\ud800.txt", "txt"),
        ("x" * 300 + ".pdf", "x" * 196 + ".pdf"),
    ],
)
def test_clean_filename(raw, expected):
    assert clean_filename(raw) == expected


def test_type_needs_extension_and_content_to_agree():
    pdf = make_pdf(["hello"])
    assert detect_type("a.PDF", pdf) == PDF
    assert detect_type("a.md", b"# hi") == MARKDOWN
    assert detect_type("a.txt", "caf\u00e9".encode()) == PLAIN
    for name, data in [
        ("a.pdf", b"just text"),
        ("a.md", pdf),
        ("a.md", b"\xef\xbb\xbf\n" + pdf),
        ("a.txt", b"\x89PNG\r\n\x1a\n\x00\x00"),
        ("a.txt", b"abc\x00def"),
        ("a.txt", b"caf\xe9"),
        ("a.exe", b"text"),
        ("noextension", b"text"),
    ]:
        with pytest.raises(UnsupportedFileError):
            detect_type(name, data)


def test_a_note_about_pdfs_is_not_a_pdf():
    note = b"# PDF format\n\nA file starts with `%PDF-1.7`."
    assert detect_type("note.md", note) == MARKDOWN


def test_text_is_normalised():
    result = extract(PLAIN, "\ufeffERR\u20114012\r\nof\ufb01ce\r\n".encode())
    assert result.text == "ERR-4012\noffice\n"
    assert extract(PLAIN, "hi there".encode("utf-16")).text == "hi there"
    assert extract(PLAIN, b"a" + b" " * 100_000 + b"b").text == "a b"


def test_pdf_pages():
    result = extract(PDF, make_pdf(["First page text", "", "Third page text"]))
    assert result.page_count == 3
    first, third = result.text.index("First"), result.text.index("Third")
    assert result.page_for(first, first + 5) == 1
    assert result.page_for(third, third + 5) == 3


def test_page_with_most_of_the_text_wins():
    document = ExtractedText("a" * 10 + "b" * 30, (0, 10))
    assert document.page_for(5, 30) == 2
    assert document.page_for(0, 12) == 1
    assert document.page_for(39, 40) == 2


def test_pdf_failures_have_clear_messages():
    pdf = make_pdf(["secret plans"])
    with pytest.raises(DocumentError, match="password protected"):
        extract(PDF, encrypt_pdf(pdf, "pw"))
    with pytest.raises(DocumentError, match="no text layer"):
        extract(PDF, make_pdf(["", ""]))
    with pytest.raises(DocumentError, match="corrupt"):
        extract(PDF, b"%PDF-1.7\n" + b"garbage " * 50)
    with pytest.raises(DocumentError, match="corrupt"):
        extract(PDF, pdf[: len(pdf) // 3])


def test_pdf_with_empty_password_opens():
    assert "secret plans" in extract(PDF, encrypt_pdf(make_pdf(["secret plans"]), "")).text


def test_caps(monkeypatch):
    monkeypatch.setattr(extraction, "MAX_PAGES", 2)
    with pytest.raises(DocumentError, match="more than 2 pages"):
        extract(PDF, make_pdf(["a", "b", "c"]))
    monkeypatch.setattr(extraction, "MAX_CHARS", 10)
    with pytest.raises(DocumentError, match="longer than 10"):
        extract(PLAIN, b"x" * 11)
    with pytest.raises(DocumentError, match="longer than 10"):
        extract(PDF, make_pdf(["more than ten characters"]))


def test_decompression_bomb_is_rejected():
    """A 100 kB file whose page expands to 100 MB."""
    bomb = make_pdf_with_stream(b" " * 100_000_000)
    assert len(bomb) < 200_000
    with pytest.raises(DocumentError, match="expands to more data"):
        extract(PDF, bomb)


def test_empty_text_is_rejected():
    with pytest.raises(DocumentError, match="no text"):
        extract(MARKDOWN, b" \n\n ")
