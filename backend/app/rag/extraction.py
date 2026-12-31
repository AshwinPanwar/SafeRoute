"""Turns uploaded bytes into plain text with page positions.

Uploads are untrusted: the type is decided from the content, and pages, characters and decompressed
bytes are capped. That does not bound the work a PDF can cause, so `pdf.py` runs this module in a
separate process for PDFs.
"""

import io
import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import PurePosixPath

from pypdf import PdfReader, apply_configuration
from pypdf.errors import DependencyError, LimitReachedError

PDF = "application/pdf"
MARKDOWN = "text/markdown"
PLAIN = "text/plain"

MAX_PAGES = 500
MAX_CHARS = 1_000_000
MAX_STREAM_BYTES = 20_000_000

_EXTENSIONS = {".pdf": PDF, ".md": MARKDOWN, ".markdown": MARKDOWN, ".txt": PLAIN}
_PAGE_SEPARATOR = "\n\n"
_LONG_BLANK = re.compile(r"\s{200,}")

# PDFs often use look-alike characters that would stop an exact search for "ERR-4012" or "file"
# from matching: non-breaking and Unicode hyphens, no-break spaces and ligatures.
_LOOKALIKES = str.maketrans(
    {
        "\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " ",
        "\u00ad": None, "\u200b": None, "\ufeff": None, "\x00": None,
        "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
    }
)  # fmt: skip


class UnsupportedFileError(ValueError):
    """The upload is not a type SafeRoute accepts. The message is safe to show to the user."""


class DocumentError(ValueError):
    """The document cannot be processed. The message is safe to show to the user."""


@dataclass(frozen=True)
class ExtractedText:
    text: str
    page_starts: tuple[int, ...] = ()  # offset of each page's first character; empty without pages

    @property
    def page_count(self) -> int | None:
        return len(self.page_starts) or None

    def page_for(self, start: int, end: int) -> int | None:
        """The 1-based page holding most of `text[start:end]`; the earlier page wins a tie."""
        if not self.page_starts:
            return None
        first = bisect_right(self.page_starts, start) - 1
        last = bisect_right(self.page_starts, max(start, end - 1)) - 1
        edges = [*self.page_starts, len(self.text)]
        return 1 + max(
            range(first, last + 1),
            key=lambda page: min(end, edges[page + 1]) - max(start, edges[page]),
        )


def clean_filename(filename: str | None) -> str:
    """The base name without path parts or control characters, at most 200 characters."""
    name = (filename or "").encode("utf-8", "ignore").decode().replace("\\", "/")
    # "C" covers control characters and the direction overrides used to disguise extensions.
    name = "".join(c for c in name if not unicodedata.category(c).startswith("C"))
    name = PurePosixPath(name).name.strip(" .")
    if not name:
        return "document"
    if len(name) > 200:
        suffix = PurePosixPath(name).suffix[:20]
        name = name[: 200 - len(suffix)] + suffix
    return name


def detect_type(filename: str, data: bytes) -> str:
    """Return the content type, requiring the extension and the content to agree."""
    expected = _EXTENSIONS.get(PurePosixPath(filename).suffix.lower())
    if expected is None:
        raise UnsupportedFileError("Only PDF, Markdown and plain text files are supported.")
    if expected == PDF:
        if b"%PDF-" not in data[:1024]:  # readers accept some junk before the header
            raise UnsupportedFileError("This file has a .pdf extension but is not a PDF.")
        return PDF
    if data.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"%PDF-"):
        raise UnsupportedFileError("This file is a PDF. Rename it with a .pdf extension.")
    _decode(data)
    return expected


def extract(content_type: str, data: bytes) -> ExtractedText:
    """Blocking and CPU-heavy: call it from a worker thread, or `pdf.extract_pdf` for a PDF."""
    result = _extract_pdf(data) if content_type == PDF else ExtractedText(_clean(_decode(data)))
    if not result.text.strip():
        raise DocumentError("The document contains no text.")
    if len(result.text) > MAX_CHARS:
        raise DocumentError(f"The document is longer than {MAX_CHARS:,} characters.")
    return result


def _decode(data: bytes) -> str:
    utf16 = data.startswith((b"\xff\xfe", b"\xfe\xff"))
    try:
        text = data.decode("utf-16" if utf16 else "utf-8-sig")
    except UnicodeDecodeError:
        raise UnsupportedFileError("Text files must be UTF-8 encoded.") from None
    if "\x00" in text:  # valid UTF-8, but a sign of binary data, and PostgreSQL cannot store it
        raise UnsupportedFileError("This file contains binary data, not text.")
    return text


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(_LOOKALIKES)
    # Whitespace costs no tokens, so a long run would make a chunk of unbounded length.
    text = _LONG_BLANK.sub(lambda m: "\n\n" if "\n" in m.group() else " ", text)
    # Extracted PDF text can contain lone surrogates, which cannot be stored as UTF-8.
    return text.encode("utf-8", "ignore").decode()


def _extract_pdf(data: bytes) -> ExtractedText:
    parts: list[str] = []
    starts: list[int] = []
    length = 0
    try:
        with apply_configuration(
            zlib_maximum_output_length=MAX_STREAM_BYTES,
            lzw_maximum_output_length=MAX_STREAM_BYTES,
            run_length_maximum_output_length=MAX_STREAM_BYTES,
            array_based_stream_maximum_output_length=MAX_STREAM_BYTES,
        ):
            reader = PdfReader(io.BytesIO(data))
            # Some PDFs restrict editing but open with an empty password.
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentError("This PDF is password protected. Remove the password first.")
            if len(reader.pages) > MAX_PAGES:
                raise DocumentError(f"The PDF has more than {MAX_PAGES} pages.")
            for page in reader.pages:
                # extract_text() hides decompression errors and returns nothing, which would leave a
                # page silently missing. Decoding first makes the same error visible.
                if (contents := page.get_contents()) is not None:
                    contents.get_data()
                text = _clean(page.extract_text() or "").strip()
                starts.append(length)
                parts.append(text)
                length += len(text) + len(_PAGE_SEPARATOR)
                if length > MAX_CHARS:
                    raise DocumentError(f"The document is longer than {MAX_CHARS:,} characters.")
    except DocumentError:
        raise
    except DependencyError:
        raise DocumentError("This PDF is encrypted. Remove the protection first.") from None
    except LimitReachedError:
        raise DocumentError("The PDF expands to more data than is allowed.") from None
    except (MemoryError, RecursionError):
        raise DocumentError("The PDF is too complex to read.") from None
    except Exception as exc:  # pypdf raises many built-in errors on malformed input
        raise DocumentError("The PDF is corrupt or cannot be read.") from exc
    text = _PAGE_SEPARATOR.join(parts)
    if not re.search(r"\w", text):
        raise DocumentError("The PDF has no text layer. Scanned documents need OCR first.")
    return ExtractedText(text, tuple(starts))
