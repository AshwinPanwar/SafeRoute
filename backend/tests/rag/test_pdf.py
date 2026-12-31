"""PDFs are read in a process that can be limited and killed."""

import asyncio
import os

import pytest

from app.rag import pdf
from app.rag.extraction import DocumentError
from app.rag.pdf import extract_pdf
from tests.rag.helpers import make_pdf, make_pdf_with_stream


@pytest.fixture
def children(monkeypatch):
    """The processes that `extract_pdf` starts."""
    started = []
    create = asyncio.create_subprocess_exec

    async def record(*args, **kwargs):
        started.append((await create(*args, **kwargs), kwargs))
        return started[-1][0]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
    return started


def assert_gone(process):
    with pytest.raises(ProcessLookupError):
        os.kill(process.pid, 0)


async def test_text_and_pages_come_back(children, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    result = await extract_pdf(make_pdf(["First 世", "Second"]))
    assert result.text.startswith("First") and result.page_count == 2
    [(process, options)] = children
    assert options["env"] == {}
    assert_gone(process)


async def test_reasons_come_back():
    with pytest.raises(DocumentError, match="no text layer"):
        await extract_pdf(make_pdf([""]))


async def test_a_file_that_needs_too_much_memory_fails_alone():
    """5 kB of compressed operators that would take about 500 MB once parsed."""
    bomb = make_pdf_with_stream(b"BT /F1 9 Tf (hi)Tj ET " + b"q\n" * 1_900_000)
    assert len(bomb) < 10_000
    with pytest.raises(DocumentError, match="too complex"):
        await extract_pdf(bomb)


async def test_a_slow_page_is_stopped(children, monkeypatch):
    monkeypatch.setattr(pdf, "MAX_SECONDS", 0.001)
    with pytest.raises(DocumentError, match="too long to read"):
        await extract_pdf(make_pdf(["a"]))
    assert_gone(children[0][0])


async def test_a_shutdown_stops_the_process(children):
    slow = make_pdf_with_stream(b"BT /F1 9 Tf " + b"0 0 Td () Tj " * 300_000 + b"ET")
    task = asyncio.create_task(extract_pdf(slow))
    async with asyncio.timeout(5):
        while not children:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.wait({task})
    assert task.cancelled()
    assert_gone(children[0][0])
