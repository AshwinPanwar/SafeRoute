"""Reads PDFs in a separate process.

pypdf keeps everything it parses in memory and cannot be interrupted, so a small hostile file could
exhaust the server's memory or hold up the queue for hours. The operating system limits a child
process instead: whatever the file does, only that process ends and only that document fails.
"""

import asyncio
import contextlib
import json
import resource
import sys
from pathlib import Path

from app.rag.extraction import PDF, DocumentError, ExtractedText, extract

MAX_SECONDS = 60.0
# Address space, several times what 500 dense pages need.
MAX_MEMORY_BYTES = 256 * 1024 * 1024

_BACKEND = Path(__file__).parents[2]


async def extract_pdf(data: bytes) -> ExtractedText:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "app.rag.pdf",
        str(MAX_MEMORY_BYTES),
        cwd=_BACKEND,
        env={},  # the provider keys are none of its business
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(MAX_SECONDS):
            output, _ = await process.communicate(data)
    except TimeoutError:
        raise DocumentError("The PDF took too long to read.") from None
    finally:  # also when the server stops
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode != 0:
        raise DocumentError("The PDF is too complex to read.")
    result = json.loads(output)
    if "error" in result:
        raise DocumentError(result["error"])
    return ExtractedText(result["text"], tuple(result["page_starts"]))


def _child(max_memory: int) -> None:
    with contextlib.suppress(ValueError, OSError):  # macOS does not support this limit
        resource.setrlimit(resource.RLIMIT_AS, (max_memory, max_memory))
    with contextlib.suppress(OSError):  # if the whole machine runs out, Linux ends this one first
        Path("/proc/self/oom_score_adj").write_text("1000")
    try:
        document = extract(PDF, sys.stdin.buffer.read())
        result = {"text": document.text, "page_starts": document.page_starts}
    except DocumentError as exc:
        result = {"error": str(exc)}
    sys.stdout.buffer.write(json.dumps(result).encode())


if __name__ == "__main__":
    _child(int(sys.argv[1]))
