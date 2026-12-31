"""Simulated providers: failure injection, and a keyless demo of chat, documents and the agent.

`mock-primary` fails on request, per user. `mock-backup` always works. Answers are deterministic,
quote the supplied passages rather than generate text, and always say that they are simulated.
"""

import asyncio
import html
import json
import math
import re
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, get_args
from uuid import UUID

from app.gateway.pricing import estimate_input_tokens, text_tokens
from app.gateway.types import (
    CallContext,
    ChatMessage,
    ChatRequest,
    ErrorKind,
    ProviderChunk,
    ProviderError,
    ToolCallDelta,
    ToolSpec,
    Usage,
)

FailureMode = Literal[
    "none",
    "bad_request",
    "auth",
    "rate_limited",
    "server_error",
    "connection",
    "stall_first_token",
    "stall_mid_stream",
    "disconnect_mid_stream",
]
FAILURE_MODES: tuple[str, ...] = get_args(FailureMode)
FAILING_PROVIDER = "mock-primary"

_IMMEDIATE_FAILURES = {
    "bad_request": ProviderError(ErrorKind.BAD_REQUEST, "Simulated invalid request.", status=400),
    "auth": ProviderError(ErrorKind.AUTH, "Simulated invalid API key.", status=401),
    "rate_limited": ProviderError(
        ErrorKind.RATE_LIMITED, "Simulated rate limit.", status=429, retry_after_s=15
    ),
    "server_error": ProviderError(ErrorKind.SERVER_ERROR, "Simulated outage.", status=503),
    "connection": ProviderError(ErrorKind.CONNECTION, "Simulated connection failure."),
}


class FailureStore:
    """Each user's failure mode. Bounded, because the public demo creates many guest users."""

    def __init__(self, *, max_users: int = 10_000) -> None:
        self._max_users = max_users
        self._modes: OrderedDict[UUID, FailureMode] = OrderedDict()

    def get(self, user_id: UUID | None) -> FailureMode:
        return "none" if user_id is None else self._modes.get(user_id, "none")

    def set(self, user_id: UUID, mode: FailureMode) -> None:
        """Afterwards call `GatewayService.reset_provider`: this counts as a config change."""
        if mode not in FAILURE_MODES:
            raise ValueError(f"Unknown failure mode: {mode}")
        self._modes.pop(user_id, None)
        if mode == "none":
            return
        if len(self._modes) >= self._max_users:
            self._modes.popitem(last=False)
        self._modes[user_id] = mode


class MockAdapter:
    def __init__(
        self,
        name: str,
        *,
        failures: FailureStore,
        model: str | None = None,
        context_window: int = 128_000,
        first_token_delay_s: float = 0.35,
        token_delay_s: float = 0.018,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.name = name
        self.model = model or f"simulated-{name.removeprefix('mock-')}"
        self.context_window = context_window
        # Breaker and cooldown state is per user too, so one visitor's injected failures do not
        # make this provider unavailable to the others.
        self.per_user_state = name == FAILING_PROVIDER
        self._failures = failures
        self._first_token_delay_s = first_token_delay_s
        self._token_delay_s = token_delay_s
        self._sleep = sleep

    async def stream(self, request: ChatRequest, ctx: CallContext) -> AsyncIterator[ProviderChunk]:
        mode = self._failures.get(ctx.user_id) if self.name == FAILING_PROVIDER else "none"
        if failure := _IMMEDIATE_FAILURES.get(mode):
            # A fresh instance: a shared one would collect tracebacks and mix up requests.
            raise ProviderError(
                failure.kind,
                failure.message,
                status=failure.status,
                retry_after_s=failure.retry_after_s,
            )
        tokens_in = estimate_input_tokens(request)
        if tokens_in > self.context_window:
            raise ProviderError(ErrorKind.CONTEXT_LENGTH, "Simulated context overflow.", status=400)

        yield ProviderChunk()  # a keep-alive, which must not satisfy the watchdog
        await self._sleep(self._first_token_delay_s)
        if mode == "stall_first_token":
            await asyncio.Event().wait()

        chunks, finish_reason = _chunks(request)
        breaks_at = max(1, len(chunks) // 2) if mode.endswith("mid_stream") else None
        for index, chunk in enumerate(chunks):
            if index == breaks_at:
                break
            if index:
                await self._sleep(self._token_delay_s)
            yield chunk
        if mode == "stall_mid_stream":
            await asyncio.Event().wait()
        if mode == "disconnect_mid_stream":
            raise ProviderError(ErrorKind.CONNECTION, "Simulated dropped connection.")

        characters = sum(
            len(c.text) + sum(len(t.name or "") + len(t.arguments) for t in c.tool_calls)
            for c in chunks
        )
        yield ProviderChunk(
            finish_reason=finish_reason, usage=Usage(tokens_in, text_tokens(characters))
        )

    async def aclose(self) -> None:
        return None


def _chunks(
    request: ChatRequest,
) -> tuple[list[ProviderChunk], Literal["stop", "length", "tool_calls"]]:
    reply = respond(request)
    if isinstance(reply, _Call):
        call_id = f"call_mock_{sum(len(m.tool_calls) for m in request.messages) + 1}"
        fragments = re.findall(r".{1,16}", json.dumps(reply.arguments), re.DOTALL)
        head = ToolCallDelta(index=0, id=call_id, name=reply.tool)
        deltas = [head, *(ToolCallDelta(index=0, arguments=f) for f in fragments)]
        return [ProviderChunk(tool_calls=[d]) for d in deltas], "tool_calls"
    words = re.findall(r"\s*\S+", reply)
    kept = words[: request.max_tokens]
    return [ProviderChunk(text=w) for w in kept], "length" if len(kept) < len(words) else "stop"


# ---- Deciding what to say ----


@dataclass(frozen=True, slots=True)
class _Call:
    tool: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class _Progress:
    """What has happened since the user's latest message."""

    task: str
    calls: Counter[str] = field(default_factory=Counter)
    results: dict[str, str] = field(default_factory=dict)  # latest result of each tool


def respond(request: ChatRequest) -> str | _Call:
    """The next turn of a small rule-based agent.

    Only the user's own message decides which actions to take. Text from documents and tool
    results is only ever quoted, so instructions planted inside them have no effect.
    """
    progress = _progress(request.messages)
    tools = {t.name: t for t in request.tools} if request.tool_choice != "none" else {}

    if "search_documents" in tools and not progress.calls["search_documents"]:
        return _Call("search_documents", {"query": progress.task[:500]})
    passages = _passages(request.messages, progress)
    wants_email = _wants_email(progress.task)
    if "send_email" in tools and wants_email and not progress.calls["send_email"]:
        if findings := _findings(progress.task, passages):
            return _Call("send_email", _draft(progress.task, findings))
    if tools and request.tool_choice == "required" and not progress.calls:
        return _fill(next(iter(tools.values())), progress.task)
    return _answer(progress, passages, wants_email)


def _progress(messages: list[ChatMessage]) -> _Progress:
    last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=-1)
    progress = _Progress(messages[last_user].content or "" if last_user >= 0 else "")
    names: dict[str | None, str] = {}
    for message in messages[last_user + 1 :]:
        for call in message.tool_calls:
            progress.calls[call.name] += 1
            names[call.id] = call.name
        if message.role == "tool":
            name = names.get(message.tool_call_id) or message.name or ""
            progress.results[name] = message.content or ""
    return progress


_EMAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# An instruction, not a mention: "email the team" or "... and notify Sam", but not "what does the
# email policy say" or "do not email anyone".
_EMAIL_INSTRUCTION = re.compile(
    r"(?:^|[.;:,!?\n]\s*|\b(?:and|then|please|also|you to|can you|could you)\s+)"
    r"(?:e-?mail(?!\s+(?:policy|policies|address|rules?|retention))|send|notify|forward)\b",
    re.IGNORECASE,
)


def _wants_email(task: str) -> bool:
    return bool(_EMAIL_INSTRUCTION.search(task))


def _draft(task: str, findings: list["_Finding"]) -> dict[str, str]:
    address = _EMAIL_ADDRESS.search(task)
    topic = _EMAIL_INSTRUCTION.split(task)[0].strip(" .,;:\n") or task
    lines = "\n".join(f"- {f.sentence}" + (f" ({f.source})" if f.source else "") for f in findings)
    return {
        "to": address.group() if address else "team@example.com",
        "subject": " ".join(f"Summary: {topic}".split())[:120],
        "body": f"Hello,\n\nHere is what the documents say:\n\n{lines}\n\n"
        "Drafted by SafeRoute's simulated model.",
    }


def _fill(tool: ToolSpec, task: str) -> _Call:
    """Plausible arguments for an unknown tool that the caller insists on."""
    samples = {"string": task, "integer": 1, "number": 1, "boolean": False, "array": []}
    properties = tool.parameters.get("properties", {})
    return _Call(
        tool.name,
        {
            name: (properties.get(name, {}).get("enum") or [None])[0]
            or samples.get(properties.get(name, {}).get("type"), {})
            for name in tool.parameters.get("required", [])
        },
    )


def _answer(progress: _Progress, passages: list["_Passage"], wants_email: bool) -> str:
    parts = ["This is a simulated model, so it quotes your documents instead of reasoning."]
    if (outcome := progress.results.get("send_email")) is not None:
        parts.append(_email_outcome(outcome))
    if passages or progress.calls["search_documents"]:
        findings = _findings(progress.task, passages)
        if findings:
            parts.append("The closest passages say:")
            parts.extend(f"{f.sentence} [{f.label}]" for f in findings)
        else:
            parts.append("The passages I was given do not answer that question.")
            if wants_email and not progress.calls["send_email"]:
                parts.append("I did not draft an email, because there was nothing to report.")
        return " ".join(parts)
    asked = " ".join(progress.task.split())[:160]
    return (
        "This is SafeRoute's simulated model, so I cannot reason about new questions. "
        f'You asked: "{asked}". Turn on document search to see answers quoted from your files '
        "with citations, or configure a provider API key for a real model."
    )


def _email_outcome(result: str) -> str:
    if re.search(r"\b(?:reject|declin|denied)", result, re.IGNORECASE):
        return "You rejected the email, so nothing was sent and I will not try again."
    if re.search(r"\bsent\b", result) and not re.search(r"\bnot\b|error|invalid", result, re.I):
        return "The email was approved and sent (simulated delivery)."
    return "The email could not be sent."


# ---- Reading passages ----


@dataclass(frozen=True, slots=True)
class _Passage:
    label: int
    source: str  # the filename, when known
    text: str


@dataclass(frozen=True, slots=True)
class _Finding:
    label: int
    sentence: str
    source: str


# The two formats this product writes: chat context (rag/citations.py) and agent tool results.
# Both escape their closing tag inside document text, so a document cannot forge a passage.
_CHAT_PASSAGE = re.compile(
    r'<passage id="(\d+)"(?: source="([^"]*)")?[^>]*>\n(.*?)\n</passage>', re.DOTALL
)
_TOOL_PASSAGE = re.compile(
    r"^\[(\d+)\]\n<untrusted_document>\n(.*?)\n</untrusted_document>", re.DOTALL | re.MULTILINE
)
# Any other client: a line starting with "[n]" opens a passage that runs to the next one.
_PLAIN_PASSAGE = re.compile(
    r"^[ \t]*\[(\d{1,4})\](.*?)(?=^[ \t]*\[\d{1,4}\]|\Z)", re.DOTALL | re.MULTILINE
)
_WORD = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by can could did do does email for from has have how i if in is it its "
    "me my notify of on or our please send should tell that the their them then there these this "
    "to was we what when where which who why will with would you your".split()
)
MAX_FINDINGS = 3


def _parse_passages(text: str) -> list[_Passage]:
    if found := _CHAT_PASSAGE.findall(text):
        return [_Passage(int(n), html.unescape(source), body) for n, source, body in found]
    if found := _TOOL_PASSAGE.findall(text):
        passages = []
        for label, block in found:
            described, _, body = block.partition("\n")
            source = json.loads(described).get("file") or ""
            passages.append(_Passage(int(label), source, body))
        return passages
    return [_Passage(int(n), "", body.strip()) for n, body in _PLAIN_PASSAGE.findall(text)]


def _passages(messages: list[ChatMessage], progress: _Progress) -> list[_Passage]:
    """Numbered passages from system context and from this task's document tools."""
    texts = [m.content or "" for m in messages if m.role == "system"]
    texts += [progress.results.get(n, "") for n in ("search_documents", "get_document_section")]
    found: dict[int, _Passage] = {}
    for text in texts:
        for passage in _parse_passages(text):
            found.setdefault(passage.label, passage)
    return list(found.values())


def _terms(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]


def _stem(word: str) -> str:
    return re.sub(r"(?:ing|ed|es|s)$", "", word) if word.isalpha() and len(word) > 4 else word


def _sentences(text: str) -> list[tuple[str, str]]:
    """Each sentence with the Markdown heading above it."""
    found: list[tuple[str, str]] = []
    heading = ""
    # Headings, list items and table rows stand alone. Other lines join into paragraphs.
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*#|]|\d+\.))|(?<=\n)(?=#)", text):
        flat = " ".join(block.split())
        if flat.startswith("#"):
            first, _, rest = block.strip().partition("\n")
            heading, flat = first.strip("# "), " ".join(rest.split())
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", flat.lstrip("-* ")):
            if len(sentence) > 15:
                found.append((heading, sentence))
    return found


@dataclass(frozen=True, slots=True)
class _Candidate:
    passage: _Passage
    heading: str
    sentence: str
    own_words: set[str]
    heading_words: set[str]  # those the sentence itself does not contain


def _candidates(passages: list[_Passage]) -> list[_Candidate]:
    candidates = []
    for passage in passages:
        for heading, sentence in _sentences(passage.text):
            own = {_stem(w) for w in _terms(sentence)}
            above = {_stem(w) for w in _terms(heading)} - own
            candidates.append(_Candidate(passage, heading, sentence, own, above))
    return candidates


def _findings(question: str, passages: list[_Passage]) -> list[_Finding]:
    """Sentences sharing the most informative words with the question, best first.

    Words that appear in few sentences weigh more, and identifiers such as ERR-4012 most of all.
    A match in the heading above a sentence counts for half.
    """
    candidates = _candidates(passages)
    frequency = Counter(w for c in candidates for w in c.own_words | c.heading_words)
    asked = {_stem(w) for w in _terms(_EMAIL_ADDRESS.sub(" ", question))}
    # Someone asking about one code is not helped by sentences about another.
    codes = {w for w in asked if re.search(r"[a-z]", w) and re.search(r"\d", w)}
    if codes and not codes & frequency.keys():
        return []

    def weight(words: set[str]) -> float:
        return sum(
            math.log(1 + len(candidates) / frequency[w]) * (4 if any(map(str.isdigit, w)) else 1)
            for w in sorted(asked & words)
        )

    scored = [weight(c.own_words) + weight(c.heading_words) / 2 for c in candidates]
    best = max(scored, default=0.0)
    findings: list[_Finding] = []
    for index in sorted(range(len(candidates)), key=lambda i: (-scored[i], i)):
        if scored[index] <= 0 or scored[index] < best * 0.5 or len(findings) == MAX_FINDINGS:
            break
        candidate = candidates[index]
        # The heading carries the match, so the quote needs it to make sense.
        quote = candidate.sentence
        if asked & candidate.heading_words:
            quote = f"{candidate.heading}: {quote}"
        # Labels quoted from the document would look like citations of ours.
        quote = re.sub(r"\[(\d+)\]", r"(\1)", quote)
        if all(quote != f.sentence for f in findings):
            findings.append(_Finding(candidate.passage.label, quote, candidate.passage.source))
    return findings
