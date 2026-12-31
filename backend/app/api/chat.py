"""`POST /v1/chat/completions`: the OpenAI wire format, plus opt-in SafeRoute events.

Known limit: a client that streams with `use_documents` but without the events header receives
tokens as they are generated, so a citation label that matches no passage cannot be taken back.
Clients that need verified labels should read the `citations` event or use the non-streaming mode,
where the text is checked before it is sent.
"""

import asyncio
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, Coroutine
from contextlib import aclosing
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.types import Receive, Scope, Send

from app.api.deps import get_gateway, get_retriever
from app.auth import CurrentUser
from app.gateway.types import (
    CallContext,
    ChatMessage,
    ChatRequest,
    Completion,
    Gateway,
    GatewayError,
    GatewayEvent,
    StatusEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolSpec,
    Usage,
)
from app.limits import llm_limit
from app.rag.citations import build_context, resolve_citations
from app.rag.types import RetrievalResult, Retriever

router = APIRouter(tags=["chat"])

MAX_QUERY_CHARS = 2_000
CLIENT_CLOSED_REQUEST = 499  # never delivered; it only labels the access log

ANSWER_FROM_DOCUMENTS = """\
Answer the user's question using the retrieved passages below. Put the number of the supporting \
passage after each claim, like [1]. If the passages do not contain the answer, say so instead of \
guessing.

"""


# ---- Request format. Unknown fields are ignored, so newer SDKs keep working. ----


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class WireFunction(BaseModel):
    name: str
    arguments: str = ""


class WireToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: WireFunction
    # Opaque provider data, such as a Gemini thought signature. Returned to us unchanged.
    extra_content: dict[str, Any] | None = None


class WireMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[TextPart] | None = None
    name: str | None = None
    tool_calls: list[WireToolCall] | None = None
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def _result_names_its_call(self) -> Self:
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("a tool message needs tool_call_id")
        return self

    def to_chat_message(self) -> ChatMessage:
        content = self.content
        if isinstance(content, list):
            content = "\n".join(part.text for part in content)
        return ChatMessage(
            role="system" if self.role == "developer" else self.role,
            content=content,
            name=self.name,
            tool_call_id=self.tool_call_id,
            tool_calls=[
                ToolCall(
                    id=c.id,
                    name=c.function.name,
                    arguments=c.function.arguments,
                    provider_data=c.extra_content or {},
                )
                for c in self.tool_calls or []
            ],
        )


class WireFunctionSpec(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str | None = None
    parameters: dict[str, Any] | None = None


class WireTool(BaseModel):
    type: Literal["function"]
    function: WireFunctionSpec


class NamedFunction(BaseModel):
    name: str


class NamedToolChoice(BaseModel):
    type: Literal["function"]
    function: NamedFunction


class StreamOptions(BaseModel):
    include_usage: bool = False


class ResponseFormat(BaseModel):
    type: str


class SafeRouteOptions(BaseModel):
    use_documents: bool = False
    document_ids: list[UUID] | None = Field(default=None, max_length=100)


class ChatCompletionRequest(BaseModel):
    messages: list[WireMessage] = Field(min_length=1)
    model: str | None = None
    stream: bool | None = False
    stream_options: StreamOptions | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    n: int | None = None
    response_format: ResponseFormat | None = None
    tools: list[WireTool] | None = None
    tool_choice: Literal["auto", "none", "required"] | NamedToolChoice | None = None
    parallel_tool_calls: bool | None = None
    saferoute: SafeRouteOptions | None = None

    @model_validator(mode="before")
    @classmethod
    def _encodable(cls, data: Any) -> Any:
        """Reject what Python can read from JSON but not write again, and so could not send on.

        That is half of a surrogate pair, or a number such as 1e999, which becomes infinity.
        """
        if not isinstance(data, dict):
            return data  # not JSON at all, which Pydantic reports itself
        try:
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        except UnicodeEncodeError:
            raise ValueError("the text is not valid Unicode") from None
        except ValueError:
            raise ValueError("numbers must be finite") from None
        except RecursionError:
            raise ValueError("the JSON is nested too deeply") from None
        return data

    @field_validator("n")
    @classmethod
    def _one_choice(cls, value: int | None) -> int | None:
        if value not in (None, 1):
            raise ValueError("only one choice per request is supported")
        return value

    @field_validator("response_format")
    @classmethod
    def _plain_text(cls, value: ResponseFormat | None) -> ResponseFormat | None:
        # Ignoring this would return text to a client that is about to parse JSON.
        if value and value.type != "text":
            raise ValueError("only the text response format is supported")
        return value

    def to_chat_request(self) -> ChatRequest:
        tools = [
            ToolSpec(
                name=t.function.name,
                description=t.function.description or "",
                parameters=t.function.parameters or {"type": "object", "properties": {}},
            )
            for t in self.tools or []
        ]
        choice = self.tool_choice or "auto"
        same_tools = not isinstance(choice, NamedToolChoice)
        if isinstance(choice, NamedToolChoice):
            # Requiring a call while offering one tool is the same thing for every provider.
            tools = [t for t in tools if t.name == choice.function.name]
            if not tools:
                raise _bad_request("tool_choice names a function that is not in tools.")
            choice = "required"
        if choice == "required" and not tools:
            raise _bad_request("tool_choice requires at least one tool.")
        return ChatRequest(
            messages=[m.to_chat_message() for m in self.messages],
            model=self.model,
            tools=tools,
            tool_choice=choice,
            temperature=self.temperature,
            max_tokens=self.max_completion_tokens or self.max_tokens,
            stop=[self.stop] if isinstance(self.stop, str) else self.stop or [],
            parallel_tool_calls=self.parallel_tool_calls is not False,
            replay_reasoning=same_tools,
        )


def _bad_request(message: str) -> HTTPException:
    return HTTPException(400, {"type": "invalid_request_error", "message": message})


# ---- Endpoint ----


@router.post("/v1/chat/completions", dependencies=[Depends(llm_limit)], response_model=None)
async def chat_completions(
    body: ChatCompletionRequest,
    http: Request,
    user: CurrentUser,
    gateway: Annotated[Gateway, Depends(get_gateway)],
    retriever: Annotated[Retriever, Depends(get_retriever)],
    x_saferoute_events: Annotated[str | None, Header()] = None,
) -> JSONResponse | StreamingResponse:
    with_events = (x_saferoute_events or "").strip().lower() == "true"
    request = body.to_chat_request()
    sources = await _add_documents(request, body.saferoute, user.id, retriever)
    ctx = CallContext(
        request_id=getattr(http.state, "request_id", None) or uuid4(),
        user_id=user.id,
        # A buffered answer can always be restarted. A streamed one only if the client knows how.
        allow_reset=with_events or not body.stream,
    )
    events = gateway.stream(request, ctx)
    headers = {"X-Request-ID": str(ctx.request_id)}
    if not body.stream:
        payload = await _until_disconnect(http, _collect(events, ctx, sources))
        return JSONResponse(payload, headers=headers)

    writer = _StreamWriter(
        ctx.request_id,
        include_usage=bool(body.stream_options and body.stream_options.include_usage),
        with_events=with_events,
        sources=sources,
    )
    # Clients that opted in see progress at once. For the others, wait for the first output, so
    # a request that fails outright gets a real HTTP status instead of a 200 with an error in it.
    opening = [] if with_events else await _until_disconnect(http, _until_first_output(events))
    return _EventStream(writer.frames(events, opening), events, headers=headers)


async def _add_documents(
    request: ChatRequest, options: SafeRouteOptions | None, user_id: UUID, retriever: Retriever
) -> RetrievalResult | None:
    if options is None or not options.use_documents:
        return None
    question = next((m.content for m in reversed(request.messages) if m.role == "user"), None)
    if not question or not question.strip():
        raise _bad_request("use_documents needs a user message to search for.")
    result = await retriever.search(
        user_id, question[:MAX_QUERY_CHARS], document_ids=options.document_ids
    )
    # After the caller's own system messages and before the conversation.
    position = next((i for i, m in enumerate(request.messages) if m.role != "system"), 0)
    context = ChatMessage(
        role="system", content=ANSWER_FROM_DOCUMENTS + build_context(result.chunks)
    )
    request.messages.insert(position, context)
    request.replay_reasoning = False  # the passages change with each question
    return result


async def _until_disconnect[T](http: Request, work: Coroutine[Any, Any, T]) -> T:
    """Await `work`, cancelling it if the client leaves first.

    Starlette watches for disconnects only once a response is streaming. Without this, an abandoned
    request would keep paying for tokens.
    """

    async def disconnected() -> None:
        while (await http.receive())["type"] != "http.disconnect":
            pass

    task = asyncio.create_task(work)
    watcher = asyncio.create_task(disconnected())
    try:
        await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        raise HTTPException(CLIENT_CLOSED_REQUEST, "The client closed the request.")
    finally:
        for pending in (task, watcher):
            pending.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)


async def _until_first_output(events: AsyncIterator[GatewayEvent]) -> list[GatewayEvent]:
    received = []
    async for event in events:
        received.append(event)
        if not isinstance(event, StatusEvent):
            return received
    raise RuntimeError("The gateway stream ended without a completion.")


# ---- Non-streaming ----


async def _collect(
    events: AsyncGenerator[GatewayEvent, None], ctx: CallContext, sources: RetrievalResult | None
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    async with aclosing(events):
        async for event in events:
            if isinstance(event, StatusEvent) and event.type == "done":
                attempts = event.data["attempts"]
            elif isinstance(event, Completion):
                return _completion_body(event, ctx, attempts, sources)
    raise RuntimeError("The gateway stream ended without a completion.")


def _completion_body(
    completion: Completion,
    ctx: CallContext,
    attempts: list[dict[str, Any]],
    sources: RetrievalResult | None,
) -> dict[str, Any]:
    text = completion.text
    extension: dict[str, Any] = {
        "provider": completion.provider,
        "attempts": attempts,
        "cost_usd": completion.cost_usd,
        "citations": [],
    }
    if sources is not None:
        cited = resolve_citations(text, sources.chunks)
        text = cited.text
        extension |= {
            "citations": [c.model_dump(mode="json") for c in cited.citations],
            "removed_labels": cited.removed_labels,
            "degraded": sources.degraded,
            "degraded_reason": sources.degraded_reason,
        }
    message: dict[str, Any] = {"role": "assistant", "content": text or None, "refusal": None}
    if completion.tool_calls:
        message["tool_calls"] = [_tool_call(c) for c in completion.tool_calls]
    return {
        "id": f"chatcmpl-{ctx.request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": completion.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": completion.finish_reason,
            }
        ],
        "usage": _usage(completion.usage),
        "saferoute": extension,
    }


def _tool_call(call: ToolCall) -> dict[str, Any]:
    wire: dict[str, Any] = {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    }
    if call.provider_data:
        wire["extra_content"] = call.provider_data
    return wire


def _usage(usage: Usage) -> dict[str, int]:
    """The answering provider's own usage, as OpenAI clients expect. `done` covers all attempts."""
    return {
        "prompt_tokens": usage.tokens_in,
        "completion_tokens": usage.tokens_out,
        "total_tokens": usage.tokens_in + usage.tokens_out,
    }


# ---- Streaming ----


class _EventStream(StreamingResponse):
    """Closes the gateway stream when the response ends for any reason, even before it starts.

    Starlette abandons it on disconnect, which would leave cancelling the upstream call to the
    garbage collector.
    """

    def __init__(
        self,
        frames: AsyncGenerator[str, None],
        events: AsyncGenerator[GatewayEvent, None],
        *,
        headers: dict[str, str],
    ) -> None:
        super().__init__(
            frames,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **headers},
        )
        self._generators = (frames, events)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                for generator in self._generators:
                    await generator.aclose()


def _frame(data: Any, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data, separators=(',', ':'))}\n\n"


@dataclass(slots=True)
class _StreamWriter:
    request_id: UUID
    include_usage: bool
    with_events: bool
    sources: RetrievalResult | None
    model: str = ""
    created: int = 0
    started: bool = False

    async def frames(
        self, events: AsyncIterator[GatewayEvent], opening: list[GatewayEvent]
    ) -> AsyncGenerator[str, None]:
        """`opening` holds events already read from `events`."""
        self.created = int(time.time())
        if self.with_events and self.sources is not None:
            found = self.sources.model_dump(
                mode="json", include={"chunks", "degraded", "degraded_reason"}
            )
            yield _frame(found, "sources")
        done: StatusEvent | None = None
        try:
            for event in opening:
                for frame in self._convert(event):
                    yield frame
            async for event in events:
                if isinstance(event, StatusEvent) and event.type == "done":
                    done = event  # sent last, after the citations it would otherwise precede
                    continue
                for frame in self._convert(event):
                    yield frame
        except GatewayError as exc:
            # Opted-in clients have already received a `failed` event with the details.
            if not self.with_events:
                error = {"type": exc.kind, "message": exc.message, "code": exc.kind}
                yield _frame({"error": error})
                return
        if done and self.with_events:
            yield _frame({"type": "done", **done.data}, "status")
        yield "data: [DONE]\n\n"

    def _convert(self, event: GatewayEvent) -> list[str]:
        if isinstance(event, StatusEvent):
            if event.type == "streaming":
                self.model = event.data["model"]
            if not self.with_events:
                return []
            return [_frame({"type": event.type, **event.data}, "status")]
        if isinstance(event, TextDelta):
            return self._delta({"content": event.text})
        if isinstance(event, ToolCallDelta):
            return self._delta({"tool_calls": [_tool_call_delta(event)]})
        return self._finish(event)

    def _delta(self, delta: dict[str, Any]) -> list[str]:
        if self.started:
            return [self._chunk(delta)]
        self.started = True
        return [self._chunk({"role": "assistant", "content": ""}), self._chunk(delta)]

    def _finish(self, completion: Completion) -> list[str]:
        self.model = completion.model
        opening = [] if self.started else [self._chunk({"role": "assistant", "content": ""})]
        self.started = True
        frames = [*opening, self._chunk({}, completion.finish_reason)]
        if self.include_usage:
            frames.append(_frame(self._envelope([]) | {"usage": _usage(completion.usage)}))
        if self.with_events and self.sources is not None:
            cited = resolve_citations(completion.text, self.sources.chunks)
            frames.append(_frame(cited.model_dump(mode="json"), "citations"))
        return frames

    def _chunk(self, delta: dict[str, Any], finish_reason: str | None = None) -> str:
        choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}
        chunk = self._envelope([choice])
        return _frame(chunk | {"usage": None} if self.include_usage else chunk)

    def _envelope(self, choices: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{self.request_id}",
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices,
        }


def _tool_call_delta(delta: ToolCallDelta) -> dict[str, Any]:
    function: dict[str, str] = {"arguments": delta.arguments}
    wire: dict[str, Any] = {"index": delta.index, "function": function}
    if delta.id:
        wire |= {"id": delta.id, "type": "function"}
    if delta.name:
        function["name"] = delta.name
    if delta.provider_data:
        wire["extra_content"] = delta.provider_data
    return wire
