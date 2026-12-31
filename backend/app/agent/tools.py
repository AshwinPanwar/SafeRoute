"""Tools the model can call, their argument schemas and their approval rule.

Approval follows from the tool's class. A side effect can only be defined as a `SideEffectTool`,
which always needs approval, and nothing the model sends can influence that.
"""

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, ClassVar
from uuid import UUID

import asyncpg
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app import strict_json
from app.agent.state import RunState, scrub
from app.gateway.types import ToolSpec
from app.rag.types import RetrievedChunk, Retriever


class ToolInputError(Exception):
    """The call cannot be carried out as requested. The message is returned to the model."""


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


@dataclass(frozen=True, slots=True)
class ToolResult:
    content: str  # what the model reads
    output: dict[str, Any]  # what the run viewer shows


@dataclass(frozen=True, slots=True)
class ReadContext:
    user_id: UUID
    retriever: Retriever
    state: RunState


@dataclass(frozen=True)
class ReadTool:
    requires_approval: ClassVar[bool] = False
    name: str
    description: str
    args: type[ToolArgs]
    run: Callable[[ReadContext, Any], Awaitable[ToolResult]]


@dataclass(frozen=True)
class SideEffectTool:
    """`run` receives the connection that saves the step, so both commit or neither does."""

    requires_approval: ClassVar[bool] = True
    name: str
    description: str
    args: type[ToolArgs]
    run: Callable[[asyncpg.Connection, UUID, str, Any], Awaitable[ToolResult]]


Tool = ReadTool | SideEffectTool


# ---- Untrusted document text ----

_TAG = re.compile(r"<(?=\s*/?\s*untrusted_document)", re.IGNORECASE)


def _render(state: RunState, chunks: list[RetrievedChunk]) -> ToolResult:
    """Label the chunks and wrap them so that document text cannot pose as anything else."""
    blocks, sources = [], []
    for chunk in chunks:
        label = state.label(chunk)
        # The filename and heading come from the upload too, so they stay inside the wrapper.
        source = json.dumps(
            {"file": chunk.filename, "page": chunk.page, "heading": chunk.heading},
            ensure_ascii=False,
        )
        body = _TAG.sub("&lt;", f"{source}\n{chunk.text}")
        blocks.append(f"[{label}]\n<untrusted_document>\n{body}\n</untrusted_document>")
        sources.append(
            {
                "label": label,
                **chunk.model_dump(
                    mode="json",
                    include={"chunk_id", "document_id", "filename", "page", "heading", "text"},
                ),
            }
        )
    return ToolResult("\n\n".join(blocks), {"sources": sources})


# ---- Tools ----


class SearchArgs(ToolArgs):
    query: str = Field(
        min_length=1,
        max_length=500,
        description="What to look for. Include exact codes or identifiers when known.",
    )
    top_k: int = Field(default=5, ge=1, le=10, description="How many passages to return.")


async def _search_documents(ctx: ReadContext, args: SearchArgs) -> ToolResult:
    found = await ctx.retriever.search(ctx.user_id, args.query, top_k=args.top_k)
    rendered = _render(ctx.state, found.chunks)
    content = rendered.content or "No matching passages were found."
    if found.degraded:
        content = "Note: semantic search was unavailable, so only keywords matched.\n\n" + content
    return ToolResult(
        content,
        {
            **rendered.output,
            "degraded": found.degraded,
            "degraded_reason": found.degraded_reason,
        },
    )


class SectionArgs(ToolArgs):
    label: int = Field(ge=1, description="Label of a passage already returned by a tool.")
    window: int = Field(
        default=1, ge=1, le=3, description="How many neighbouring passages to add on each side."
    )


async def _get_document_section(ctx: ReadContext, args: SectionArgs) -> ToolResult:
    if args.label > len(ctx.state.sources):
        raise ToolInputError(f"There is no passage labelled [{args.label}]. Search first.")
    source = ctx.state.sources[args.label - 1]
    chunks = await ctx.retriever.get_section(
        ctx.user_id, source.document_id, source.chunk_id, window=args.window
    )
    if not chunks:
        raise ToolInputError(f"The document behind [{args.label}] is no longer available.")
    return _render(ctx.state, chunks)


_ADDRESS = re.compile(
    r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*"
    r"@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}"
)
_HEADER_BREAKS = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]+")


class SendEmailArgs(ToolArgs):
    to: str = Field(max_length=254, description="Exactly one recipient email address.")
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=10_000, description="Plain text.")

    @field_validator("to")
    @classmethod
    def _one_address(cls, value: str) -> str:
        if not _ADDRESS.fullmatch(value) or len(value.split("@")[0]) > 64:
            raise ValueError("must be exactly one plain email address")
        return value

    @field_validator("subject", mode="before")
    @classmethod
    def _single_line(cls, value: Any) -> Any:
        return _HEADER_BREAKS.sub(" ", value) if isinstance(value, str) else value


async def _send_email(
    conn: asyncpg.Connection, run_id: UUID, idempotency_key: str, args: SendEmailArgs
) -> ToolResult:
    await conn.execute(
        "INSERT INTO simulated_emails (run_id, idempotency_key, recipient, subject, body) "
        "VALUES ($1, $2, $3, $4, $5) ON CONFLICT (idempotency_key) DO NOTHING",
        run_id,
        idempotency_key,
        args.to,
        args.subject,
        args.body,
    )
    output = {"status": "sent", "simulated": True, "to": args.to, "subject": args.subject}
    return ToolResult(
        f"The user approved this and the email to {args.to} was sent (simulated delivery).", output
    )


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        ReadTool(
            "search_documents",
            "Search the user's documents. Returns labelled passages to cite.",
            SearchArgs,
            _search_documents,
        ),
        ReadTool(
            "get_document_section",
            "Read a passage already found together with the text around it.",
            SectionArgs,
            _get_document_section,
        ),
        SideEffectTool(
            "send_email",
            "Send one plain-text email to one recipient. A person must approve it first.",
            SendEmailArgs,
            _send_email,
        ),
    )
}


def _without_titles(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop Pydantic's generated titles, which only cost tokens."""
    properties = {
        name: {k: v for k, v in prop.items() if k != "title"}
        for name, prop in schema["properties"].items()
    }
    return {**{k: v for k, v in schema.items() if k != "title"}, "properties": properties}


TOOL_SPECS = [
    ToolSpec(
        name=tool.name,
        description=tool.description,
        parameters=_without_titles(tool.args.model_json_schema()),
    )
    for tool in TOOLS.values()
]


def parse_arguments(raw: str) -> dict[str, Any] | None:
    """The model's arguments as a JSON object, or None if they are not one."""
    try:
        value = scrub(strict_json.loads(raw)) if raw.strip() else {}
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def validate(tool: Tool, arguments: dict[str, Any]) -> ToolArgs:
    try:
        return tool.args.model_validate(arguments)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors()
        )
        raise ToolInputError(f"Invalid arguments for {tool.name}: {problems}") from None
