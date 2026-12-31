"""The saved state of a run: everything needed to continue it after a restart."""

from typing import Any

from pydantic import BaseModel, Field

from app.config import Settings
from app.gateway.types import ChatMessage, ToolCall
from app.rag.types import RetrievedChunk


class Limits(BaseModel):
    """Copied onto the run when it starts, so a later config change cannot affect it."""

    max_steps: int  # model turns
    max_tokens: int
    max_cost_usd: float
    max_active_seconds: float

    @classmethod
    def from_settings(cls, settings: Settings) -> "Limits":
        return cls(
            max_steps=settings.agent_max_steps,
            max_tokens=settings.agent_max_tokens,
            max_cost_usd=settings.agent_max_cost_usd,
            max_active_seconds=settings.agent_max_active_seconds,
        )


class RunState(BaseModel):
    messages: list[ChatMessage]
    # Every chunk shown to the model so far. Its citation label is its index plus one, so labels
    # are unique across the run and never change.
    sources: list[RetrievedChunk] = Field(default_factory=list)
    turns: int = 0
    # Raw arguments that were not a JSON object, by call id. The history holds "{}" instead,
    # because some providers reject a conversation containing malformed arguments.
    malformed: dict[str, str] = Field(default_factory=dict)
    # Fencing token. Only the executor whose token is stored here may save.
    executor: str | None = None

    def next_call(self) -> tuple[int, ToolCall] | None:
        """The first tool call of the latest turn without a result, and its place in the turn."""
        answered: set[str | None] = set()
        for message in reversed(self.messages):
            if message.role == "tool":
                answered.add(message.tool_call_id)
                continue
            for index, call in enumerate(message.tool_calls):
                if call.id not in answered:
                    return index, call
            return None
        return None

    def add_tool_result(self, call: ToolCall, content: str) -> None:
        self.messages.append(
            ChatMessage(role="tool", tool_call_id=call.id, name=call.name, content=content)
        )

    def label(self, chunk: RetrievedChunk) -> int:
        """The chunk's citation label, assigning a new one the first time it is seen."""
        for index, known in enumerate(self.sources):
            if known.chunk_id == chunk.chunk_id:
                return index + 1
        self.sources.append(chunk)
        return len(self.sources)


def scrub(value: Any) -> Any:
    """Remove NUL and lone surrogates, which PostgreSQL cannot store, from nested JSON data."""
    if isinstance(value, str):
        return value.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")
    if isinstance(value, dict):
        return {scrub(k): scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value
