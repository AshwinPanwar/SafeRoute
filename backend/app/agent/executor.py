"""Runs one agent run until it finishes or pauses for approval.

The loop keeps no progress of its own: each iteration looks at the saved message history to see
what comes next, so resuming after a crash is the same code path as continuing.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from contextlib import aclosing
from uuid import UUID

from app.agent.prompts import FINAL_TURN_PROMPT
from app.agent.state import Limits, RunState
from app.agent.store import RunStore, RunTx, Superseded
from app.agent.tools import (
    TOOL_SPECS,
    TOOLS,
    ReadContext,
    ReadTool,
    ToolArgs,
    ToolInputError,
    ToolResult,
    parse_arguments,
    validate,
)
from app.gateway.types import (
    CallContext,
    ChatMessage,
    ChatRequest,
    Completion,
    Gateway,
    GatewayError,
    StatusEvent,
    ToolCall,
)
from app.rag.citations import resolve_citations
from app.rag.types import Retriever

logger = logging.getLogger(__name__)

# Generous because hidden reasoning counts towards it on some providers.
MAX_OUTPUT_TOKENS = 8192
MIN_OUTPUT_TOKENS = 256
MAX_CALLS_PER_TURN = 8
TRUNCATED_NOTE = "\n\n(The answer was cut off at the output limit.)"


class RunFailed(Exception):
    """Ends the run with a message that is safe to show to the user."""


class RunExecutor:
    def __init__(
        self,
        run_id: UUID,
        store: RunStore,
        gateway: Gateway,
        retriever: Retriever,
        approval_ttl_seconds: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run_id = run_id
        self._store = store
        self._gateway = gateway
        self._retriever = retriever
        self._approval_ttl_seconds = approval_ttl_seconds
        self._clock = clock

    async def run(self) -> None:
        try:
            self._token, row = await self._store.claim(self._run_id)
        except Superseded:
            return
        self._started = self._clock()
        self._user_id: UUID = row["user_id"]
        self._previous_active_ms: int = row["active_ms"]
        self._tokens: int = row["tokens_used"]
        self._cost: float = row["cost_usd"]
        try:
            self._limits = Limits.model_validate(row["limits"])
            self._state = RunState.model_validate(row["state"])
            self._state.executor = self._token
            while await self._advance():
                pass
        except Superseded:
            logger.info("Run %s was taken over or removed", self._run_id)
        except asyncio.CancelledError:  # the server is stopping
            await self._store.release(self._run_id, self._token, self._active_ms())
            raise
        except RunFailed as exc:
            await self._fail(str(exc))
        except Exception:
            logger.exception("Run %s failed unexpectedly", self._run_id)
            await self._fail("The run stopped because of an internal error.")

    async def _fail(self, message: str) -> None:
        try:
            async with self._store.lock(self._run_id, self._token) as tx:
                await tx.save_usage(self._tokens, self._cost, self._active_ms())
                await tx.fail(message)
        except Superseded:
            pass

    async def _advance(self) -> bool:
        """Do the next piece of work. Returns False once the run has finished or paused."""
        pending = self._state.next_call()
        if pending is None:
            self._check_limits()
            return await self._model_turn()
        return await self._handle_call(*pending)

    # ---- Limits ----

    def _active_ms(self) -> int:
        return self._previous_active_ms + round((self._clock() - self._started) * 1000)

    def _remaining_seconds(self) -> float:
        return self._limits.max_active_seconds - self._active_ms() / 1000

    def _time_limit(self) -> RunFailed:
        return RunFailed(f"Time limit reached ({self._limits.max_active_seconds:g}s of work).")

    def _check_limits(self) -> None:
        if self._remaining_seconds() <= 0:
            raise self._time_limit()
        if self._tokens >= self._limits.max_tokens:
            raise RunFailed(f"Token limit reached ({self._limits.max_tokens}).")
        if self._cost >= self._limits.max_cost_usd:
            raise RunFailed(f"Cost limit reached (${self._limits.max_cost_usd:g}).")

    def _output_allowance(self) -> int:
        """Tokens the next answer may use, after a rough estimate of the prompt's size."""
        prompt = sum(
            len(m.content or "") + sum(len(c.arguments) for c in m.tool_calls)
            for m in self._state.messages
        )
        allowance = self._limits.max_tokens - self._tokens - prompt // 4
        if allowance < MIN_OUTPUT_TOKENS:
            raise RunFailed(
                f"Token limit reached: the next model call would exceed {self._limits.max_tokens}."
            )
        return min(allowance, MAX_OUTPUT_TOKENS)

    # ---- Model turns ----

    async def _model_turn(self) -> bool:
        final_turn = self._state.turns + 1 >= self._limits.max_steps
        messages = list(self._state.messages)
        if final_turn:
            messages.append(ChatMessage(role="system", content=FINAL_TURN_PROMPT))
        request = ChatRequest(
            messages=messages,
            # Still declared on the final turn: some providers require the definitions whenever
            # the history contains tool calls.
            tools=TOOL_SPECS,
            tool_choice="none" if final_turn else "auto",
            max_tokens=self._output_allowance(),
        )
        started = self._clock()
        completion = await self._call_model(request)
        latency_ms = round((self._clock() - started) * 1000)

        self._state.turns += 1
        self._tokens += completion.total_tokens
        self._cost += completion.cost_usd
        calls = [] if final_turn else self._accept_calls(completion.tool_calls)
        text = completion.text.strip()
        # History keeps the text unstripped: signed reasoning is replayed by its offset into it.
        self._state.messages.append(
            ChatMessage(
                role="assistant", content=completion.text if text else None, tool_calls=calls
            )
        )

        async with self._store.lock(self._run_id, self._token) as tx:
            await tx.step(
                "llm",
                completion.model,
                input={"turn": self._state.turns, "tools_allowed": not final_turn},
                output={
                    "text": text,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "name": call.name,
                            "arguments": self._state.malformed.get(call.id, call.arguments),
                        }
                        for call in calls
                    ],
                    "provider": completion.provider,
                    "finish_reason": completion.finish_reason,
                    "request_id": str(completion.request_id),
                    "tokens": completion.total_tokens,
                    "cost_usd": completion.cost_usd,
                },
                latency_ms=latency_ms,
            )
            await self._save(tx)
            if calls:
                return True
            await self._finish(tx, text, completion, final_turn)
            return False

    async def _call_model(self, request: ChatRequest) -> Completion:
        context = CallContext(user_id=self._user_id, run_id=self._run_id, allow_reset=True)
        completion = None
        try:
            async with (
                asyncio.timeout(self._remaining_seconds()) as timeout,
                aclosing(self._gateway.stream(request, context)) as events,
            ):
                async for event in events:
                    if isinstance(event, StatusEvent):
                        async with self._store.lock(self._run_id, self._token) as tx:
                            await tx.event("llm_status", {**event.data, "type": event.type})
                    elif isinstance(event, Completion):
                        completion = event
        except TimeoutError:
            if timeout.expired():
                raise self._time_limit() from None
            raise
        except GatewayError as exc:
            raise RunFailed(f"The model call failed: {exc.message}") from exc
        if completion is None:
            raise RuntimeError("The gateway stream ended without a completion")
        return completion

    def _accept_calls(self, requested: list[ToolCall]) -> list[ToolCall]:
        """Give calls ids that are unique within the run; some models reuse theirs every turn."""
        calls = []
        for index, call in enumerate(requested):
            call = call.model_copy(update={"id": f"call_{self._state.turns}_{index}"})
            if parse_arguments(call.arguments) is None:
                self._state.malformed[call.id] = call.arguments
                call.arguments = "{}"
            calls.append(call)
        return calls

    async def _finish(self, tx: RunTx, text: str, completion: Completion, final_turn: bool) -> None:
        if completion.finish_reason == "content_filter":
            await tx.fail("The model's answer was blocked by its content filter.")
        elif not text:
            await tx.fail(
                f"Step limit reached ({self._limits.max_steps}) without a final answer."
                if final_turn
                else "The model returned an empty answer."
            )
        else:
            cited = resolve_citations(text, self._state.sources)
            note = TRUNCATED_NOTE if completion.finish_reason == "length" else ""
            await tx.complete(
                cited.text + note, [c.model_dump(mode="json") for c in cited.citations]
            )

    # ---- Tool calls ----

    async def _handle_call(self, index: int, call: ToolCall) -> bool:
        """Give one call its single result, or pause for approval."""
        tool = TOOLS.get(call.name)
        arguments = parse_arguments(call.arguments) or {}
        try:
            if index >= MAX_CALLS_PER_TURN:
                raise ToolInputError(f"At most {MAX_CALLS_PER_TURN} tool calls per turn are run.")
            if tool is None:
                raise ToolInputError(f"There is no tool named {call.name!r}.")
            if (raw := self._state.malformed.get(call.id)) is not None:
                raise ToolInputError(f"The arguments were not a JSON object: {raw[:200]}")
            args = validate(tool, arguments)
        except ToolInputError as exc:
            await self._save_error(call, arguments, str(exc))
            return True
        if isinstance(tool, ReadTool):
            self._check_limits()
            await self._read(tool, call, args)
            return True
        return await self._side_effect(call, args)

    async def _read(self, tool: ReadTool, call: ToolCall, args: ToolArgs) -> None:
        started = self._clock()
        context = ReadContext(self._user_id, self._retriever, self._state)
        try:
            async with asyncio.timeout(self._remaining_seconds()) as timeout:
                result = await tool.run(context, args)
        except ToolInputError as exc:
            await self._save_error(call, args.model_dump(), str(exc))
            return
        except Exception as exc:
            if isinstance(exc, TimeoutError) and timeout.expired():
                raise self._time_limit() from None
            logger.exception("Tool %s failed in run %s", tool.name, self._run_id)
            await self._save_error(
                call, args.model_dump(), f"{tool.name} is temporarily unavailable."
            )
            return
        async with self._store.lock(self._run_id, self._token) as tx:
            latency_ms = round((self._clock() - started) * 1000)
            await self._save_result(tx, call, args.model_dump(), result, latency_ms)

    async def _side_effect(self, call: ToolCall, requested: ToolArgs) -> bool:
        """Request approval, or act on the decision that was made.

        Execution, its step and the new state share one transaction. A crash therefore leaves
        either an approved action still to do, or a finished one with its result recorded.
        """
        async with self._store.lock(self._run_id, self._token) as tx:
            approval = await tx.approval(call.id)
            if approval is None:
                self._check_limits()
                await self._save(tx)
                await tx.request_approval(
                    call.name, call.id, requested.model_dump(), self._approval_ttl_seconds
                )
                return False
            # From here on only the row the user decided on counts, not the model's request.
            arguments = approval["arguments"]
            if approval["status"] == "approved":
                tool = TOOLS[approval["tool"]]
                started = self._clock()
                result = await tool.run(
                    tx.conn, self._run_id, approval["idempotency_key"], validate(tool, arguments)
                )
                latency_ms = round((self._clock() - started) * 1000)
                await self._save_result(tx, call, arguments, result, latency_ms)
            elif approval["status"] == "rejected":
                reason = approval["reason"]
                content = "The user rejected this action, so it was not performed."
                if reason:
                    content += f" Reason: {json.dumps(reason, ensure_ascii=False)}"
                await self._save_result(
                    tx,
                    call,
                    arguments,
                    ToolResult(content, {"performed": False, "reason": reason}),
                    None,
                    status="rejected",
                )
            else:
                raise RuntimeError(f"Running with an approval in state {approval['status']!r}")
        return True

    async def _save(self, tx: RunTx) -> None:
        await tx.save_state(self._state)
        await tx.save_usage(self._tokens, self._cost, self._active_ms())

    async def _save_result(
        self,
        tx: RunTx,
        call: ToolCall,
        arguments: dict,
        result: ToolResult,
        latency_ms: int | None,
        *,
        status: str = "completed",
    ) -> None:
        self._state.add_tool_result(call, result.content)
        await tx.step(
            "tool",
            call.name,
            input=arguments,
            output=result.output,
            status=status,
            latency_ms=latency_ms,
        )
        await self._save(tx)

    async def _save_error(self, call: ToolCall, arguments: dict, message: str) -> None:
        async with self._store.lock(self._run_id, self._token) as tx:
            result = ToolResult(f"Error: {message}", {"error": message})
            await self._save_result(tx, call, arguments, result, None, status="error")
