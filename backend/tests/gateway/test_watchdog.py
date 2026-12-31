import asyncio

import pytest
from gateway_fakes import HANG, KEEP_ALIVE, end, error, now, text, virtual_time

from app.gateway.types import ErrorKind, ProviderChunk, ProviderError, ToolCallDelta, Usage
from app.gateway.watchdog import USAGE_GRACE_S, StreamStalled, StreamWatchdog

REASONING = ProviderChunk(reasoning=True)
TOOL = ProviderChunk(tool_calls=[ToolCallDelta(0, "c", "f")])


async def play(steps):
    for step in steps:
        if step is HANG:
            await asyncio.Event().wait()
        elif isinstance(step, int | float):
            await asyncio.sleep(step)
        elif isinstance(step, Exception):
            raise step
        else:
            yield step


def watch(steps, *, first=10, inter=10, deadline=1000, source=None) -> StreamWatchdog:
    return StreamWatchdog(
        source or play(steps),
        first_token_s=first,
        inter_token_s=inter,
        deadline=now() + deadline,
        clock=now,
    )


async def drain(w: StreamWatchdog, *, client_delay=0) -> list[ProviderChunk]:
    chunks = []
    while (chunk := await w.next()) is not None:
        chunks.append(chunk)
        await asyncio.sleep(client_delay)
    return chunks


@virtual_time
async def test_first_token_stall():
    start = now()
    with pytest.raises(StreamStalled) as caught:
        await drain(watch([HANG]))
    assert (caught.value.phase, caught.value.timeout_s) == ("first_token", 10)
    assert now() - start == pytest.approx(10)


@virtual_time
async def test_inter_token_stall_uses_its_own_timeout():
    start = now()
    with pytest.raises(StreamStalled) as caught:
        await drain(watch([25, text("a"), HANG], first=30, inter=4))
    assert caught.value.phase == "inter_token"
    assert now() - start == pytest.approx(29)


@virtual_time
async def test_keep_alives_do_not_reset_the_timer():
    start = now()
    with pytest.raises(StreamStalled):
        await drain(watch([3, KEEP_ALIVE] * 50))
    assert now() - start == pytest.approx(10)


@virtual_time
async def test_usage_reports_do_not_reset_the_timer():
    start = now()
    with pytest.raises(StreamStalled):
        await drain(watch([6, ProviderChunk(usage=Usage(5, 0)), HANG]))
    assert now() - start == pytest.approx(10)


@virtual_time
async def test_keep_alives_that_never_suspend_still_time_out():
    async def flood():
        while True:
            asyncio.get_running_loop().now += 1  # work that never yields to the event loop
            yield KEEP_ALIVE

    with pytest.raises(StreamStalled):
        await drain(watch([], source=flood()))


@pytest.mark.parametrize("chunk", [text("x"), REASONING, TOOL])
@virtual_time
async def test_text_reasoning_and_tool_calls_reset_the_timer(chunk):
    assert len(await drain(watch([9, chunk] * 5 + [9, end()]))) == 6


@virtual_time
async def test_a_slow_client_does_not_count_as_a_stall():
    chunks = await drain(watch([text("a"), 9, text("b"), 9, end()]), client_delay=60)
    assert len(chunks) == 3


@virtual_time
async def test_deadline_beats_the_stall_timeout():
    with pytest.raises(ProviderError) as caught:
        await drain(watch([HANG], deadline=5))
    assert caught.value.kind is ErrorKind.DEADLINE


@virtual_time
async def test_stream_without_finish_reason_is_a_dropped_connection():
    with pytest.raises(ProviderError) as caught:
        await drain(watch([text("half")]))
    assert caught.value.kind is ErrorKind.CONNECTION


@pytest.mark.parametrize("trouble", [HANG, error(ErrorKind.CONNECTION)])
@virtual_time
async def test_trouble_after_the_finish_reason_keeps_the_answer(trouble):
    start = now()
    finish = ProviderChunk(finish_reason="stop")
    assert await drain(watch([text("all"), finish, trouble])) == [text("all"), finish]
    assert now() - start <= USAGE_GRACE_S + 0.001


@pytest.mark.parametrize("disguise", ["error", "return"])
@virtual_time
async def test_an_adapter_that_disguises_the_cancellation_is_still_a_stall(disguise):
    async def adapter():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if disguise == "error":
                raise error(ErrorKind.CONNECTION) from None
            return
        yield KEEP_ALIVE

    with pytest.raises(StreamStalled):
        await drain(watch([], source=adapter()))


@virtual_time
async def test_outside_cancellation_is_not_mistaken_for_a_timeout():
    task = asyncio.create_task(drain(watch([HANG])))
    await asyncio.sleep(1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@virtual_time
async def test_an_adapter_bug_becomes_a_server_error():
    with pytest.raises(ProviderError) as caught:
        await drain(watch([KeyError("choices")]))
    assert caught.value.kind is ErrorKind.SERVER_ERROR
