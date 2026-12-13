"""A cancelled /rag/answer request must not free its provider slot while the
synchronous provider call is still running in its worker thread; otherwise a
cancelled client could let more than LLM_MAX_CONCURRENT_REQUESTS calls run at
once. The slot and the in-flight counter are released only after the thread
returns (offline, fake LLM, no server). Finding recorded here: anyio's
`to_thread.run_sync(abandon_on_cancel=False)` did not hold against a native
`task.cancel()` (the task finished cancelled within 0.2 s while the thread was
still blocked), so the slot is released from the thread future's callback."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from app.api import generate_bounded
from app.llm import PromptParts
from tests.fake_llm import FakeLLM, answer

PROMPT = PromptParts(system="s", evidence="e", question="q")


def test_cancellation_does_not_release_the_slot_while_the_provider_call_runs() -> None:
    started, release = threading.Event(), threading.Event()

    def blocking_generate(prompt):
        started.set()
        assert release.wait(5), "test did not release the provider call"
        return answer(text="late", citations=[])

    llm = FakeLLM([blocking_generate])
    state = SimpleNamespace(llm_slots=asyncio.Semaphore(1), llm_in_flight=0)

    async def scenario():
        task = asyncio.create_task(generate_bounded(state, llm, PROMPT))
        await asyncio.to_thread(started.wait, 5)
        assert state.llm_in_flight == 1 and state.llm_slots.locked()

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task  # the request is gone at once ...
        await asyncio.sleep(0.2)
        # ... but the thread is still blocked, so the slot must still be held.
        assert state.llm_in_flight == 1, "in-flight counter released while the provider call was running"
        assert state.llm_slots.locked(), "provider slot released while the provider call was running"
        # A second request cannot start a provider call until the first thread returns.
        waiter = asyncio.create_task(state.llm_slots.acquire())
        await asyncio.sleep(0.1)
        assert not waiter.done()

        release.set()
        await asyncio.wait_for(waiter, 5)
        assert state.llm_in_flight == 0
        state.llm_slots.release()

    asyncio.run(scenario())
    assert len(llm.calls) == 1  # the call ran to completion exactly once; its result was dropped


def test_slot_is_released_normally_and_queue_wait_is_measured() -> None:
    llm = FakeLLM([answer(text="x [E1]", citations=[{"evidence_id": "E1", "quote": None}])])
    state = SimpleNamespace(llm_slots=asyncio.Semaphore(1), llm_in_flight=0)

    async def scenario():
        result, queue_ms = await generate_bounded(state, llm, PROMPT)
        assert result.text and queue_ms >= 0
        assert state.llm_in_flight == 0 and not state.llm_slots.locked()

    asyncio.run(scenario())
