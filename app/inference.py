"""One-at-a-time inference with a bounded waiting line.

CPU inference gains nothing from running two forward passes at once, so the
API lets exactly one request compute at a time. Up to `max_waiting` others may
wait for the slot (each occupying one threadpool thread), for at most
`wait_timeout` seconds; anything beyond that is refused immediately.

`run` must be called from a worker thread, not the event loop: it blocks.
Acquire, work and release all happen in that same thread, so if the client
disconnects and asyncio cancels the request coroutine, the thread still
finishes the forward pass and releases the slot itself. Nothing on the event
loop can release a slot that inference still holds.

The gate bounds only inference. PDF extraction and chunking run before it, in
parallel threads, and are not limited by it.
"""

import threading
from collections.abc import Callable
from typing import TypeVar

from app.embedding import EmbeddingError

T = TypeVar("T")


class InferenceQueueFullError(EmbeddingError):
    status_code = 503
    code = "inference_queue_full"


class InferenceQueueTimeoutError(EmbeddingError):
    status_code = 503
    code = "inference_queue_timeout"


class InferenceGate:
    def __init__(self, max_waiting: int, wait_timeout: float) -> None:
        if max_waiting < 0:
            raise ValueError("max_waiting must be >= 0")
        if wait_timeout <= 0:
            raise ValueError("wait_timeout must be > 0")
        self.max_waiting = max_waiting
        self.wait_timeout = wait_timeout
        self._slot = threading.Semaphore(1)
        self._lock = threading.Lock()  # guards the two counters
        self._active = 0
        self._waiting = 0

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"active": self._active, "waiting": self._waiting}

    def run(self, work: Callable[[], T]) -> T:
        """Run `work` while holding the single slot. Blocking; call from a thread."""
        with self._lock:
            # A free slot is taken at once, so max_waiting=0 still allows
            # inference when the model is idle: it only forbids queueing.
            got_slot = self._slot.acquire(blocking=False)
            if got_slot:
                self._active += 1
            elif self._waiting >= self.max_waiting:
                raise InferenceQueueFullError(
                    f"embedding service is busy ({self._waiting} request(s) already waiting); retry shortly"
                )
            else:
                self._waiting += 1

        if not got_slot:
            got_slot = False
            try:
                got_slot = self._slot.acquire(timeout=self.wait_timeout)
            finally:
                with self._lock:
                    self._waiting -= 1
                    if got_slot:
                        self._active += 1
            if not got_slot:
                raise InferenceQueueTimeoutError(
                    f"gave up waiting for the embedding model after {self.wait_timeout:g}s"
                )

        try:
            return work()
        finally:
            with self._lock:
                self._active -= 1
            self._slot.release()
