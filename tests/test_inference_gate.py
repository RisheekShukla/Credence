"""InferenceGate: one active, bounded waiting line, timeout, exception safety."""

import threading
import time

import pytest

from app.inference import InferenceGate, InferenceQueueFullError, InferenceQueueTimeoutError


def wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.005)


class Holder:
    """Occupies the gate's slot from a background thread until `release()`."""

    def __init__(self, gate: InferenceGate) -> None:
        self.gate = gate
        self.started = threading.Event()
        self.go = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        def work():
            self.started.set()
            self.go.wait(5)
            return "held"

        self.result = self.gate.run(work)

    def __enter__(self) -> "Holder":
        self.thread.start()
        assert self.started.wait(2)
        return self

    def __exit__(self, *exc) -> None:
        self.go.set()
        self.thread.join(2)


def test_idle_gate_with_zero_waiting_still_runs_work() -> None:
    gate = InferenceGate(max_waiting=0, wait_timeout=1)

    assert gate.run(lambda: 42) == 42
    assert gate.stats == {"active": 0, "waiting": 0}


def test_zero_waiting_rejects_only_when_busy() -> None:
    gate = InferenceGate(max_waiting=0, wait_timeout=1)
    with Holder(gate):
        assert gate.stats == {"active": 1, "waiting": 0}
        with pytest.raises(InferenceQueueFullError):
            gate.run(lambda: "never")
    assert gate.run(lambda: "after") == "after"


def test_one_active_and_exactly_eight_waiting() -> None:
    gate = InferenceGate(max_waiting=8, wait_timeout=5)
    results: list[int] = []

    with Holder(gate):
        waiters = [threading.Thread(target=lambda i=i: results.append(gate.run(lambda: i))) for i in range(8)]
        for t in waiters:
            t.start()
        wait_until(lambda: gate.stats["waiting"] == 8)
        assert gate.stats == {"active": 1, "waiting": 8}

        with pytest.raises(InferenceQueueFullError):  # the ninth waiter is one too many
            gate.run(lambda: "ninth")
        assert gate.stats == {"active": 1, "waiting": 8}

    for t in waiters:
        t.join(5)
    assert sorted(results) == list(range(8))
    assert gate.stats == {"active": 0, "waiting": 0}


def test_only_one_work_runs_at_a_time() -> None:
    gate = InferenceGate(max_waiting=8, wait_timeout=5)
    active, peak = 0, 0
    lock = threading.Lock()

    def work():
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1

    threads = [threading.Thread(target=lambda: gate.run(work)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)

    assert peak == 1


def test_wait_timeout_gives_up_and_restores_counters() -> None:
    gate = InferenceGate(max_waiting=8, wait_timeout=0.05)
    with Holder(gate):
        with pytest.raises(InferenceQueueTimeoutError):
            gate.run(lambda: "late")
        assert gate.stats == {"active": 1, "waiting": 0}


def test_exception_in_work_releases_the_slot() -> None:
    gate = InferenceGate(max_waiting=0, wait_timeout=1)

    with pytest.raises(RuntimeError):
        gate.run(lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    assert gate.stats == {"active": 0, "waiting": 0}
    assert gate.run(lambda: "ok") == "ok"


def test_slot_belongs_to_the_running_thread() -> None:
    """Nobody else can take the slot while work is still running, no matter
    what happens to whoever asked for it."""
    gate = InferenceGate(max_waiting=0, wait_timeout=1)
    with Holder(gate):
        with pytest.raises(InferenceQueueFullError):
            gate.run(lambda: "steal")


@pytest.mark.parametrize("max_waiting,timeout", [(-1, 1), (0, 0), (0, -1)])
def test_invalid_gate_config(max_waiting, timeout) -> None:
    with pytest.raises(ValueError):
        InferenceGate(max_waiting, timeout)
