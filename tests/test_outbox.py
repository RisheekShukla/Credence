"""Offline: the outbox retry policy (pure functions, no database, no
Elasticsearch): backoff bounds and jitter, failure classification and the
next-state decision with bounded attempts."""

import random

import pytest

from app import config, outbox


def test_backoff_doubles_from_the_base_and_is_capped_with_equal_jitter() -> None:
    rng = random.Random(7)
    for attempts in range(1, 12):
        delay = min(config.OUTBOX_BACKOFF_CAP_SECONDS, config.OUTBOX_BACKOFF_BASE_SECONDS * 2 ** (attempts - 1))
        for _ in range(50):
            value = outbox.backoff_seconds(attempts, rng)
            assert delay / 2 <= value <= delay, (attempts, value)  # equal jitter: never below half, never above

    assert outbox.backoff_seconds(1, rng) <= config.OUTBOX_BACKOFF_BASE_SECONDS  # ~5 s on the first retry
    assert outbox.backoff_seconds(50, rng) <= config.OUTBOX_BACKOFF_CAP_SECONDS  # capped, never overflows
    assert config.OUTBOX_BACKOFF_BASE_SECONDS / 2 <= outbox.backoff_seconds(0, rng) <= config.OUTBOX_BACKOFF_BASE_SECONDS  # 0 behaves like 1

    total = sum(min(config.OUTBOX_BACKOFF_CAP_SECONDS, config.OUTBOX_BACKOFF_BASE_SECONDS * 2 ** (a - 1)) for a in range(1, config.OUTBOX_MAX_ATTEMPTS))
    assert total == 635  # the seven waits between 8 attempts: 5+10+20+40+80+160+320 s, about 11 minutes at most (half with full jitter)


def test_failure_classification() -> None:
    assert outbox.classify_failures([]) == "ok"
    assert outbox.classify_failures([{"id": "a", "status": 429, "error": {"type": "es_rejected_execution_exception"}}]) == "retryable"
    assert outbox.classify_failures([{"id": "a", "status": 503, "error": {}}, {"id": "b", "status": 504, "error": {}}]) == "retryable"
    # one deterministic rejection makes the whole event permanent: retrying cannot change a mapping rejection
    assert outbox.classify_failures([{"id": "a", "status": 429, "error": {}}, {"id": "b", "status": 400, "error": {"type": "strict_dynamic_mapping_exception"}}]) == "permanent"
    assert outbox.classify_failures([{"id": "a", "status": None, "error": "?"}]) == "permanent"


def test_describe_failures_is_bounded() -> None:
    failures = [{"id": f"id{i}", "status": 400, "error": {"type": "strict_dynamic_mapping_exception", "reason": "x" * 1000}} for i in range(9)]
    text = outbox.describe_failures(failures)
    assert text.startswith("9 bulk item(s) rejected: id0: HTTP 400 strict_dynamic_mapping_exception") and text.endswith("(+4 more)")
    assert len(text) < 1000


def test_decide_bounds_attempts_and_fails_fast_on_permanent_errors() -> None:
    rng = random.Random(1)
    assert outbox.decide("ok", None, 1, rng) == outbox.Outcome("done")

    retry = outbox.decide("retryable", "ConnectionError", 1, rng)
    assert retry.kind == "retry" and retry.error == "ConnectionError" and 2.5 <= retry.delay_seconds <= 5.0

    last = outbox.decide("retryable", "ConnectionError", config.OUTBOX_MAX_ATTEMPTS, rng)
    assert last.kind == "failed" and "attempts exhausted (8/8)" in last.error and "ConnectionError" in last.error

    permanent = outbox.decide("permanent", "1 bulk item(s) rejected", 1, rng)
    assert permanent.kind == "failed" and permanent.error == "1 bulk item(s) rejected" and permanent.delay_seconds is None


def test_wait_for_elasticsearch_retries_with_bounded_backoff_until_the_node_answers() -> None:
    from elastic_transport import ConnectionError as EsConnectionError

    from app.outbox_worker import wait_for_elasticsearch

    class FlakyClient:
        def __init__(self, failures: int) -> None:
            self.failures, self.calls = failures, 0

        def info(self):
            self.calls += 1
            if self.calls <= self.failures:
                raise EsConnectionError("refused")
            return {"version": {"number": "9.6.0"}}

    slept: list[float] = []
    info = wait_for_elasticsearch(FlakyClient(7), "http://x", stop=lambda: False, sleep=slept.append, max_wait=30)
    assert info == {"version": {"number": "9.6.0"}}
    assert slept == [1, 2, 4, 8, 16, 30, 30]  # doubling, capped at max_wait; one sleep per failure

    # A stop request while waiting ends the wait with None (no exception, no busy loop).
    stops = iter([False, False, True])
    assert wait_for_elasticsearch(FlakyClient(99), "http://x", stop=lambda: next(stops), sleep=slept.append, max_wait=30) is None


def test_worker_id_is_unique_per_process_instance() -> None:
    from app.outbox_worker import new_worker_id

    a, b = new_worker_id(), new_worker_id()
    assert a != b and a.count(":") == 2


@pytest.mark.parametrize("name", ["loan_policies", "chunks"])
def test_ensure_index_refuses_foreign_index_names_before_touching_the_client(name: str) -> None:
    from app.indexing import ensure_index
    from app.keyword_index import KeywordIndexConfigError

    class Exploding:
        def __getattr__(self, item):  # any client call would be a bug
            raise AssertionError("client must not be touched")

    with pytest.raises(KeywordIndexConfigError, match="refusing"):
        ensure_index(Exploding(), name, recreate=True)
