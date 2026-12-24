"""Persistent assessments on the test database: lifecycle, atomic review, crash recovery, retention.

A "crash" is the end of one app instance (TestClient exit) with the database left exactly as the dying process
left it; "restart" is a new app instance on the same database, whose startup sweep recovers. Where the crash
must happen at a precise point, the runner raises SimulatedCrash (a BaseException, so nothing catches it and no
status is written) or is told not to start the background task at all (autostart False = died right after the
commit). Every new instance gets a fresh FakeLLM with exactly the model turns it may use: a model call that
should not happen fails the run (FakeLLM raises), so "no repeated call" is checked, not assumed."""

import concurrent.futures
import time
import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import config
from app.agent.assessments import SimulatedCrash
from app.llm import ToolResultMessage, UserMessage
from app.main import create_app
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.fake_llm import FakeLLM
from tests.fake_reranker import fake_reranker
from tests.test_agent import body, docs, finding, submit  # noqa: F401 (docs is a fixture)

pytestmark = pytest.mark.db

COMMENT = "Please restate the salary credit outcome and name the slip's net salary field."
FIRST = [{"calls": [{"name": "salary_credit_match"}]}, submit(finding("The salary credit match outcome is matched.", ["T1"], outcome="matched"))]


@pytest.fixture
def adb(db_url):
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute("TRUNCATE agent_assessments CASCADE")
        conn.execute("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes")
    return db_url


def app_with(db_url, llm):
    return create_app(model_loader=lambda: fake_model(dim=384, max_tokens=512)[0], database=db_url, elasticsearch=None,
                      reranker_loader=lambda: fake_reranker()[0], llm_loader=lambda: llm, ocr_loader=lambda: None,
                      agent_orchestrator=lambda: "langgraph")


def sql(db_url, query, *params):
    with psycopg.connect(db_url, autocommit=True) as conn:
        cur = conn.execute(query, params)
        return cur.fetchall() if cur.description else cur.rowcount


def wait_for(client, aid, *statuses, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.get(f"/agent/assessments/{aid}").json()
        if r["status"] in statuses:
            return r
        time.sleep(0.05)
    raise AssertionError(f"assessment {aid} stayed {r['status']}, wanted {statuses}")


def create(client, docs):
    r = client.post("/agent/assessments", json={**body(docs, "s10", "v01"), "synthetic_data": True})
    assert r.status_code == 202, r.text
    return r.json()


def comment_count(messages) -> int:
    """How often the reviewer comment appears in the conversation sent to the model."""
    n = 0
    for m in messages:
        if isinstance(m, UserMessage):
            n += COMMENT in m.text
        elif isinstance(m, ToolResultMessage):
            n += sum(COMMENT in str(r.response) for r in m.results)
    return n


def revised_turn(system, messages, tools):
    assert comment_count(messages) == 1, "the reviewer comment is in the conversation exactly once"
    return submit(finding("The salary credit match outcome is matched.", ["T1"], outcome="matched"),
                  finding("The slip's net salary is 35930.00.", ["T1"], values=[("T1", "slip.net_salary")]))


def until_review(db_url, docs):
    """A fresh assessment run to its first review pause."""
    llm = FakeLLM()
    llm.tool_steps += list(FIRST)
    with TestClient(app_with(db_url, llm), client=LOOPBACK_CLIENT) as c:
        a = wait_for(c, create(c, docs)["assessment_id"], "awaiting_review")
    return a


# --- lifecycle -----------------------------------------------------------------------------------------


def test_create_run_revise_release(adb, docs) -> None:
    llm = FakeLLM()
    llm.tool_steps += [*FIRST, revised_turn]
    with TestClient(app_with(adb, llm), client=LOOPBACK_CLIENT) as c:
        created = create(c, docs)
        assert (created["status"], created["version"], created["report_version"]) == ("queued", 1, 0)
        aid = created["assessment_id"]
        assert uuid.UUID(aid).version == 4

        a = wait_for(c, aid, "awaiting_review")
        assert (a["report_version"], a["revisions"], a["attempts"]) == (1, 0, 0)
        report = a["report"]
        assert report["status"] == "completed" and [f["kind"] for f in report["findings"]] == ["conclusion"]
        assert report["salary_credit_match"]["outcome"] == "matched" and "not a loan decision" not in report["note"]
        assert "does not decide the loan" in a["note"]
        stored = sql(adb, "SELECT request FROM agent_assessments WHERE id = %s", aid)[0][0]
        assert "synthetic_data" not in stored and stored["question"] == body(docs, "s10", "v01")["question"]

        r = c.post(f"/agent/assessments/{aid}/review", json={"decision": "revise", "comment": COMMENT, "reviewer": "reviewer-1",
                                                             "expected_version": a["version"]})
        assert r.status_code == 202 and r.json()["status"] in ("resuming", "awaiting_review")
        b = wait_for(c, aid, "awaiting_review")
        assert b["report_version"] == 2 and b["revisions"] == 1 and len(b["report"]["findings"]) == 2
        assert [(x["decision"], x["report_version"], x["applied_at"] is not None) for x in b["reviews"]] == [("revise", 1, True)]
        notices = [t for t in b["report"]["trace"] if t["kind"] == "notice"]
        assert [t["detail"]["review_id"] for t in notices] == [b["reviews"][0]["id"]]

        calls_before = len(llm.tool_calls_log)
        r = c.post(f"/agent/assessments/{aid}/review", json={"decision": "release", "reviewer": "reviewer-1", "expected_version": b["version"]})
        assert r.status_code == 200 and r.json()["status"] == "released" and r.json()["released_at"]
        assert len(llm.tool_calls_log) == calls_before == 3, "release makes no model call"
        again = c.post(f"/agent/assessments/{aid}/review", json={"decision": "release", "reviewer": "x", "expected_version": r.json()["version"]})
        assert again.status_code == 409 and again.json()["error"]["code"] == "assessment_state_conflict"
        listed = c.get("/agent/assessments", params={"status": "released"}).json()["assessments"]
        assert [x["assessment_id"] for x in listed] == [aid]
    assert llm.tool_steps == []


def test_concurrent_reviews_of_one_version_one_wins(adb, docs) -> None:
    a = until_review(adb, docs)
    with TestClient(app_with(adb, FakeLLM()), client=LOOPBACK_CLIENT) as c:
        c.app.state.assessments.autostart = False
        payloads = [{"decision": "revise", "comment": f"{COMMENT} ({i})", "reviewer": f"r{i}", "expected_version": a["version"]} for i in range(4)]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            codes = sorted(f.result().status_code for f in [pool.submit(c.post, f"/agent/assessments/{a['assessment_id']}/review", json=p) for p in payloads])
        assert codes == [202, 409, 409, 409]
        stale = c.post(f"/agent/assessments/{a['assessment_id']}/review", json={"decision": "release", "reviewer": "r", "expected_version": a["version"]})
        assert stale.status_code == 409
    assert sql(adb, "SELECT count(*) FROM agent_assessment_reviews")[0][0] == 1


def test_revision_limit(adb, docs) -> None:
    llm = FakeLLM()
    llm.tool_steps += [*FIRST, submit(), submit()]
    with TestClient(app_with(adb, llm), client=LOOPBACK_CLIENT) as c:
        aid = create(c, docs)["assessment_id"]
        for n in range(config.ASSESSMENT_MAX_REVISIONS):
            a = wait_for(c, aid, "awaiting_review")
            assert c.post(f"/agent/assessments/{aid}/review", json={"decision": "revise", "comment": f"pass {n}", "reviewer": "r",
                                                                   "expected_version": a["version"]}).status_code == 202
            wait_for(c, aid, "awaiting_review")
        a = c.get(f"/agent/assessments/{aid}").json()
        r = c.post(f"/agent/assessments/{aid}/review", json={"decision": "revise", "comment": "once more", "reviewer": "r", "expected_version": a["version"]})
        assert r.status_code == 409 and r.json()["error"]["code"] == "revision_limit_reached"
        assert c.post(f"/agent/assessments/{aid}/review", json={"decision": "release", "reviewer": "r", "expected_version": a["version"]}).status_code == 200


# --- crash recovery ----------------------------------------------------------------------------------------


def test_revision_persisted_then_crash_before_resumption(adb, docs) -> None:
    """Required: the revision request is committed, the process dies before the graph resumes. The restarted
    process applies the comment exactly once; a further restart applies nothing."""
    a = until_review(adb, docs)
    aid = a["assessment_id"]
    with TestClient(app_with(adb, FakeLLM()), client=LOOPBACK_CLIENT) as c:
        c.app.state.assessments.autostart = False  # dies right after the review transaction commits
        r = c.post(f"/agent/assessments/{aid}/review", json={"decision": "revise", "comment": COMMENT, "reviewer": "r", "expected_version": a["version"]})
        assert r.status_code == 202 and r.json()["status"] == "resuming"
    assert sql(adb, "SELECT decision, applied_at FROM agent_assessment_reviews") == [("revise", None)], "the pending comment is stored"

    llm = FakeLLM()
    llm.tool_steps.append(revised_turn)
    with TestClient(app_with(adb, llm), client=LOOPBACK_CLIENT) as c:  # restart: the startup sweep recovers
        b = wait_for(c, aid, "awaiting_review")
    assert llm.tool_steps == [] and len(llm.tool_calls_log) == 1
    assert (b["report_version"], b["revisions"], len(b["report"]["findings"])) == (2, 1, 2)
    assert b["reviews"][0]["applied_at"] is not None
    assert comment_count(llm.tool_calls_log[0]["messages"]) == 1

    idle = FakeLLM()  # another restart: nothing pending, no model call
    with TestClient(app_with(adb, idle), client=LOOPBACK_CLIENT) as c:
        assert c.app.state.assessments.tasks == {} and c.get(f"/agent/assessments/{aid}").json()["version"] == b["version"]
    assert idle.tool_calls_log == []


def test_revision_applied_in_checkpoint_then_crash_before_status_update(adb, docs) -> None:
    """The revised run reached the review pause (comment applied, checkpoint saved) but the status update was lost.
    The pending review row still says unapplied; the checkpoint says applied: the restart records the report and
    never applies the comment a second time."""
    a = until_review(adb, docs)
    aid = a["assessment_id"]
    llm = FakeLLM()
    llm.tool_steps.append(revised_turn)
    with TestClient(app_with(adb, llm), client=LOOPBACK_CLIENT) as c:
        c.app.state.assessments.faults.add("before_status_update")
        assert c.post(f"/agent/assessments/{aid}/review", json={"decision": "revise", "comment": COMMENT, "reviewer": "r",
                                                               "expected_version": a["version"]}).status_code == 202
        task = c.app.state.assessments.tasks[uuid.UUID(aid)]
        deadline = time.monotonic() + 15
        while not task.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert isinstance(task.exception(), SimulatedCrash)
    assert sql(adb, "SELECT status, report_version FROM agent_assessments") == [("resuming", 1)], "status not updated"
    assert sql(adb, "SELECT applied_at FROM agent_assessment_reviews") == [(None,)]
    sql(adb, "UPDATE agent_assessments SET lease_expires_at = now() - interval '1 second'")  # the dead process's lease runs out

    idle = FakeLLM()  # no scripted turns: any model call would fail the run
    with TestClient(app_with(adb, idle), client=LOOPBACK_CLIENT) as c:
        b = wait_for(c, aid, "awaiting_review", "failed")
    assert idle.tool_calls_log == [], "recovered from the checkpoint, no model call"
    assert (b["status"], b["report_version"], b["attempts"]) == ("awaiting_review", 2, 0)
    assert len(b["report"]["findings"]) == 2 and b["reviews"][0]["applied_at"] is not None
    assert sum(t["kind"] == "notice" for t in b["report"]["trace"]) == 1, "the comment was applied once"


def test_checkpoint_saved_but_status_not_updated(adb, docs) -> None:
    """Required: the first run reached the review pause and was checkpointed, then the process died before the
    status moved to awaiting_review. The restart finishes from the checkpoint without re-running anything."""
    llm = FakeLLM()
    llm.tool_steps += list(FIRST)
    with TestClient(app_with(adb, llm), client=LOOPBACK_CLIENT) as c:
        c.app.state.assessments.faults.add("before_status_update")
        aid = create(c, docs)["assessment_id"]
        task = c.app.state.assessments.tasks[uuid.UUID(aid)]
        deadline = time.monotonic() + 15
        while not task.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert isinstance(task.exception(), SimulatedCrash)
    assert sql(adb, "SELECT status, report, attempts FROM agent_assessments") == [("running", None, 1)]
    assert sql(adb, "SELECT count(*) FROM checkpoints WHERE thread_id = %s", aid)[0][0] > 0
    with TestClient(app_with(adb, FakeLLM()), client=LOOPBACK_CLIENT) as c:
        assert c.app.state.assessments.tasks == {}, "a live lease is never taken over"
    sql(adb, "UPDATE agent_assessments SET lease_expires_at = now() - interval '1 second'")

    idle = FakeLLM()
    with TestClient(app_with(adb, idle), client=LOOPBACK_CLIENT) as c:
        b = wait_for(c, aid, "awaiting_review", "failed")
    assert idle.tool_calls_log == []
    assert (b["status"], b["report_version"], b["attempts"]) == ("awaiting_review", 1, 0)
    assert [e["id"] for e in b["report"]["evidence"]] == ["T1"] and b["report"]["findings"][0]["salary_outcome"] == "matched"


def test_crash_between_nodes_continues_from_the_checkpoint(adb, docs) -> None:
    """The process dies inside the second model call: the restart re-runs that model node (at-least-once), not the
    tools that already ran."""
    def die(system, messages, tools):
        raise SimulatedCrash("during the model call")

    llm = FakeLLM()
    llm.tool_steps += [FIRST[0], die]
    with TestClient(app_with(adb, llm), client=LOOPBACK_CLIENT) as c:
        aid = create(c, docs)["assessment_id"]
        task = c.app.state.assessments.tasks[uuid.UUID(aid)]
        deadline = time.monotonic() + 15
        while not task.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert isinstance(task.exception(), SimulatedCrash)
    sql(adb, "UPDATE agent_assessments SET lease_expires_at = now() - interval '1 second'")

    again = FakeLLM()
    again.tool_steps.append(FIRST[1])
    with TestClient(app_with(adb, again), client=LOOPBACK_CLIENT) as c:
        b = wait_for(c, aid, "awaiting_review", "failed")
    assert b["status"] == "awaiting_review" and len(again.tool_calls_log) == 1
    report = b["report"]
    assert [e["id"] for e in report["evidence"]] == ["T1"], "salary_credit_match ran once"
    assert [(t["turn"], t["kind"]) for t in report["trace"]] == [(1, "model"), (1, "tool"), (2, "model"), (2, "submit")]


def test_recovery_attempts_are_bounded(adb, docs) -> None:
    a = until_review(adb, docs)
    sql(adb, "UPDATE agent_assessments SET status = 'running', attempts = %s, lease_expires_at = now() - interval '1 second'",
        config.ASSESSMENT_MAX_ATTEMPTS)
    with TestClient(app_with(adb, FakeLLM()), client=LOOPBACK_CLIENT) as c:
        b = c.get(f"/agent/assessments/{a['assessment_id']}").json()
    assert (b["status"], b["error_code"]) == ("failed", "recovery_attempts_exhausted")


# --- retention -----------------------------------------------------------------------------------------------


def test_expired_assessments_answer_410_and_are_purged_with_their_checkpoints(adb, docs, monkeypatch) -> None:
    monkeypatch.setenv(config.ASSESSMENT_RETENTION_DAYS_ENV, "7")
    a = until_review(adb, docs)
    aid = a["assessment_id"]
    days = sql(adb, "SELECT extract(day FROM expires_at - created_at)::int FROM agent_assessments")[0][0]
    assert days == 7
    sql(adb, "UPDATE agent_assessments SET expires_at = now() - interval '1 second'")
    assert sql(adb, "SELECT count(*) FROM checkpoints WHERE thread_id = %s", aid)[0][0] > 0
    with TestClient(app_with(adb, FakeLLM()), client=LOOPBACK_CLIENT) as c:  # startup sweep purges
        assert c.get(f"/agent/assessments/{aid}").status_code == 404
    assert sql(adb, "SELECT count(*) FROM checkpoints WHERE thread_id = %s", aid)[0][0] == 0
    assert sql(adb, "SELECT count(*) FROM checkpoint_writes WHERE thread_id = %s", aid)[0][0] == 0
    assert sql(adb, "SELECT count(*) FROM agent_assessments")[0][0] == 0


def test_expired_but_not_yet_purged_is_gone_for_reviewers(adb, docs) -> None:
    a = until_review(adb, docs)
    with TestClient(app_with(adb, FakeLLM()), client=LOOPBACK_CLIENT) as c:
        sql(adb, "UPDATE agent_assessments SET expires_at = now() - interval '1 second'")
        assert c.get(f"/agent/assessments/{a['assessment_id']}").status_code == 410
        r = c.post(f"/agent/assessments/{a['assessment_id']}/review", json={"decision": "release", "reviewer": "r", "expected_version": a["version"]})
        assert r.status_code == 410 and r.json()["error"]["code"] == "assessment_expired"


def test_unknown_assessment_and_unchanged_stateless_endpoint(adb, docs) -> None:
    llm = FakeLLM()
    llm.tool_steps += list(FIRST)
    with TestClient(app_with(adb, llm), client=LOOPBACK_CLIENT) as c:
        assert c.get(f"/agent/assessments/{uuid.uuid4()}").status_code == 404
        r = c.post("/agent/assess", json=body(docs, "s10", "v01"))
        assert r.status_code == 200 and r.json()["stopped_reason"] == "completed"
    assert sql(adb, "SELECT count(*) FROM agent_assessments")[0][0] == 0, "the stateless endpoint stores nothing"
