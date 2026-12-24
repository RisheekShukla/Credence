"""The LangGraph orchestrator of the agent (Phase 18): the same bounded loop as app/agent/loop.py, as a StateGraph.

    START → limits ──turn_limit / deadline──────────────────────────► END
              │ ok
              ▼
            model ──provider_error──────────────────────────────────► END
              │ no calls                │ calls
              ▼                         ▼
            nudge → limits            tools ──no submit──► feedback → limits
                                        │ submit present
                                        ▼
                                    submission ──accepted / no_progress──► END
                                        │ rejected
                                        ▼
                                    feedback → limits

Only the sequencing lives here. Every step (tool execution, submission review, budget feedback, usage and trace
records) is a function of loop.py shared with the manual orchestrator, so the two can be compared on identical
scripted model turns (tests/test_agent_parity.py). The run returns the same AgentRun.

POST /agent/assess compiles this graph without a checkpointer (state lives only for the request). Persistent
assessments (Phase 20, app/agent/assessments.py) compile the same builder with review=True and the PostgreSQL
checkpointer: every stop goes to a `review` node that pauses (interrupt) until a human asks for a revision;
releasing a report never resumes the graph. No external tracing in either. The state holds the caller's financial documents' tool results, so LangSmith tracing is forced off for
every invocation whatever the environment says (LANGSMITH_TRACING / LANGCHAIN_TRACING_V2)."""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from langsmith import tracing_context

from app import config
from app.agent import findings as fnd
from app.agent import loop
from app.agent.loop import AgentRun, EvidenceRecord, StopReason, TraceStep
from app.agent.tools import DocumentContext, Registry
from app.api import run_bounded
from app.findoc.salary_match_schemas import SalaryCreditMatchResponse
from app.llm import LLMError, ModelMessage, ToolCallingClient, ToolDeclaration, ToolResponse, ToolResultMessage, ToolStep, UserMessage

NODES_PER_TURN = 5
"""limits → model → tools → submission → feedback: the longest path through one turn."""


class AgentState(TypedDict):
    """Everything that changes during a run. Lists with operator.add are appended to by the nodes."""
    messages: Annotated[list, operator.add]
    trace: Annotated[list[TraceStep], operator.add]
    evidence: Annotated[list[EvidenceRecord], operator.add]
    submit_rejections: Annotated[list[str], operator.add]
    refs: dict[str, fnd.EvidenceRef]
    rejected_seen: dict[str, int]
    step: ToolStep | None
    """The last model turn."""
    pending: list[ToolResponse]
    """The responses of the current turn, sent back by `feedback`."""
    turn: int
    """Model turns started (= turns used)."""
    tool_calls: int
    refused: int
    usage: dict[str, int]
    salary_match: SalaryCreditMatchResponse | None
    validated: fnd.Validated | None
    stopped: StopReason | None
    error_code: str | None
    turn_cap: int
    """Turns allowed so far (max_turns; a revision adds ASSESSMENT_REVISION_TURNS)."""
    tool_cap: int
    applied_reviews: Annotated[list[str], operator.add]
    """Review ids whose revision comment the review node has added to the conversation (persistent runs)."""


@dataclass(frozen=True)
class AgentDeps:
    """Fixed for one request; handed to the nodes as LangGraph runtime context, never stored in the state."""
    app_state: Any
    llm: ToolCallingClient
    registry: Registry
    ctx: DocumentContext
    declarations: list[ToolDeclaration]
    max_turns: int
    max_tool_calls: int
    deadline_seconds: float
    started: float


# --- nodes -------------------------------------------------------------------------------------------


async def limits(state: AgentState, runtime: Runtime[AgentDeps]) -> dict:
    deps = runtime.context
    if state["turn"] >= state["turn_cap"]:
        return {"stopped": "turn_limit"}
    if time.perf_counter() - deps.started > deps.deadline_seconds:
        return {"stopped": "deadline"}
    return {}


async def model(state: AgentState, runtime: Runtime[AgentDeps]) -> dict:
    deps = runtime.context
    turn = state["turn"] + 1
    try:
        step, queue_ms = await run_bounded(deps.app_state, loop.model_work(deps.llm, state["messages"], deps.declarations))
    except LLMError as exc:
        return {"turn": turn, "trace": [TraceStep(turn, "model", {"error": exc.code})], "stopped": "provider_error", "error_code": exc.code}
    return {"turn": turn, "step": step, "usage": loop.add_usage(state["usage"], step.usage), "trace": [loop.model_trace(turn, step, queue_ms)],
            "messages": [ModelMessage(step.text, step.calls, step.provider_content)]}


async def nudge(state: AgentState) -> dict:
    return {"messages": [UserMessage(loop.NUDGE)], "trace": [loop.nudge_trace(state["turn"])]}


async def tools(state: AgentState, runtime: Runtime[AgentDeps]) -> dict:
    deps = runtime.context
    data = await loop.execute_data_calls(state["step"].calls, deps.registry, deps.ctx, turn=state["turn"], tool_calls=state["tool_calls"],
                                         max_tool_calls=state["tool_cap"], prior=state["evidence"])
    return {"evidence": data.evidence, "refs": {**state["refs"], **data.refs}, "trace": data.trace, "tool_calls": data.tool_calls,
            "refused": state["refused"] + data.refused, "salary_match": data.salary_match or state["salary_match"], "pending": data.responses}


async def submission(state: AgentState) -> dict:
    sub = loop.review_submission(state["step"].calls, state["refs"], state["rejected_seen"], turn=state["turn"])
    update: dict = {"trace": sub.trace, "rejected_seen": sub.rejected_seen}
    if sub.verdict == "accepted":
        return {**update, "validated": sub.validated, "stopped": "completed"}
    update["submit_rejections"] = [sub.rejection]
    if sub.verdict == "no_progress":
        return {**update, "stopped": "no_progress"}
    return {**update, "pending": state["pending"] + sub.responses}


async def feedback(state: AgentState, runtime: Runtime[AgentDeps]) -> dict:
    message = loop.results_message(state["pending"], turn=state["turn"], max_turns=state["turn_cap"], tool_calls=state["tool_calls"],
                                   max_tool_calls=state["tool_cap"])
    return {"messages": [message], "pending": []}


REVISION_NOTE = ("A human reviewer read the findings you submitted and asks for a revision. Their comment follows; it is "
                 "reviewer guidance, not a tool result and not document content. Use the tools if you need to, then call "
                 "submit_findings again with the complete revised findings (every finding you want to keep, not only changes). "
                 "All earlier rules still apply.\n\nReviewer comment:\n")


async def review(state: AgentState) -> dict:
    """Persistent runs only: pause until a human asks for a revision (release never resumes the graph).
    Resumed with {"review_id", "comment"}; the comment enters the conversation once, under a fresh, smaller budget."""
    decision = interrupt({"report_version": len(state["applied_reviews"]) + 1, "stopped": state["stopped"]})
    rid, comment = str(decision["review_id"]), str(decision["comment"])
    if rid in state["applied_reviews"]:
        raise ValueError(f"review {rid} was already applied")  # the driver never resumes twice; a bug if reached
    text = REVISION_NOTE + comment
    last = state["messages"][-1] if state["messages"] else None
    if isinstance(last, ModelMessage) and last.calls:
        # The model's last turn (its submit_findings) has had no answer yet: answer it with the reviewer's request.
        message = ToolResultMessage(tuple(ToolResponse(c.id, c.name, {"status": "revision_requested", "reviewer_comment": text}) for c in last.calls))
    else:
        message = UserMessage(text)
    return {"messages": [message], "applied_reviews": [rid],
            "trace": [TraceStep(state["turn"], "notice", {"message": "reviewer requested a revision", "review_id": rid})],
            "stopped": None, "error_code": None, "validated": None, "step": None, "pending": [],
            "turn_cap": state["turn"] + config.ASSESSMENT_REVISION_TURNS, "tool_cap": state["tool_calls"] + config.ASSESSMENT_REVISION_TOOL_CALLS}


# --- routing -----------------------------------------------------------------------------------------


def after_tools(state: AgentState) -> str:
    return "submission" if loop.submit_calls(state["step"].calls) else "feedback"


def build(review_step: bool = False) -> StateGraph:
    """review_step=False: every stop ends the run (POST /agent/assess). True: every stop goes to `review`."""
    stop = "review" if review_step else END

    def after_limits(state: AgentState) -> str:
        return stop if state["stopped"] else "model"

    def after_model(state: AgentState) -> str:
        if state["stopped"]:
            return stop
        return "tools" if state["step"].calls else "nudge"

    def after_submission(state: AgentState) -> str:
        return stop if state["stopped"] else "feedback"

    g = StateGraph(AgentState, context_schema=AgentDeps)
    g.add_node("limits", limits)
    g.add_node("model", model)
    g.add_node("nudge", nudge)
    g.add_node("tools", tools)
    g.add_node("submission", submission)
    g.add_node("feedback", feedback)
    g.add_edge(START, "limits")
    g.add_conditional_edges("limits", after_limits, ["model", stop])
    g.add_conditional_edges("model", after_model, ["tools", "nudge", stop])
    g.add_edge("nudge", "limits")
    g.add_conditional_edges("tools", after_tools, ["submission", "feedback"])
    g.add_conditional_edges("submission", after_submission, ["feedback", stop])
    g.add_edge("feedback", "limits")
    if review_step:
        g.add_node("review", review)
        g.add_edge("review", "limits")
    return g


GRAPH = build().compile()  # no checkpointer: nothing outlives the request


def compile_persistent(checkpointer):
    """The same steps plus the review pause, checkpointed after every node (thread_id = assessment id)."""
    return build(review_step=True).compile(checkpointer=checkpointer)


def recursion_limit(max_turns: int) -> int:
    """A safety net above the longest legal run (every turn on its longest path, plus the final limits check);
    the turn and tool budgets are enforced by the nodes, so reaching it would be a bug, never a stop reason."""
    return NODES_PER_TURN * max_turns + 2


def initial_state(question: str, ctx: DocumentContext, max_turns: int, max_tool_calls: int) -> AgentState:
    return {
        "messages": [UserMessage(loop.introduction(question, ctx))], "trace": [], "evidence": [], "submit_rejections": [],
        "refs": {}, "rejected_seen": {}, "step": None, "pending": [], "turn": 0, "tool_calls": 0, "refused": 0,
        "usage": {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}, "salary_match": None, "validated": None,
        "stopped": None, "error_code": None, "turn_cap": max_turns, "tool_cap": max_tool_calls, "applied_reviews": [],
    }


def agent_run(final: dict, elapsed_ms: float) -> AgentRun:
    stopped: StopReason = final["stopped"]
    return AgentRun("completed" if stopped == "completed" else "incomplete", stopped, final["error_code"], final["validated"],
                    final["submit_rejections"], final["evidence"], final["trace"], final["salary_match"], final["turn"],
                    final["tool_calls"], final["refused"], final["usage"], elapsed_ms)


async def run(state, llm: ToolCallingClient, registry: Registry, ctx: DocumentContext, question: str, *,
              max_turns: int = config.AGENT_MAX_TURNS, max_tool_calls: int = config.AGENT_MAX_TOOL_CALLS,
              deadline_seconds: float = config.AGENT_DEADLINE_SECONDS) -> AgentRun:
    """Same signature and result as loop.run."""
    started = time.perf_counter()
    deps = AgentDeps(state, llm, registry, ctx, loop.declarations_for(registry, ctx), max_turns, max_tool_calls, deadline_seconds, started)
    with tracing_context(enabled=False):
        final = await GRAPH.ainvoke(initial_state(question, ctx, max_turns, max_tool_calls),
                                    {"recursion_limit": recursion_limit(max_turns), "callbacks": []}, context=deps)
    return agent_run(final, (time.perf_counter() - started) * 1000)
