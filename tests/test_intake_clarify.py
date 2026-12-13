import warnings
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import build_graph, route_after_intake
from agent.schemas import (
    HiringOutlook,
    HiringRequest,
    Insight,
    IntakeResult,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
    SkillBatchResult,
)
from agent.tools.jsearch import JSearchClient


class FakeStructuredLLM:
    """Fake chat model supporting .with_structured_output() and .bind_tools() for offline tests."""

    def __init__(self, responder):
        self._responder = responder

    def with_structured_output(self, schema: Any, **_kwargs: Any):
        if schema is SearchPlan:
            def _plan(_prompt_value):
                return SearchPlan(
                    title_variants=["Data Analyst", "BI Analyst"],
                    location="Bangalore",
                    country_code="in",
                    date_posted="month",
                    target_postings=40,
                    max_pages=1,
                )
            return RunnableLambda(_plan)
        if schema is SkillBatchResult:
            return RunnableLambda(lambda _pv: SkillBatchResult(items=[]))
        if schema is MarketBrief:
            def _brief(_pv):
                return MarketBrief(
                    summary="Test summary.",
                    insights=[
                        Insight(text="Demand", dimension="demand", confidence="Low", posting_count=0),
                        Insight(text="Pay", dimension="pay", confidence="Low", posting_count=0),
                        Insight(text="Skills", dimension="skills", confidence="Low", posting_count=0),
                    ],
                    recommendations=Recommendations(job_title="Data Analyst", top_skills=[]),
                    hiring_outlook=HiringOutlook(label="Hard to fill", reason="Few postings."),
                    run_notes=RunNotes(postings_analysed=0, fetch_attempts=1),
                )
            return RunnableLambda(_brief)
        return RunnableLambda(self._responder)

    def bind_tools(self, _tools: Any):
        return RunnableLambda(lambda _msgs: AIMessage(content="done", tool_calls=[]))


def _offline_client() -> JSearchClient:
    return JSearchClient(max_pages=0, offline=True)


def test_route_after_intake_clear():
    assert route_after_intake({"is_clear": True, "clarification_round": 0}) == "plan_search"


def test_route_after_intake_needs_clarification():
    assert route_after_intake({"is_clear": False, "clarification_round": 0}) == "clarify"
    assert route_after_intake({"is_clear": False, "clarification_round": 1}) == "clarify"


def test_route_after_intake_hits_two_round_cap():
    assert route_after_intake({"is_clear": False, "clarification_round": 2}) == "plan_search"
    assert route_after_intake({"is_clear": False, "clarification_round": 3}) == "plan_search"


def test_clear_request_skips_clarification():
    def responder(_prompt_value):
        return IntakeResult(
            request=HiringRequest(
                role="Data Analyst",
                location="Bangalore",
                country_code="in",
            ),
            is_clear=True,
            questions=[],
        )

    graph = build_graph(llm=FakeStructuredLLM(responder), checkpointer=MemorySaver(), jsearch_client=_offline_client())
    config = {"configurable": {"thread_id": "test-clear"}}
    result = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "clarification_round": 0},
        config=config,
    )

    assert "__interrupt__" not in result
    assert result["request"].role == "Data Analyst"
    assert result["request"].country_code == "in"
    assert result["request"].currency == "INR"
    assert result["clarification_round"] == 0
    assert any("INR" in a for a in result["assumptions"])


def test_single_round_clarification_resolves():
    calls = {"count": 0}

    def responder(_prompt_value):
        calls["count"] += 1
        if calls["count"] == 1:
            return IntakeResult(
                request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
                is_clear=False,
                questions=["Which engineering discipline?", "Which city in Texas?"],
            )
        return IntakeResult(
            request=HiringRequest(role="Software Engineer", location="Austin, TX", country_code="us"),
            is_clear=True,
            questions=[],
        )

    graph = build_graph(llm=FakeStructuredLLM(responder), checkpointer=MemorySaver(), jsearch_client=_offline_client())
    config = {"configurable": {"thread_id": "test-1-round"}}

    first = graph.invoke(
        {"raw_request": "Engineer, Texas", "clarification_round": 0},
        config=config,
    )
    assert "__interrupt__" in first
    assert first["__interrupt__"][0].value["type"] == "clarify"

    final = graph.invoke(Command(resume=["Software", "Austin"]), config=config)
    assert "__interrupt__" not in final
    assert final["clarification_round"] == 1
    assert final["request"].role == "Software Engineer"
    assert final["request"].location == "Austin, TX"
    assert len(final["qa_log"]) == 2


def test_two_round_clarification_cap_applies_defaults():
    calls = {"count": 0}

    def always_vague(_prompt_value):
        calls["count"] += 1
        # Simulate real LLM returning is_clear=True at cap while keeping broad role/location.
        return IntakeResult(
            request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
            is_clear=calls["count"] >= 3,
            questions=[] if calls["count"] >= 3 else ["Which discipline?", "Which city?"],
        )

    graph = build_graph(llm=FakeStructuredLLM(always_vague), checkpointer=MemorySaver(), jsearch_client=_offline_client())
    config = {"configurable": {"thread_id": "test-cap"}}

    r1 = graph.invoke(
        {"raw_request": "Engineer, Texas", "clarification_round": 0},
        config=config,
    )
    assert "__interrupt__" in r1

    r2 = graph.invoke(Command(resume=["not sure", "anything"]), config=config)
    assert "__interrupt__" in r2

    r3 = graph.invoke(Command(resume=["not sure", "anything"]), config=config)
    assert "__interrupt__" not in r3
    assert r3["clarification_round"] == 2
    assert r3["is_clear"] is True
    assert r3["request"].role == "Engineer"
    assert r3["request"].location == "Texas"
    assert r3["request"].currency == "USD"
    assumptions_text = " ".join(r3["assumptions"]).lower()
    assert "engineer" in assumptions_text
    assert "texas" in assumptions_text
    assert "usd" in assumptions_text
    assert len(r3["qa_log"]) == 4


def test_round_two_prompt_includes_unresolved_fields_only():
    seen_prompts: list[str] = []

    def responder(prompt_value):
        seen_prompts.append(prompt_value.to_string())
        if len(seen_prompts) == 1:
            return IntakeResult(
                request=HiringRequest(
                    role="Software Engineer",
                    location="Texas",
                    country_code="us",
                    seniority="senior",
                ),
                is_clear=False,
                questions=["Which city in Texas or remote?"],
            )
        return IntakeResult(
            request=HiringRequest(
                role="Software Engineer",
                location="Austin, TX",
                country_code="us",
                seniority="senior",
                remote=False,
            ),
            is_clear=True,
            questions=[],
        )

    graph = build_graph(llm=FakeStructuredLLM(responder), checkpointer=MemorySaver(), jsearch_client=_offline_client())
    config = {"configurable": {"thread_id": "test-unresolved-round2"}}

    r1 = graph.invoke(
        {"raw_request": "Senior Software Engineer, Texas", "clarification_round": 0},
        config=config,
    )
    assert "__interrupt__" in r1

    r2 = graph.invoke(Command(resume=["Austin, onsite"]), config=config)
    assert "__interrupt__" not in r2

    round2_prompt = seen_prompts[1]
    assert "Unresolved search-relevant fields: location, remote." in round2_prompt
    assert "never ask about skills, tools, or degrees" in round2_prompt.lower()


def test_strict_msgpack_pause_and_resume(monkeypatch):
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    calls = {"count": 0}

    def responder(_prompt_value):
        calls["count"] += 1
        if calls["count"] == 1:
            return IntakeResult(
                request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
                is_clear=False,
                questions=["Which engineering discipline?", "Which city in Texas?"],
            )
        return IntakeResult(
            request=HiringRequest(role="Software Engineer", location="Austin, TX", country_code="us"),
            is_clear=True,
            questions=[],
        )

    graph = build_graph(llm=FakeStructuredLLM(responder), jsearch_client=_offline_client())
    config = {"configurable": {"thread_id": "test-strict-msgpack"}}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = graph.invoke(
            {"raw_request": "Engineer, Texas", "clarification_round": 0},
            config=config,
        )
        assert "__interrupt__" in first

        final = graph.invoke(Command(resume=["Software", "Austin"]), config=config)

    msgpack_warnings = [
        str(w.message)
        for w in caught
        if "msgpack" in str(w.message).lower() or "unregistered" in str(w.message).lower()
    ]
    assert msgpack_warnings == []
    assert isinstance(final["request"], HiringRequest)
    assert final["request"].role == "Software Engineer"
    assert final["request"].location == "Austin, TX"
