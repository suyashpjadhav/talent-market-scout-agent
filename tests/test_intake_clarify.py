import warnings
from typing import Any

from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import build_graph, route_after_intake
from agent.schemas import HiringRequest, IntakeResult


class FakeStructuredLLM:
    """Fake chat model supporting .with_structured_output() for offline tests."""

    def __init__(self, responder):
        self._responder = responder

    def with_structured_output(self, schema: Any):
        return RunnableLambda(self._responder)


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

    graph = build_graph(llm=FakeStructuredLLM(responder), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-clear"}}
    result = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "clarification_round": 0},
        config=config,
    )

    assert "__interrupt__" not in result
    assert result["request"].role == "Data Analyst"
    assert result["request"].country_code == "in"
    assert result["clarification_round"] == 0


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

    graph = build_graph(llm=FakeStructuredLLM(responder), checkpointer=MemorySaver())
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
    def always_vague(_prompt_value):
        return IntakeResult(
            request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
            is_clear=False,
            questions=["Which discipline?", "Which city?"],
        )

    graph = build_graph(llm=FakeStructuredLLM(always_vague), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-cap"}}

    r1 = graph.invoke(
        {"raw_request": "Engineer, Texas", "clarification_round": 0},
        config=config,
    )
    assert "__interrupt__" in r1

    r2 = graph.invoke(Command(resume=["not sure", "anywhere"]), config=config)
    assert "__interrupt__" in r2

    r3 = graph.invoke(Command(resume=["still not sure", "no preference"]), config=config)
    assert "__interrupt__" not in r3
    assert r3["clarification_round"] == 2
    assert r3["is_clear"] is True
    assert r3["request"].role == "Software Engineer"
    assert len(r3["assumptions"]) >= 1
    assert len(r3["qa_log"]) == 4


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

    graph = build_graph(llm=FakeStructuredLLM(responder))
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
