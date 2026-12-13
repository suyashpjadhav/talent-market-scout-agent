from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import build_graph, route_after_plan_search
from agent.schemas import HiringRequest, IntakeResult
from agent.tools.jsearch import JSearchClient
from tests.test_intake_clarify import FakeStructuredLLM


def _clear_responder(_prompt_value):
    return IntakeResult(
        request=HiringRequest(
            role="Data Analyst",
            location="Bangalore",
            country_code="in",
        ),
        is_clear=True,
        questions=[],
    )


def _offline_client() -> JSearchClient:
    return JSearchClient(max_pages=0, offline=True)


def _initial_state() -> dict:
    return {
        "raw_request": "Data Analyst, Bangalore",
        "clarification_round": 0,
        "qa_log": [],
        "assumptions": [],
        "postings": [],
        "fetch_attempts": 0,
        "pages_used": 0,
        "search_succeeded": False,
        "search_errors": [],
        "extracted_skills": [],
        "run_notes": [],
    }


def test_route_after_plan_search_flag():
    assert route_after_plan_search({}, {"configurable": {"require_plan_approval": True}}) == "approve_plan"
    assert route_after_plan_search({}, {"configurable": {"require_plan_approval": False}}) == "fetch_postings"
    assert route_after_plan_search({}, {"configurable": {}}) == "fetch_postings"


def test_plan_approval_flag_off_skips_node():
    graph = build_graph(
        llm=FakeStructuredLLM(_clear_responder),
        checkpointer=MemorySaver(),
        jsearch_client=_offline_client(),
    )
    config = {"configurable": {"thread_id": "plan-flag-off", "require_plan_approval": False}}
    result = graph.invoke(_initial_state(), config=config)

    assert "__interrupt__" not in result
    assert result["brief"] is not None
    assert not any("approved" in note.lower() for note in result.get("run_notes", []))


def test_plan_approval_approve_as_is():
    graph = build_graph(
        llm=FakeStructuredLLM(_clear_responder),
        checkpointer=MemorySaver(),
        jsearch_client=_offline_client(),
    )
    config = {"configurable": {"thread_id": "plan-approve-asis", "require_plan_approval": True}}
    paused = graph.invoke(_initial_state(), config=config)

    assert "__interrupt__" in paused
    intr = paused["__interrupt__"][0]
    val = intr.value if hasattr(intr, "value") else intr
    assert val["type"] == "plan_approval"
    assert val["plan"]["title_variants"] == ["Data Analyst", "BI Analyst"]

    resumed = graph.invoke(Command(resume={"approve": True}), config=config)
    assert "__interrupt__" not in resumed
    assert resumed["search_plan"]["title_variants"][:2] == ["Data Analyst", "BI Analyst"]
    assert any("approved by user as proposed" in n.lower() for n in resumed["run_notes"])
    assert resumed["brief"] is not None


def test_plan_approval_approve_with_edits():
    graph = build_graph(
        llm=FakeStructuredLLM(_clear_responder),
        checkpointer=MemorySaver(),
        jsearch_client=_offline_client(),
    )
    config = {"configurable": {"thread_id": "plan-approve-edits", "require_plan_approval": True}}
    paused = graph.invoke(_initial_state(), config=config)
    assert "__interrupt__" in paused

    edited_plan = {
        "title_variants": ["Senior Data Analyst", "Analytics Engineer"],
        "location": "Bengaluru",
        "country_code": "IN",
        "date_posted": "week",
        "target_postings": 60,
        "max_pages": 2,
    }
    resumed = graph.invoke(Command(resume={"approve": True, "plan": edited_plan}), config=config)

    assert "__interrupt__" not in resumed
    assert resumed["search_plan"]["title_variants"][:2] == ["Senior Data Analyst", "Analytics Engineer"]
    assert resumed["search_plan"]["country_code"] == "in"
    assert resumed["search_plan"]["target_postings"] == 60
    assert any("with edits" in n.lower() for n in resumed["run_notes"])


def test_plan_approval_invalid_edit_falls_back():
    graph = build_graph(
        llm=FakeStructuredLLM(_clear_responder),
        checkpointer=MemorySaver(),
        jsearch_client=_offline_client(),
    )
    config = {"configurable": {"thread_id": "plan-invalid-edit", "require_plan_approval": True}}
    paused = graph.invoke(_initial_state(), config=config)
    assert "__interrupt__" in paused

    invalid_plan = {
        "title_variants": [],
        "location": "",
        "country_code": "in",
        "date_posted": "invalid_period",
        "target_postings": 999,
    }
    resumed = graph.invoke(Command(resume={"approve": True, "plan": invalid_plan}), config=config)

    assert "__interrupt__" not in resumed
    assert resumed["search_plan"]["title_variants"][:2] == ["Data Analyst", "BI Analyst"]
    assert any("invalid" in a.lower() and "kept original" in a.lower() for a in resumed["assumptions"])
    assert any("invalid edits ignored" in n.lower() for n in resumed["run_notes"])
