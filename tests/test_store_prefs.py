import time
from typing import Any

from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from agent.analysis.markdown import render_brief_markdown
from agent.graph import build_graph
from agent.schemas import (
    HiringOutlook,
    HiringRequest,
    Insight,
    IntakeResult,
    MarketBrief,
    Recommendations,
    RunNotes,
)
from agent.store import load_user_prefs
from agent.tools.jsearch import JSearchClient
from api.main import create_app
from tests.test_intake_clarify import FakeStructuredLLM


def _offline_client() -> JSearchClient:
    return JSearchClient(max_pages=0, offline=True)


def _initial_state(raw_request: str) -> dict[str, Any]:
    return {
        "raw_request": raw_request,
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
        "preferences_used": [],
    }


def _poll_until_settled(client: TestClient, thread_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/runs/{thread_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] != "running":
            return data
        time.sleep(0.02)
    raise AssertionError(f"Run {thread_id} did not settle within {timeout}s")


def test_preferences_saved_from_clarify_answer_and_loaded_for_same_user_only():
    store = InMemoryStore()
    calls = {"n": 0}

    def responder(_pv):
        calls["n"] += 1
        if calls["n"] == 1:
            return IntakeResult(
                request=HiringRequest(role="Engineer", location="Bangalore", country_code="in"),
                is_clear=False,
                questions=["Remote or onsite?"],
            )
        if calls["n"] == 2:
            return IntakeResult(
                request=HiringRequest(
                    role="Data Analyst",
                    location="Bangalore",
                    country_code="in",
                    seniority="senior",
                    remote=True,
                ),
                is_clear=True,
                questions=[],
            )
        return IntakeResult(
            request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            is_clear=True,
            questions=[],
        )

    graph = build_graph(
        llm=FakeStructuredLLM(responder),
        jsearch_client=_offline_client(),
        store=store,
    )

    # Run 1 (user-a): clarify answer provides senior + remote
    cfg_a1 = {"configurable": {"thread_id": "t-a1", "user_id": "user-a", "require_plan_approval": False}}
    paused = graph.invoke(_initial_state("Engineer, Bangalore"), config=cfg_a1)
    assert "__interrupt__" in paused
    res1 = graph.invoke(Command(resume=["senior, remote"]), config=cfg_a1)
    assert "__interrupt__" not in res1
    assert load_user_prefs(store, "user-a") == {"seniority": "senior", "remote": True}

    # Run 2 (user-a): empty seniority/remote -> loads saved prefs
    cfg_a2 = {"configurable": {"thread_id": "t-a2", "user_id": "user-a", "require_plan_approval": False}}
    res2 = graph.invoke(_initial_state("Data Analyst, Bangalore"), config=cfg_a2)
    assert res2["request"].seniority == "senior"
    assert res2["request"].remote is True
    assert any("Using your saved preference: senior level." in a for a in res2["assumptions"])
    assert any("Using your saved preference: remote roles." in a for a in res2["assumptions"])
    assert res2["brief"]["run_notes"]["preferences_used"] == [
        "seniority: senior level",
        "remote: remote roles",
    ]
    md2 = render_brief_markdown(res2["brief"])
    assert "**Preferences Used:**" in md2

    # Run 3 (user-b): different user does not see user-a's prefs
    cfg_b1 = {"configurable": {"thread_id": "t-b1", "user_id": "user-b", "require_plan_approval": False}}
    res3 = graph.invoke(_initial_state("Data Analyst, Bangalore"), config=cfg_b1)
    assert res3["request"].seniority is None
    assert res3["request"].remote is None
    assert res3["brief"]["run_notes"]["preferences_used"] == []
    md3 = render_brief_markdown(res3["brief"])
    assert "**Preferences Used:**" not in md3


def test_saved_preferences_do_not_override_explicit_request():
    store = InMemoryStore()
    store.put(("prefs", "user-x"), "preferences", {"seniority": "senior", "remote": True})

    def responder(_pv):
        return IntakeResult(
            request=HiringRequest(
                role="Junior Data Analyst",
                location="Bangalore",
                country_code="in",
                seniority="junior",
                remote=False,
            ),
            is_clear=True,
            questions=[],
        )

    graph = build_graph(
        llm=FakeStructuredLLM(responder),
        jsearch_client=_offline_client(),
        store=store,
    )
    cfg = {"configurable": {"thread_id": "t-override", "user_id": "user-x", "require_plan_approval": False}}
    res = graph.invoke(_initial_state("Junior Data Analyst, Bangalore, onsite"), config=cfg)

    assert res["request"].seniority == "junior"
    assert res["request"].remote is False
    assert res["brief"]["run_notes"]["preferences_used"] == []
    assert load_user_prefs(store, "user-x") == {"seniority": "junior", "remote": False}


def test_differing_saved_currency_adds_assumption_and_defaults_never_saved():
    store = InMemoryStore()

    def responder_no_currency(_pv):
        return IntakeResult(
            request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            is_clear=True,
            questions=[],
        )

    graph = build_graph(
        llm=FakeStructuredLLM(responder_no_currency),
        jsearch_client=_offline_client(),
        store=store,
    )

    # Defaults (INR for Bangalore) must NOT be saved when user didn't mention currency
    cfg_def = {"configurable": {"thread_id": "t-def", "user_id": "user-def", "require_plan_approval": False}}
    res_def = graph.invoke(_initial_state("Data Analyst, Bangalore"), config=cfg_def)
    assert res_def["request"].currency == "INR"
    assert load_user_prefs(store, "user-def") == {}

    # Saved USD currency differs from Bangalore local INR -> adds note, keeps INR
    store.put(("prefs", "user-curr"), "preferences", {"currency": "USD"})
    cfg_curr = {"configurable": {"thread_id": "t-curr", "user_id": "user-curr", "require_plan_approval": False}}
    res_curr = graph.invoke(_initial_state("Data Analyst, Bangalore"), config=cfg_curr)
    assert res_curr["request"].currency == "INR"
    assert any(
        "Your saved currency is USD; figures are shown in INR (local) because no conversion is applied." in a
        for a in res_curr["assumptions"]
    )
    assert "currency: USD (kept local INR)" in res_curr["brief"]["run_notes"]["preferences_used"]


def test_api_prefs_get_and_delete():
    store = InMemoryStore()

    def responder(_pv):
        return IntakeResult(
            request=HiringRequest(
                role="Senior Data Analyst",
                location="Bangalore",
                country_code="in",
                seniority="senior",
                remote=True,
            ),
            is_clear=True,
            questions=[],
        )

    app = create_app(
        llm=FakeStructuredLLM(responder),
        jsearch_client=_offline_client(),
        store=store,
    )
    client = TestClient(app)

    create_resp = client.post(
        "/runs",
        json={
            "request": "Senior Data Analyst, Bangalore, remote",
            "require_plan_approval": False,
            "user_id": "u-api",
        },
    )
    assert create_resp.status_code == 200
    state = _poll_until_settled(client, create_resp.json()["thread_id"])
    assert state["status"] == "done"

    prefs_resp = client.get("/prefs/u-api")
    assert prefs_resp.status_code == 200
    assert prefs_resp.json() == {
        "user_id": "u-api",
        "preferences": {"seniority": "senior", "remote": True},
    }

    del_resp = client.delete("/prefs/u-api")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"user_id": "u-api", "preferences": {}}
    assert client.get("/prefs/u-api").json()["preferences"] == {}


def test_markdown_hides_preferences_used_when_empty():
    brief = MarketBrief(
        summary="Test summary.",
        insights=[
            Insight(text="Demand", dimension="demand", confidence="Low", posting_count=1),
            Insight(text="Pay", dimension="pay", confidence="Low", posting_count=0),
            Insight(text="Skills", dimension="skills", confidence="Low", posting_count=1),
        ],
        recommendations=Recommendations(job_title="Data Analyst", top_skills=[]),
        hiring_outlook=HiringOutlook(label="Competitive", reason="Steady demand across employers."),
        run_notes=RunNotes(postings_analysed=1, fetch_attempts=1, preferences_used=[]),
    )
    assert "**Preferences Used:**" not in render_brief_markdown(brief)
