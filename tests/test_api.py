import time
from typing import Any

from fastapi.testclient import TestClient

from agent.llm import LLMUnavailableError
from agent.schemas import HiringRequest, IntakeResult
from agent.tools.jsearch import JSearchClient
from api.main import create_app
from tests.test_intake_clarify import FakeStructuredLLM


def _offline_client() -> JSearchClient:
    return JSearchClient(max_pages=0, offline=True)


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


def test_health_endpoint():
    app = create_app(
        llm=FakeStructuredLLM(
            lambda _pv: IntakeResult(
                request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
                is_clear=True,
                questions=[],
            )
        ),
        jsearch_client=_offline_client(),
    )
    client = TestClient(app)
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json() == {
        "name": "Talent Market Scout API",
        "health": "/health",
        "docs": "/docs",
    }
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_unknown_thread_id_returns_404():
    app = create_app(
        llm=FakeStructuredLLM(
            lambda _pv: IntakeResult(
                request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
                is_clear=True,
                questions=[],
            )
        ),
        jsearch_client=_offline_client(),
    )
    client = TestClient(app)
    assert client.get("/runs/nonexistent-id").status_code == 404
    assert client.post("/runs/nonexistent-id/resume", json={"value": ["a"]}).status_code == 404


def test_api_clear_request_flow():
    def responder(_pv):
        return IntakeResult(
            request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            is_clear=True,
            questions=[],
        )

    app = create_app(llm=FakeStructuredLLM(responder), jsearch_client=_offline_client())
    client = TestClient(app)

    create_resp = client.post(
        "/runs",
        json={"request": "Data Analyst, Bangalore", "require_plan_approval": False},
    )
    assert create_resp.status_code == 200
    body = create_resp.json()
    assert body["status"] == "running"
    thread_id = body["thread_id"]

    state = _poll_until_settled(client, thread_id)
    assert state["status"] == "done"
    assert state["brief"] is not None
    assert state["brief_markdown"] is not None
    assert "Data Analyst" in state["brief_markdown"]


def test_api_clarify_then_plan_approval_and_bad_resume():
    calls = {"count": 0}

    def responder(_pv):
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

    app = create_app(llm=FakeStructuredLLM(responder), jsearch_client=_offline_client())
    client = TestClient(app)

    create_resp = client.post(
        "/runs",
        json={"request": "Engineer, Texas", "require_plan_approval": True},
    )
    assert create_resp.status_code == 200
    thread_id = create_resp.json()["thread_id"]

    waiting_clarify = _poll_until_settled(client, thread_id)
    assert waiting_clarify["status"] == "waiting"
    assert waiting_clarify["interrupt"]["type"] == "clarify"
    assert len(waiting_clarify["interrupt"]["payload"]["questions"]) == 2

    # Bad resume: wrong type (dict instead of list) and wrong length
    bad_type = client.post(f"/runs/{thread_id}/resume", json={"value": {"approve": True}})
    assert bad_type.status_code == 422

    bad_len = client.post(f"/runs/{thread_id}/resume", json={"value": ["software"]})
    assert bad_len.status_code == 422

    # Valid clarify resume
    resume_clarify = client.post(f"/runs/{thread_id}/resume", json={"value": ["software", "austin"]})
    assert resume_clarify.status_code == 200

    waiting_plan = _poll_until_settled(client, thread_id)
    assert waiting_plan["status"] == "waiting"
    assert waiting_plan["interrupt"]["type"] == "plan_approval"
    assert "plan" in waiting_plan["interrupt"]["payload"]

    # Bad resume for plan_approval (list instead of dict)
    bad_plan_resume = client.post(f"/runs/{thread_id}/resume", json={"value": ["yes"]})
    assert bad_plan_resume.status_code == 422

    # Valid plan_approval resume
    resume_plan = client.post(f"/runs/{thread_id}/resume", json={"value": {"approve": True}})
    assert resume_plan.status_code == 200

    done = _poll_until_settled(client, thread_id)
    assert done["status"] == "done"
    assert done["brief"] is not None
    assert done["brief_markdown"] is not None


def test_api_llm_unavailable_sets_error_status():
    def failing_responder(_pv):
        raise LLMUnavailableError("429 quota exceeded")

    app = create_app(llm=FakeStructuredLLM(failing_responder), jsearch_client=_offline_client())
    client = TestClient(app)

    create_resp = client.post("/runs", json={"request": "Data Analyst, Bangalore"})
    assert create_resp.status_code == 200
    thread_id = create_resp.json()["thread_id"]

    state = _poll_until_settled(client, thread_id)
    assert state["status"] == "error"
    assert state["error"] == "Model quota exhausted, try again later"


def test_empty_allowed_origins_falls_back_to_default(monkeypatch):
    from api.main import _allowed_origins

    monkeypatch.setenv("ALLOWED_ORIGINS", "")
    assert _allowed_origins() == ["http://localhost:3000"]

    monkeypatch.setenv("ALLOWED_ORIGINS", " ,  ")
    assert _allowed_origins() == ["http://localhost:3000"]
