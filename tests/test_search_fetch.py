import json
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agent.graph import route_after_fetch
from agent.nodes.broaden import broaden_node
from agent.nodes.fetch_postings import (
    MIN_POSTINGS,
    dedupe_and_filter_postings,
    fetch_postings_node,
)
from agent.schemas import HiringRequest, Posting
from agent.tools.jsearch import (
    JSearchClient,
    make_search_jobs_tool,
    normalize_posting,
    normalize_response,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "jsearch_data_analyst_bangalore.json"


def test_normalizer_on_saved_fixture():
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    postings, cursor = normalize_response(payload)

    assert len(postings) == 10
    assert isinstance(cursor, str) and len(cursor) > 10
    first = postings[0]
    assert first.id
    assert first.title == "ISC C-BOM Data Analyst"
    assert first.employer == "Alstom"
    assert first.city == "Bengaluru"
    assert first.country == "IN"
    assert first.is_remote is False
    assert first.salary_min is None
    assert first.salary_currency is None


def test_normalizer_tolerant_to_missing_fields():
    minimal = normalize_posting({"job_title": "Data Analyst"})
    assert minimal.id
    assert minimal.title == "Data Analyst"
    assert minimal.description == ""
    assert minimal.qualifications == []
    assert minimal.salary_min is None


def test_dedupe_and_irrelevant_title_filtering():
    postings = [
        Posting(id="1", title="Data Analyst", employer="Acme", city="Bangalore"),
        Posting(id="1", title="Data Analyst", employer="Acme", city="Bangalore"),
        Posting(id="2", title="data analyst", employer="acme", city="bangalore"),
        Posting(id="3", title="Senior Business Intelligence Analyst", employer="Beta", city="Bangalore"),
        Posting(id="4", title="Delivery Driver", employer="Logistics", city="Bangalore"),
        Posting(id="5", title="Mechanical Engineer", employer="Motors", city="Bangalore"),
    ]
    filtered = dedupe_and_filter_postings(
        postings,
        role="Data Analyst",
        variants=["Data Analyst", "Business Intelligence Analyst"],
    )
    ids = [p.id for p in filtered]
    assert ids == ["1", "3"]


def test_route_after_fetch():
    few = [{"id": str(i)} for i in range(MIN_POSTINGS - 1)]
    enough = [{"id": str(i)} for i in range(MIN_POSTINGS)]

    assert route_after_fetch({"postings": few, "fetch_attempts": 1}) == "broaden"
    assert route_after_fetch({"postings": few, "fetch_attempts": 2}) == "broaden"
    assert route_after_fetch({"postings": few, "fetch_attempts": 3}) == "fan_out_skills"
    assert route_after_fetch({"postings": enough, "fetch_attempts": 1}) == "fan_out_skills"


def test_broaden_changes_and_assumptions():
    req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")
    plan = {
        "title_variants": ["Data Analyst"],
        "location": "Bangalore",
        "country_code": "in",
        "date_posted": "month",
        "target_postings": 50,
        "max_pages": 8,
    }

    out1 = broaden_node({"request": req, "search_plan": plan, "fetch_attempts": 1})
    plan1 = out1["search_plan"]
    assert len(plan1["title_variants"]) > 1
    assert plan1["date_posted"] == "all"
    assert len(out1["assumptions"]) >= 2

    out2 = broaden_node({"request": req, "search_plan": plan1, "fetch_attempts": 2})
    plan2 = out2["search_plan"]
    assert plan2["location"] == "Karnataka"
    assert any("Karnataka" in a for a in out2["assumptions"])


def test_page_budget_and_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-key")
    calls = {"count": 0}
    sample_payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, json=sample_payload)

    client = JSearchClient(
        max_pages=1,
        cache_dir=tmp_path,
        offline=False,
        transport=httpx.MockTransport(handler),
    )

    # Live call consumes 1 page
    _, cached1 = client.search_raw(query="data analyst in bangalore", country="in", date_posted="month")
    assert cached1 is False
    assert client.pages_used == 1
    assert client.pages_remaining == 0

    # Same query hits cache (free, does not fail budget)
    _, cached2 = client.search_raw(query="data analyst in bangalore", country="in", date_posted="month")
    assert cached2 is True
    assert calls["count"] == 1

    # Different query with 0 budget left raises JSearchError
    try:
        client.search_raw(query="bi analyst in bangalore", country="in", date_posted="month")
        assert False, "Expected budget error"
    except Exception as exc:
        assert "budget" in str(exc).lower()


def test_tool_returns_error_string_on_api_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-key")

    def fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"message": "Forbidden"})

    client = JSearchClient(
        max_pages=2,
        cache_dir=tmp_path,
        offline=False,
        transport=httpx.MockTransport(fail_handler),
    )
    tool = make_search_jobs_tool(client)
    output = tool.invoke({"query": "data analyst in bangalore", "country": "in"})
    assert isinstance(output, str)
    assert output.startswith("ERROR:")


def test_fetch_postings_node_tool_loop_with_fake_llm(tmp_path):
    sample_payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    client = JSearchClient(
        max_pages=2,
        cache_dir=tmp_path,
        offline=False,
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=sample_payload)),
    )

    step = {"n": 0}

    class FakeToolLLM:
        def bind_tools(self, _tools: Any):
            def _invoke(_msgs: Any):
                step["n"] += 1
                if step["n"] == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "search_jobs",
                                "args": {
                                    "query": "data analyst in bangalore",
                                    "country": "in",
                                    "date_posted": "month",
                                    "num_pages": 1,
                                },
                                "id": "call_1",
                            }
                        ],
                    )
                return AIMessage(content="Fetched 10 postings.", tool_calls=[])

            return RunnableLambda(_invoke)

    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
        "search_plan": {
            "title_variants": ["Data Analyst"],
            "location": "Bangalore",
            "country_code": "in",
            "date_posted": "month",
            "target_postings": 40,
            "max_pages": 2,
        },
        "postings": [],
        "fetch_attempts": 0,
        "pages_used": 0,
    }

    import os
    old_key = os.environ.get("RAPIDAPI_KEY")
    os.environ["RAPIDAPI_KEY"] = "test-key"
    try:
        out = fetch_postings_node(state, llm=FakeToolLLM(), jsearch_client=client)
    finally:
        if old_key is None:
            os.environ.pop("RAPIDAPI_KEY", None)
        else:
            os.environ["RAPIDAPI_KEY"] = old_key

    assert len(out["postings"]) == 10
    assert out["fetch_attempts"] == 1
    assert out["pages_used"] == 1
    assert len(out["run_notes"]) == 1
