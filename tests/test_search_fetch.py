import json
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agent.graph import build_graph, route_after_fetch
from agent.nodes.broaden import broaden_node
from agent.nodes.fetch_postings import (
    MIN_POSTINGS,
    dedupe_and_filter_postings,
    fetch_postings_node,
)
from agent.schemas import (
    HiringRequest,
    IntakeResult,
    MarketBrief,
    Posting,
    SearchPlan,
)
from agent.tools.jsearch import (
    JSearchClient,
    extract_salary_from_text,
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
    assert out["pages_used"] == 2
    assert len(out["run_notes"]) == 2


def test_jsearch_429_then_success(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-key")
    sample_payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    attempts = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, json={"message": "Rate limit exceeded"})
        return httpx.Response(200, json=sample_payload)

    client = JSearchClient(
        max_pages=2,
        cache_dir=tmp_path,
        offline=False,
        transport=httpx.MockTransport(handler),
    )
    payload, from_cache = client.search_raw(query="data analyst in bangalore", country="in")
    assert attempts["count"] == 2
    assert from_cache is False
    assert client.pages_used == 1
    postings, _ = normalize_response(payload)
    assert len(postings) == 10


def test_jsearch_down_completely_produces_brief(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-key")
    monkeypatch.setenv("MAX_PAGES_PER_RUN", "8")

    def always_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"message": "Internal Server Error"})

    client = JSearchClient(
        max_pages=8,
        cache_dir=tmp_path,
        offline=False,
        transport=httpx.MockTransport(always_500),
    )

    class FakeGraphLLM:
        def with_structured_output(self, schema, **_kwargs):
            def _invoke(_prompt_val):
                if schema is IntakeResult:
                    return IntakeResult(
                        request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
                        is_clear=True,
                        questions=[],
                    )
                if schema is SearchPlan:
                    return SearchPlan(
                        title_variants=["Data Analyst"],
                        location="Bangalore",
                        country_code="in",
                        date_posted="month",
                        target_postings=40,
                        max_pages=8,
                    )
                if schema is MarketBrief:
                    raise AssertionError("write_brief LLM call should be skipped when 0 postings are retrieved")
                raise AssertionError(f"Unexpected schema {schema}")

            return RunnableLambda(_invoke)

        def bind_tools(self, _tools):
            def _invoke(msgs):
                if len(msgs) <= 2:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "search_jobs",
                                "args": {"query": "data analyst in bangalore", "country": "in", "num_pages": 1},
                                "id": "call_down",
                            }
                        ],
                    )
                return AIMessage(content="API failed.", tool_calls=[])

            return RunnableLambda(_invoke)

    graph = build_graph(llm=FakeGraphLLM(), jsearch_client=client)
    result = graph.invoke(
        {
            "raw_request": "Data Analyst, Bangalore",
            "clarification_round": 0,
            "qa_log": [],
            "assumptions": [],
            "postings": [],
            "fetch_attempts": 0,
            "pages_used": 0,
            "extracted_skills": [],
            "run_notes": [],
        },
        config={"configurable": {"thread_id": "jsearch-down-test"}},
    )
    brief = result["brief"]
    assert brief["run_notes"]["postings_analysed"] == 0
    assert brief["run_notes"]["fetch_attempts"] == 3
    assert brief["run_notes"]["outlook_score"]["thin_supply_after_broaden"] == 0
    assert brief["hiring_outlook"]["label"] == "Competitive"
    assert "Not assessed: no postings could be retrieved" in brief["hiring_outlook"]["reason"]
    assert "treat this label as a placeholder" in brief["hiring_outlook"]["reason"]
    assert "could not be completed" in brief["summary"]
    assert all(ins["confidence"] == "Low" for ins in brief["insights"])
    assert all("could not be assessed" in ins["text"] for ins in brief["insights"])
    assert any("failed:" in q for q in brief["run_notes"]["queries_run"])


def test_fetch_postings_continues_after_early_model_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-key")
    sample_payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    call_idx = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_idx["n"] += 1
        # Give distinct IDs per call so dedupe keeps them all
        jobs = []
        for idx, raw_job in enumerate(sample_payload["data"]["jobs"]):
            j = dict(raw_job)
            j["job_id"] = f"job-{call_idx['n']}-{idx}"
            j["employer_name"] = f"Employer {call_idx['n']}-{idx}"
            jobs.append(j)
        return httpx.Response(200, json={"data": {"jobs": jobs, "cursor": f"cur-{call_idx['n']}"}})

    client = JSearchClient(
        max_pages=4,
        cache_dir=tmp_path,
        offline=False,
        transport=httpx.MockTransport(handler),
    )

    step = {"n": 0}

    class EarlyStopLLM:
        def bind_tools(self, _tools):
            def _invoke(_msgs):
                step["n"] += 1
                if step["n"] == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "search_jobs",
                                "args": {"query": "data analyst in bangalore", "country": "in", "num_pages": 1},
                                "id": "c1",
                            }
                        ],
                    )
                return AIMessage(content="Done early.", tool_calls=[])

            return RunnableLambda(_invoke)

    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
        "search_plan": {
            "title_variants": ["Data Analyst", "BI Analyst"],
            "location": "Bangalore",
            "country_code": "in",
            "date_posted": "month",
            "target_postings": 25,
            "max_pages": 4,
        },
        "postings": [],
        "fetch_attempts": 0,
        "pages_used": 0,
    }
    out = fetch_postings_node(state, llm=EarlyStopLLM(), jsearch_client=client)
    assert len(out["postings"]) >= 25
    assert out["pages_used"] == 3


def test_query_log_page_labels_per_query_and_ignores_foreign_cursor(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-key")
    sample_payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    idx = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        idx["n"] += 1
        return httpx.Response(200, json={"data": {"jobs": sample_payload["data"]["jobs"][:2], "cursor": f"c{idx['n']}"}})

    client = JSearchClient(max_pages=5, cache_dir=tmp_path, offline=False, transport=httpx.MockTransport(handler))
    qlog: list[dict[str, Any]] = []
    tool = make_search_jobs_tool(client, query_log=qlog)

    tool.invoke({"query": "software engineer in austin", "country": "us", "num_pages": 1})
    tool.invoke({"query": "software engineer in austin", "country": "us", "num_pages": 1, "cursor": "c1"})
    # Passing c1/c2 to a brand-new query must still log page 1 and not reuse the foreign cursor
    tool.invoke({"query": "software developer in austin", "country": "us", "num_pages": 1, "cursor": "c2"})
    tool.invoke({"query": "software developer in austin", "country": "us", "num_pages": 1, "cursor": "c3"})

    assert [e["page_label"] for e in qlog] == ["1", "2 via cursor", "1", "2 via cursor"]
    assert qlog[2]["cursor"] == ""
    assert qlog[3]["cursor"] == "c3"


def test_all_queries_failed_offline_cache_miss_returns_placeholder(tmp_path):
    client = JSearchClient(max_pages=8, cache_dir=tmp_path, offline=True)

    class FakeOfflineGraphLLM:
        def with_structured_output(self, schema, **_kwargs):
            def _invoke(_prompt_val):
                if schema is IntakeResult:
                    return IntakeResult(
                        request=HiringRequest(role="Software Engineer", location="Austin", country_code="us"),
                        is_clear=True,
                        questions=[],
                    )
                if schema is SearchPlan:
                    return SearchPlan(
                        title_variants=["Software Engineer"],
                        location="Austin",
                        country_code="us",
                        date_posted="month",
                        target_postings=40,
                        max_pages=8,
                    )
                if schema is MarketBrief:
                    raise AssertionError("write_brief LLM call must be skipped when 0 postings are retrieved")
                raise AssertionError(f"Unexpected schema {schema}")

            return RunnableLambda(_invoke)

        def bind_tools(self, _tools):
            def _invoke(msgs):
                if len(msgs) <= 2:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "search_jobs",
                                "args": {"query": "software engineer in austin, texas", "country": "us", "num_pages": 1},
                                "id": "call_offline",
                            }
                        ],
                    )
                return AIMessage(content="Offline cache miss.", tool_calls=[])

            return RunnableLambda(_invoke)

    graph = build_graph(llm=FakeOfflineGraphLLM(), jsearch_client=client)
    result = graph.invoke(
        {
            "raw_request": "Software Engineer, Austin",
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
        },
        config={"configurable": {"thread_id": "offline-all-failed-test"}},
    )
    brief = result["brief"]
    assert brief["run_notes"]["postings_analysed"] == 0
    assert brief["run_notes"]["outlook_score"]["thin_supply_after_broaden"] == 0
    assert brief["hiring_outlook"]["label"] == "Competitive"
    assert "offline mode enabled with no cached results" in brief["hiring_outlook"]["reason"]
    assert "treat this label as a placeholder" in brief["hiring_outlook"]["reason"]
    assert all(ins["confidence"] == "Low" for ins in brief["insights"])


def test_extract_salary_from_text_conservative():
    assert extract_salary_from_text("Base salary range is $120,000 - $150,000 per year.") == (
        120000.0,
        150000.0,
        "YEAR",
        "USD",
    )
    assert extract_salary_from_text("Pay rate: $32.00 - $44.00 per hour.") == (
        32.0,
        44.0,
        "HOUR",
        "USD",
    )
    assert extract_salary_from_text("CTC: 12 - 18 LPA depending on experience.") == (
        1200000.0,
        1800000.0,
        "YEAR",
        "INR",
    )
    # CAD should not be tagged as USD; non-salary revenue/bonus should be ignored
    assert extract_salary_from_text("Expected range is $96,400 and $142,660 CAD per Year.") == (
        None,
        None,
        None,
        None,
    )
    assert extract_salary_from_text("Signing bonus of $25,000 - $35,000 for new hires.") == (
        None,
        None,
        None,
        None,
    )
    assert extract_salary_from_text("Company revenue of $100,000 - $200,000 annually.") == (
        None,
        None,
        None,
        None,
    )
    # Structured salary takes precedence over text in normalize_posting
    p_structured = normalize_posting(
        {
            "job_id": "1",
            "job_title": "Engineer",
            "job_min_salary": 100000,
            "job_max_salary": 130000,
            "job_salary_period": "YEAR",
            "job_salary_currency": "USD",
            "job_description": "Salary is $150,000 - $180,000 per year.",
        }
    )
    assert p_structured.salary_min == 100000.0
    assert p_structured.salary_source == "structured"

    p_text = normalize_posting(
        {
            "job_id": "2",
            "job_title": "Engineer",
            "job_description": "Salary is $150,000 - $180,000 per year.",
        }
    )
    assert p_text.salary_min == 150000.0
    assert p_text.salary_source == "text"


def test_relevance_drops_unrelated_single_token_match():
    postings = [
        Posting(id="1", title="Marine Biologist", employer="OceanLab", city="Shimla"),
        Posting(
            id="2",
            title="Graduate Apprentice (Chemistry/Biology/Physics/Biotechnology/Marine Biology)",
            employer="NIOT",
        ),
        Posting(
            id="3",
            title="Field Ecologist and Wildlife/Fisheries Biologist (Remote)",
            employer="crewlia",
        ),
    ]
    filtered = dedupe_and_filter_postings(
        postings,
        role="Marine Biologist",
        variants=["Marine Biologist", "Marine Scientist", "Oceanographer"],
    )
    ids = [p.id for p in filtered]
    assert ids == ["1", "2"]


def test_cache_key_normalized_case_and_whitespace(tmp_path):
    sample_payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=sample_payload)

    import os
    old_key = os.environ.get("RAPIDAPI_KEY")
    os.environ["RAPIDAPI_KEY"] = "test-key"
    try:
        client = JSearchClient(
            max_pages=4,
            cache_dir=tmp_path,
            offline=False,
            transport=httpx.MockTransport(handler),
        )
        _, c1 = client.search_raw(query="Software Engineer in Austin", country="US", date_posted="Month")
        _, c2 = client.search_raw(query="  software   engineer in austin ", country="us", date_posted="month")
        assert c1 is False
        assert c2 is True
        assert calls["n"] == 1
    finally:
        if old_key is None:
            os.environ.pop("RAPIDAPI_KEY", None)
        else:
            os.environ["RAPIDAPI_KEY"] = old_key
