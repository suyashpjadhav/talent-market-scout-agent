import json
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agent.analysis.markdown import render_brief_markdown
from agent.analysis.numbers import (
    DAYS_PER_YEAR,
    HOURS_PER_YEAR,
    MONTHS_PER_YEAR,
    WEEKS_PER_YEAR,
    compute_numbers,
    compute_outlook_label,
    confidence_for_count,
)
from agent.analysis.skills import canonicalize_skill, display_skill_name, merge_skills
from agent.graph import build_graph
from agent.llm import invoke_structured
from agent.nodes.write_brief import write_brief_node
from agent.prompts import WRITE_BRIEF_PROMPT
from agent.schemas import (
    HiringOutlook,
    HiringRequest,
    Insight,
    IntakeResult,
    MarketBrief,
    Posting,
    PostingSkills,
    Recommendations,
    RunNotes,
    SearchPlan,
    SkillBatchResult,
)
from agent.tools.jsearch import JSearchClient, normalize_posting, redact


def test_salary_normalisation_and_edge_cases():
    now = datetime(2026, 12, 13, tzinfo=timezone.utc)
    postings = [
        # Hourly: 50 * 2080 = 104,000
        Posting(id="p1", title="Data Analyst", employer="A", salary_min=40, salary_max=60, salary_period="HOUR", salary_currency="USD", posted_at=now.isoformat()),
        # Daily: 400 * 260 = 104,000
        Posting(id="p2", title="Data Analyst", employer="B", salary_min=400, salary_period="DAY", salary_currency="USD", posted_at=now.isoformat()),
        # Weekly: 2000 * 52 = 104,000
        Posting(id="p3", title="Data Analyst", employer="C", salary_max=2000, salary_period="WEEK", salary_currency="USD", posted_at=now.isoformat()),
        # Monthly: 10000 * 12 = 120,000
        Posting(id="p4", title="Data Analyst", employer="D", salary_min=10000, salary_period="MONTH", salary_currency="USD", posted_at=now.isoformat()),
        # Annual: 140,000
        Posting(id="p5", title="Data Analyst", employer="E", salary_min=130000, salary_max=150000, salary_period="YEAR", salary_currency="USD", posted_at=(now - timedelta(days=15)).isoformat()),
        # Other currency excluded
        Posting(id="p6", title="Data Analyst", employer="F", salary_min=800000, salary_period="YEAR", salary_currency="INR", posted_at=(now - timedelta(days=45)).isoformat()),
        # No salary
        Posting(id="p7", title="Data Analyst", employer="G", posted_at=now.isoformat()),
    ]

    assert HOURS_PER_YEAR == 2080
    assert DAYS_PER_YEAR == 260
    assert WEEKS_PER_YEAR == 52
    assert MONTHS_PER_YEAR == 12

    res = compute_numbers(postings, target_currency="USD", now=now)
    comp = res["compensation"]
    assert comp["postings_with_pay"] == 5
    assert comp["excluded_other_currency"] == 1
    assert comp["median"] == 104000.0
    assert comp["p25"] == 104000.0
    assert comp["p75"] == 120000.0
    assert comp["confidence"] == "Low"
    assert round(comp["disclosure_rate"], 4) == round(5 / 7, 4)

    # 0 salaries and 1 salary
    res_zero = compute_numbers([Posting(id="z1", title="DA")], target_currency="INR", now=now)
    assert res_zero["compensation"]["median"] is None
    assert res_zero["compensation"]["p25"] is None

    res_one = compute_numbers([Posting(id="s1", title="DA", salary_min=1200000, salary_period="YEAR", salary_currency="INR")], target_currency="INR", now=now)
    assert res_one["compensation"]["median"] == 1200000.0
    assert res_one["compensation"]["p25"] == 1200000.0
    assert res_one["compensation"]["p75"] == 1200000.0

    # Fractional midpoints round to whole currency units
    res_frac = compute_numbers(
        [
            Posting(id="f1", title="DA", salary_min=175012, salary_max=175013, salary_period="YEAR", salary_currency="USD"),
        ],
        target_currency="USD",
        now=now,
    )
    assert res_frac["compensation"]["median"] == 175012.0
    assert res_frac["compensation"]["p25"] == 175012.0
    assert res_frac["compensation"]["p75"] == 175012.0


def test_skill_canonicalisation_and_dedupe():
    assert canonicalize_skill("Postgres") == "postgresql"
    assert canonicalize_skill("PostgreSQL.") == "postgresql"
    assert canonicalize_skill("JS") == "javascript"
    assert canonicalize_skill("MS Excel") == "excel"
    assert canonicalize_skill("ML") == "machine learning"

    extracted = [
        {"posting_id": "p1", "skills": ["Postgres", "PostgreSQL", "SQL", "MS Excel"]},
        {"posting_id": "p2", "skills": ["postgresql", "Python", "ML"]},
        {"posting_id": "p3", "skills": ["Postgres", "Python"]},
        {"posting_id": "p4", "skills": ["PostgreSQL", "PowerBI"]},
    ]
    merged = merge_skills(extracted, total_postings=4)
    by_name = {s["skill"]: s for s in merged["top_skills"]}
    assert by_name["postgresql"]["count"] == 4
    assert len(by_name["postgresql"]["sample_posting_ids"]) == 3
    assert by_name["python"]["count"] == 2
    assert by_name["excel"]["count"] == 1
    assert by_name["power bi"]["count"] == 1


def test_confidence_and_outlook_functions():
    assert confidence_for_count(30) == "High"
    assert confidence_for_count(29) == "Medium"
    assert confidence_for_count(10) == "Medium"
    assert confidence_for_count(9) == "Low"

    # 1) Large-pool role in a big metro with many recent postings and no pay premium -> Competitive
    label_metro, score_metro, bd_metro = compute_outlook_label(
        relevant_count=24,
        pages_fetched=4,
        distinct_employers=23,
        recency_30d_share=1.0,
        recency_7d_share=0.67,
        seniority_ask_share=0.25,
        above_median_pay_signal=False,
        fetch_attempts=1,
    )
    assert label_metro == "Competitive"
    assert 35 <= score_metro < 70
    assert bd_metro["total"] == score_metro

    # 2a) Hard to fill via senior-heavy asks + premium pay
    label_senior, _, _ = compute_outlook_label(
        relevant_count=30,
        pages_fetched=3,
        distinct_employers=20,
        recency_30d_share=0.9,
        recency_7d_share=0.5,
        seniority_ask_share=0.85,
        above_median_pay_signal=True,
        fetch_attempts=1,
    )
    assert label_senior == "Hard to fill"

    # 2b) Hard to fill via thin supply even after broadening + specialised/senior asks
    label_thin, _, _ = compute_outlook_label(
        relevant_count=6,
        pages_fetched=4,
        distinct_employers=5,
        recency_30d_share=0.8,
        recency_7d_share=0.5,
        seniority_ask_share=0.65,
        above_median_pay_signal=False,
        fetch_attempts=3,
    )
    assert label_thin == "Hard to fill"

    # 3) Few postings for a common role in a small location -> Favourable or Competitive, not Hard to fill
    label_small, _, _ = compute_outlook_label(
        relevant_count=5,
        pages_fetched=1,
        distinct_employers=4,
        recency_30d_share=0.4,
        recency_7d_share=0.2,
        seniority_ask_share=0.1,
        above_median_pay_signal=False,
        fetch_attempts=1,
    )
    assert label_small in {"Favourable", "Competitive"}
    assert label_small != "Hard to fill"


def test_display_skill_names_acronyms():
    assert display_skill_name("cac") == "CAC"
    assert display_skill_name("go") == "Go"
    assert display_skill_name("rest apis") == "REST APIs"
    assert display_skill_name("graphql") == "GraphQL"
    assert display_skill_name("nosql") == "NoSQL"
    assert display_skill_name("ci/cd") == "CI/CD"
    assert display_skill_name("gcp") == "GCP"
    assert display_skill_name("etl") == "ETL"
    assert display_skill_name("kpi") == "KPI"
    assert display_skill_name("dbt") == "DBT"
    assert display_skill_name("java") == "Java"


def test_synthetic_250_postings_send_batching_path():
    batch_calls = {"n": 0}

    class FakeBatchLLM:
        def with_structured_output(self, schema: Any, **_kwargs: Any):
            if schema is IntakeResult:
                return RunnableLambda(
                    lambda _pv: IntakeResult(
                        request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
                        is_clear=True,
                        questions=[],
                    )
                )
            if schema is SearchPlan:
                return RunnableLambda(
                    lambda _pv: SearchPlan(
                        title_variants=["Data Analyst"],
                        location="Bangalore",
                        country_code="in",
                        date_posted="month",
                        target_postings=50,
                        max_pages=1,
                    )
                )
            if schema is SkillBatchResult:
                def _extract(pv):
                    batch_calls["n"] += 1
                    raw = pv.to_string()
                    # Parse batch_json from prompt text
                    marker = "Postings batch (JSON):\n"
                    batch_items = json.loads(raw.split(marker, 1)[1])
                    return SkillBatchResult(
                        items=[PostingSkills(posting_id=item["posting_id"], skills=["SQL", "Python"]) for item in batch_items]
                    )
                return RunnableLambda(_extract)
            if schema is MarketBrief:
                return RunnableLambda(
                    lambda _pv: MarketBrief(
                        summary="250 postings analysed.",
                        insights=[
                            Insight(text="High demand.", dimension="demand", confidence="High", posting_count=250),
                            Insight(text="No pay.", dimension="pay", confidence="Low", posting_count=0),
                            Insight(text="SQL and Python top skills.", dimension="skills", confidence="High", posting_count=250),
                        ],
                        recommendations=Recommendations(job_title="Data Analyst", top_skills=["sql", "python"]),
                        hiring_outlook=HiringOutlook(label="Favourable", reason="Strong hiring volume."),
                        run_notes=RunNotes(postings_analysed=250, fetch_attempts=1),
                    )
                )
            raise AssertionError(f"Unexpected schema {schema}")

        def bind_tools(self, _tools: Any):
            return RunnableLambda(lambda _msgs: AIMessage(content="done", tool_calls=[]))

    synthetic_postings = [
        Posting(id=f"syn-{i}", title="Data Analyst", employer=f"Company {i}").model_dump()
        for i in range(250)
    ]

    graph = build_graph(
        llm=FakeBatchLLM(),
        jsearch_client=JSearchClient(max_pages=0, offline=True),
    )
    result = graph.invoke(
        {
            "raw_request": "Data Analyst, Bangalore",
            "clarification_round": 0,
            "qa_log": [],
            "assumptions": [],
            "postings": synthetic_postings,
            "fetch_attempts": 0,
            "pages_used": 0,
            "extracted_skills": [],
            "run_notes": [],
        },
        config={"configurable": {"thread_id": "syn-250"}, "max_concurrency": 3},
    )

    # 250 / 20 = 13 batches via Send
    assert batch_calls["n"] == 13
    assert len(result["extracted_skills"]) == 250
    assert result["brief"]["run_notes"]["postings_analysed"] == 250
    assert result["brief"]["insights"][0]["confidence"] == "High"


def test_low_data_brief_overwrites_numbers_and_renders_markdown():
    postings = [
        Posting(id="l1", title="Niche Analyst", employer="Firm A").model_dump(),
        Posting(id="l2", title="Niche Analyst", employer="Firm B").model_dump(),
        Posting(id="l3", title="Niche Analyst", employer="Firm A").model_dump(),
    ]
    numbers = compute_numbers(postings, target_currency="INR")
    skills = merge_skills([{"posting_id": "l1", "skills": ["SQL"]}], total_postings=3)
    analysis = {**numbers, "skills": skills}

    class HallucinatingBriefLLM:
        def with_structured_output(self, _schema: Any, **_kwargs: Any):
            # Intentionally wrong counts, confidence, label, and salary band
            return RunnableLambda(
                lambda _pv: MarketBrief(
                    summary="Low-data market with 3 postings and no disclosed salaries.",
                    insights=[
                        Insight(text="Only 3 postings found.", dimension="demand", confidence="High", posting_count=999),
                        Insight(text="No salary data was disclosed.", dimension="pay", confidence="High", posting_count=50),
                        Insight(text="SQL appeared in 1 posting.", dimension="skills", confidence="High", posting_count=100),
                    ],
                    recommendations=Recommendations(job_title="Wrong Title", top_skills=["fake"]),
                    hiring_outlook=HiringOutlook(label="Favourable", reason="Only 3 postings found across 2 employers."),
                    run_notes=RunNotes(postings_analysed=999, fetch_attempts=99),
                )
            )

    state = {
        "request": HiringRequest(role="Niche Analyst", location="Pune", country_code="in", currency="INR"),
        "analysis": analysis,
        "qa_log": [],
        "assumptions": ["only 3 relevant postings found"],
        "run_notes": ["Query 'niche analyst in pune' -> 3 postings"],
        "fetch_attempts": 3,
    }
    out = write_brief_node(state, llm=HallucinatingBriefLLM())
    brief = out["brief"]

    assert brief["recommendations"]["job_title"] == "Niche Analyst"
    assert brief["recommendations"]["salary_band"] is None
    assert brief["recommendations"]["top_skills"] == ["SQL"]
    assert brief["hiring_outlook"]["label"] == "Favourable"
    assert brief["insights"][0]["confidence"] == "Low"
    assert brief["insights"][0]["posting_count"] == 3
    assert brief["insights"][1]["posting_count"] == 0
    assert brief["run_notes"]["postings_analysed"] == 3

    md = render_brief_markdown(brief)
    assert "# Talent Market Brief: Niche Analyst, Pune" in md
    assert "Not available (no pay data disclosed)" in md
    assert "Postings Analysed:** 3" in md
    assert "Page Budget:" in md


def test_write_brief_jargon_postcheck_retries_once():
    postings = [Posting(id="p1", title="Data Analyst", employer="A").model_dump()]
    numbers = compute_numbers(postings, target_currency="INR")
    skills = merge_skills([{"posting_id": "p1", "skills": ["sql"]}], total_postings=1)
    analysis = {**numbers, "skills": skills}

    calls = {"n": 0}

    class JargonThenCleanLLM:
        def with_structured_output(self, _schema: Any, **_kwargs: Any):
            def _respond(_pv):
                calls["n"] += 1
                if calls["n"] == 1:
                    return MarketBrief(
                        summary="Sample of 1 posting; postings_with_pay is 0.",
                        insights=[
                            Insight(text="1 posting found.", dimension="demand", confidence="Low", posting_count=1),
                            Insight(text="disclosure_rate is 0.00.", dimension="pay", confidence="Low", posting_count=0),
                            Insight(text="SQL share 0.2059.", dimension="skills", confidence="Low", posting_count=1),
                        ],
                        recommendations=Recommendations(job_title="Data Analyst", top_skills=["SQL"]),
                        hiring_outlook=HiringOutlook(label="Favourable", reason="Based on demand signals."),
                        run_notes=RunNotes(postings_analysed=1, fetch_attempts=1),
                    )
                return MarketBrief(
                    summary="In a sample of 1 posting fetched (page budget 8), 1 employer is hiring.",
                    insights=[
                        Insight(text="In a sample of 1 posting fetched (page budget 8), 1 employer is hiring.", dimension="demand", confidence="Low", posting_count=1),
                        Insight(text="None of the 1 postings disclosed a salary, so no pay band can be given.", dimension="pay", confidence="Low", posting_count=0),
                        Insight(text="SQL appears in 1 of 1 postings (100%).", dimension="skills", confidence="Low", posting_count=1),
                    ],
                    recommendations=Recommendations(job_title="Data Analyst", top_skills=["SQL"]),
                    hiring_outlook=HiringOutlook(label="Favourable", reason="Low hiring pressure based on demand signals."),
                    run_notes=RunNotes(postings_analysed=1, fetch_attempts=1),
                )

            return RunnableLambda(_respond)

    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR"),
        "analysis": analysis,
        "qa_log": [],
        "assumptions": [],
        "run_notes": [],
        "fetch_attempts": 1,
        "pages_used": 0,
    }
    out = write_brief_node(state, llm=JargonThenCleanLLM())
    assert calls["n"] == 2
    assert "postings_with_pay" not in out["brief"]["summary"]
    assert "0.2059" not in out["brief"]["insights"][2]["text"]
    assert not out["brief"]["hiring_outlook"]["reason"].lower().startswith("favourable")
    assert "total" in out["brief"]["run_notes"]["outlook_score"]


def test_malformed_output_retries_then_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_CACHE", "false")
    calls = {"primary": 0, "fallback": 0}

    class FakeModel:
        def __init__(self, fn):
            self._fn = fn

        def with_structured_output(self, _schema, **_kwargs):
            return RunnableLambda(self._fn)

    def bad_primary(_pv):
        calls["primary"] += 1
        # Trigger ValidationError
        MarketBrief.model_validate({"summary": 123})

    def good_fallback(_pv):
        calls["fallback"] += 1
        return MarketBrief(
            summary="Fallback summary.",
            insights=[],
            recommendations=Recommendations(job_title="Data Analyst", top_skills=[]),
            hiring_outlook=HiringOutlook(label="Competitive", reason="Fallback reason."),
            run_notes=RunNotes(postings_analysed=0, fetch_attempts=1),
        )

    res = invoke_structured(
        WRITE_BRIEF_PROMPT,
        {
            "outlook_label": "Competitive",
            "job_title": "Data Analyst",
            "postings_count": 0,
            "page_budget": 8,
            "request_json": "{}",
            "analysis_json": "{}",
            "run_notes_json": "{}",
            "extra_instruction": "",
        },
        MarketBrief,
        llm=FakeModel(bad_primary),
        fallback_llm=FakeModel(good_fallback),
        retry_backoff=0.0,
    )
    assert calls["primary"] == 2
    assert calls["fallback"] == 1
    assert res.summary == "Fallback summary."


def test_redact_masks_emails_and_phones_preserves_salaries_and_dates():
    sample = (
        "Posted on 2026-12-08. Salary: 1,200,000 - 1,800,000 INR/year. "
        "Contact hr@company.com or +91 98765 43210 / (415) 555-0199."
    )
    cleaned = redact(sample)
    assert "hr@company.com" not in cleaned
    assert "[EMAIL_REDACTED]" in cleaned
    assert "98765 43210" not in cleaned
    assert "555-0199" not in cleaned
    assert "[PHONE_REDACTED]" in cleaned
    assert "2026-12-08" in cleaned
    assert "1,200,000" in cleaned

    posting = normalize_posting({"job_id": "r1", "job_title": "Data Analyst", "job_description": sample})
    assert "hr@company.com" not in posting.description
    assert "[EMAIL_REDACTED]" in posting.description


def test_niche_broadened_low_count_is_hard_to_fill_and_notes_thin_evidence():
    label, score, bd = compute_outlook_label(
        relevant_count=4,
        pages_fetched=8,
        distinct_employers=4,
        recency_30d_share=0.5,
        recency_7d_share=0.0,
        seniority_ask_share=0.0,
        above_median_pay_signal=False,
        fetch_attempts=3,
    )
    assert label == "Hard to fill"
    assert score >= 70
    assert bd["thin_supply_after_broaden"] == 70

    draft = MarketBrief(
        summary="Only 4 postings were found after broadening.",
        insights=[
            Insight(text="Demand thin.", dimension="demand", confidence="Low", posting_count=4),
            Insight(text="No pay.", dimension="pay", confidence="Low", posting_count=0),
            Insight(text="Few skills.", dimension="skills", confidence="Low", posting_count=2),
        ],
        recommendations=Recommendations(job_title="Marine Biologist", salary_band=None, top_skills=[]),
        hiring_outlook=HiringOutlook(
            label="Hard to fill",
            reason="Competition looks real despite the small sample.",
        ),
        run_notes=RunNotes(postings_analysed=4, fetch_attempts=3),
    )

    class FakeModel:
        def with_structured_output(self, _schema, **_kwargs):
            return RunnableLambda(lambda _inp: draft)

    state = {
        "request": HiringRequest(role="Marine Biologist", location="Shimla", country_code="in", currency="INR"),
        "postings": [{"id": str(i), "title": "Marine Biologist", "employer": f"Emp{i}"} for i in range(4)],
        "analysis": {
            "demand": {
                "relevant_count": 4,
                "confidence": "Low",
                "sample_posting_ids": ["0", "1", "2", "3"],
                "distinct_employers": 4,
                "recency": {"within_7d": 0, "within_30d": 2, "older": 2, "unknown": 0},
                "top_employers": [],
            },
            "compensation": {
                "currency": "INR",
                "period": "YEAR",
                "postings_with_pay": 0,
                "confidence": "Low",
                "disclosure_rate": 0.0,
                "median": None,
                "p25": None,
                "p75": None,
                "salary_posting_ids": [],
            },
            "skills": {"confidence": "Low", "postings_with_skills": 2, "top_skills": []},
            "outlook": {"label": label, "score": score, "breakdown": bd},
        },
        "qa_log": [],
        "assumptions": ["only 4 relevant postings found"],
        "run_notes": [],
        "fetch_attempts": 3,
        "pages_used": 8,
    }

    out = write_brief_node(state, llm=FakeModel())
    reason = out["brief"]["hiring_outlook"]["reason"]
    assert "competition looks real" not in reason.lower()
    assert any(k in reason.lower() for k in ("thin", "low confidence", "low evidence"))


def test_p25_p75_range_jargon_check_and_markdown_label():
    from agent.nodes.write_brief import _find_jargon_violations
    from agent.schemas import SalaryBand

    bad_brief = MarketBrief(
        summary="Salaries range from $149,350 to $211,150 per year.",
        insights=[
            Insight(text="Demand is steady.", dimension="demand", confidence="High", posting_count=34),
            Insight(text="Pay range is $149,350 to $211,150.", dimension="pay", confidence="Medium", posting_count=11),
            Insight(text="Java is top.", dimension="skills", confidence="High", posting_count=31),
        ],
        recommendations=Recommendations(
            job_title="Software Engineer",
            salary_band=SalaryBand(currency="USD", period="YEAR", low=149350.0, high=211150.0),
            top_skills=["Java", "REST APIs"],
        ),
        hiring_outlook=HiringOutlook(label="Competitive", reason="Based on demand signals."),
        run_notes=RunNotes(postings_analysed=34, fetch_attempts=1),
    )
    violations = _find_jargon_violations(bad_brief, comp={"postings_with_pay": 11, "p25": 149350.0, "p75": 211150.0})
    assert any("range" in v for v in violations)

    md = render_brief_markdown(bad_brief)
    assert "**Suggested band (middle 50% of disclosed pay):** USD 149,350 – 211,150 per year" in md


def _make_outlook_state(label: str, relevant: int, employers: int, within_7d: int, confidence: str) -> dict[str, Any]:
    return {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR"),
        "analysis": {
            "demand": {
                "relevant_count": relevant,
                "distinct_employers": employers,
                "within_7d": within_7d,
                "within_30d": relevant,
                "confidence": confidence,
                "sample_posting_ids": [],
            },
            "compensation": {
                "currency": "INR",
                "period": "YEAR",
                "postings_with_pay": 0,
                "p25": None,
                "median": None,
                "p75": None,
                "confidence": "Low",
                "salary_posting_ids": [],
            },
            "skills": {"top_skills": [], "postings_with_skills": 0, "confidence": "Low"},
            "outlook": {"label": label, "breakdown": {}},
        },
        "qa_log": [],
        "assumptions": [],
        "run_notes": [],
        "fetch_attempts": 1,
        "pages_used": 2,
    }


def _fake_brief_llm(reason_text: str, label: str = "Competitive"):
    class _FakeLLM:
        def with_structured_output(self, _schema: Any, **_kwargs: Any):
            return RunnableLambda(
                lambda _pv: MarketBrief(
                    summary="Sample summary.",
                    insights=[
                        Insight(text="Demand", dimension="demand", confidence="Medium", posting_count=20),
                        Insight(text="Pay", dimension="pay", confidence="Low", posting_count=0),
                        Insight(text="Skills", dimension="skills", confidence="Low", posting_count=0),
                    ],
                    recommendations=Recommendations(job_title="Data Analyst", top_skills=[]),
                    hiring_outlook=HiringOutlook(label=label, reason=reason_text),
                    run_notes=RunNotes(postings_analysed=20, fetch_attempts=1),
                )
            )

    return _FakeLLM()


def test_outlook_reason_fallback_competitive():
    state = _make_outlook_state("Competitive", relevant=24, employers=21, within_7d=10, confidence="Medium")
    out = write_brief_node(
        state,
        llm=_fake_brief_llm("Based on demand signals such as employer competition, because talent-supply data is not available.", "Competitive"),
    )
    assert out["brief"]["hiring_outlook"]["reason"] == (
        "21 employers posted similar roles, 10 in the last 7 days, "
        "so expect competition for candidates; based on demand signals only."
    )


def test_outlook_reason_fallback_hard_to_fill():
    state = _make_outlook_state("Hard to fill", relevant=4, employers=3, within_7d=1, confidence="Low")
    out = write_brief_node(
        state,
        llm=_fake_brief_llm("Based on demand signals such as thin postings.", "Hard to fill"),
    )
    assert out["brief"]["hiring_outlook"]["reason"] == (
        "Only 4 relevant postings were found even after broadening the search, "
        "so expect a long or difficult search; low evidence, demand signals only."
    )


def test_outlook_reason_fallback_favourable():
    state = _make_outlook_state("Favourable", relevant=18, employers=14, within_7d=2, confidence="Medium")
    out = write_brief_node(
        state,
        llm=_fake_brief_llm("Based on demand signals such as moderate activity.", "Favourable"),
    )
    assert out["brief"]["hiring_outlook"]["reason"] == (
        "Demand is modest (18 postings from 14 employers), "
        "so standard pay and a clear job ad should attract candidates; demand signals only."
    )


def test_outlook_reason_preserves_clean_single_sentence():
    clean = "Twenty-one employers posted recently, so expect steady competition; based on demand signals only."
    state = _make_outlook_state("Competitive", relevant=24, employers=21, within_7d=10, confidence="Medium")
    out = write_brief_node(state, llm=_fake_brief_llm(clean, "Competitive"))
    assert out["brief"]["hiring_outlook"]["reason"] == clean


def test_skills_insight_uses_total_analysed_postings_denominator():
    state = _make_outlook_state("Competitive", relevant=24, employers=21, within_7d=10, confidence="Medium")
    state["analysis"]["skills"] = {
        "top_skills": [{"skill": "java", "display_name": "Java", "count": 11, "sample_posting_ids": ["1"]}],
        "postings_with_skills": 21,
        "confidence": "Medium",
    }

    class _BadSkillsLLM:
        def with_structured_output(self, _schema: Any, **_kwargs: Any):
            return RunnableLambda(
                lambda _pv: MarketBrief(
                    summary="Sample summary.",
                    insights=[
                        Insight(text="Demand", dimension="demand", confidence="Medium", posting_count=24),
                        Insight(text="Pay", dimension="pay", confidence="Low", posting_count=0),
                        Insight(
                            text="Java appears in 11 of 21 postings with skills (52%).",
                            dimension="skills",
                            confidence="Medium",
                            posting_count=21,
                        ),
                    ],
                    recommendations=Recommendations(job_title="Software Engineer", top_skills=["Java"]),
                    hiring_outlook=HiringOutlook(
                        label="Competitive",
                        reason="21 employers posted recently; based on demand signals only.",
                    ),
                    run_notes=RunNotes(postings_analysed=24, fetch_attempts=1),
                )
            )

    out = write_brief_node(state, llm=_BadSkillsLLM())
    skills_ins = next(i for i in out["brief"]["insights"] if i["dimension"] == "skills")
    assert skills_ins["posting_count"] == 24
    assert skills_ins["text"] == "Java appears in 11 of 24 postings (46%); 3 postings listed no specific skills."


def test_write_brief_prompt_has_no_copied_example_sentence():
    from agent.prompts import WRITE_BRIEF_SYSTEM_PROMPT

    assert "Many employers posted recently for similar roles" not in WRITE_BRIEF_SYSTEM_PROMPT
