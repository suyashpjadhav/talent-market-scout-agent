import json
from typing import Any

from agent.llm import invoke_structured
from agent.prompts import WRITE_BRIEF_PROMPT
from agent.schemas import (
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from agent.state import AgentState


def _build_computed_insights(
    draft_insights: list[Insight],
    analysis: dict[str, Any],
) -> list[Insight]:
    demand = analysis["demand"]
    comp = analysis["compensation"]
    skills = analysis["skills"]

    by_dim = {ins.dimension: ins for ins in draft_insights}

    top_skills_list = skills.get("top_skills") or []
    skill_sample_ids: list[str] = []
    for s in top_skills_list[:3]:
        for pid in s.get("sample_posting_ids") or []:
            if pid not in skill_sample_ids:
                skill_sample_ids.append(pid)
            if len(skill_sample_ids) >= 5:
                break
        if len(skill_sample_ids) >= 5:
            break

    demand_text = (
        by_dim["demand"].text
        if "demand" in by_dim and by_dim["demand"].text.strip()
        else f"Found {demand['relevant_count']} relevant postings across {demand['distinct_employers']} distinct employers."
    )
    pay_text = (
        by_dim["pay"].text
        if "pay" in by_dim and by_dim["pay"].text.strip()
        else (
            f"{comp['postings_with_pay']} postings disclosed annual {comp['currency']} pay."
            if comp["postings_with_pay"] > 0
            else "No salary data was disclosed in the analysed postings."
        )
    )
    skills_text = (
        by_dim["skills"].text
        if "skills" in by_dim and by_dim["skills"].text.strip()
        else (
            f"Top requested skills: {', '.join(s['skill'] for s in top_skills_list[:5])}."
            if top_skills_list
            else "No recurring technical skills were extracted from the analysed postings."
        )
    )

    return [
        Insight(
            text=demand_text,
            dimension="demand",
            confidence=demand["confidence"],
            posting_count=demand["relevant_count"],
            sample_posting_ids=list(demand.get("sample_posting_ids") or [])[:5],
        ),
        Insight(
            text=pay_text,
            dimension="pay",
            confidence=comp["confidence"],
            posting_count=comp["postings_with_pay"],
            sample_posting_ids=list(comp.get("salary_posting_ids") or [])[:5],
        ),
        Insight(
            text=skills_text,
            dimension="skills",
            confidence=skills["confidence"],
            posting_count=skills["postings_with_skills"],
            sample_posting_ids=skill_sample_ids,
        ),
    ]


def write_brief_node(state: AgentState, llm: Any = None) -> dict[str, Any]:
    """Generate the final MarketBrief via structured output, then enforce all computed figures."""
    raw_req = state.get("request")
    req = raw_req if isinstance(raw_req, HiringRequest) else HiringRequest.model_validate(raw_req)
    analysis = state.get("analysis") or {}
    qa_log = state.get("qa_log", [])
    assumptions = list(state.get("assumptions", []))
    run_notes_raw = list(state.get("run_notes", []))
    fetch_attempts = int(state.get("fetch_attempts", 0))

    demand = analysis["demand"]
    comp = analysis["compensation"]
    skills = analysis["skills"]
    outlook = analysis["outlook"]

    if comp.get("excluded_other_currency", 0) > 0:
        assumptions.append(
            f"Excluded {comp['excluded_other_currency']} posting(s) with non-{comp['currency']} salary currency."
        )

    run_notes = RunNotes(
        questions_asked=[q.get("question", "") for q in qa_log],
        answers=[q.get("answer", "") for q in qa_log],
        postings_analysed=demand["relevant_count"],
        fetch_attempts=fetch_attempts,
        queries_run=run_notes_raw,
        assumptions=assumptions,
        data_source="JSearch /search-v2",
    )

    draft: MarketBrief = invoke_structured(
        WRITE_BRIEF_PROMPT,
        {
            "outlook_label": outlook["label"],
            "job_title": req.role,
            "request_json": json.dumps(req.model_dump(), ensure_ascii=False),
            "analysis_json": json.dumps(analysis, ensure_ascii=False),
            "run_notes_json": json.dumps(run_notes.model_dump(), ensure_ascii=False),
        },
        MarketBrief,
        llm=llm,
    )

    salary_band = None
    if comp["postings_with_pay"] > 0 and comp["p25"] is not None and comp["p75"] is not None:
        salary_band = SalaryBand(
            currency=comp["currency"],
            period=comp["period"],
            low=comp["p25"],
            high=comp["p75"],
        )

    top_skill_names = [s["skill"] for s in (skills.get("top_skills") or [])[:8]]

    final_brief = MarketBrief(
        summary=draft.summary,
        insights=_build_computed_insights(draft.insights, analysis),
        recommendations=Recommendations(
            job_title=req.role,
            salary_band=salary_band,
            top_skills=top_skill_names,
        ),
        hiring_outlook=HiringOutlook(
            label=outlook["label"],
            reason=draft.hiring_outlook.reason,
        ),
        run_notes=run_notes,
    )

    return {"brief": final_brief.model_dump()}
