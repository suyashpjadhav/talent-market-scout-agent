import json
import re
from typing import Any

from agent.analysis.skills import display_skill_name
from agent.llm import invoke_structured
from agent.prompts import WRITE_BRIEF_PROMPT
from agent.schemas import (
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    OutlookScoreBreakdown,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from agent.state import AgentState
from agent.tools.jsearch import _max_pages_per_run

_SNAKE_CASE_RE = re.compile(r"\b[a-z]+_[a-z0-9_]+\b")
_RAW_DECIMAL_RE = re.compile(r"\b0\.\d+\b")


def _find_jargon_violations(brief: MarketBrief) -> list[str]:
    texts = [brief.summary, brief.hiring_outlook.reason, *(ins.text for ins in brief.insights)]
    violations: list[str] = []
    for txt in texts:
        violations.extend(_SNAKE_CASE_RE.findall(txt))
        violations.extend(_RAW_DECIMAL_RE.findall(txt))
    return list(dict.fromkeys(violations))


def _build_computed_insights(
    draft_insights: list[Insight],
    analysis: dict[str, Any],
    page_budget: int,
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

    total = demand["relevant_count"]
    demand_text = (
        by_dim["demand"].text
        if "demand" in by_dim and by_dim["demand"].text.strip()
        else (
            f"In a sample of {total} postings fetched (page budget {page_budget}), "
            f"{demand['distinct_employers']} distinct employers are hiring."
        )
    )
    if comp["postings_with_pay"] == 0:
        pay_text = (
            by_dim["pay"].text
            if "pay" in by_dim and by_dim["pay"].text.strip()
            else f"None of the {total} postings disclosed a salary, so no pay band can be given."
        )
    else:
        pay_text = (
            by_dim["pay"].text
            if "pay" in by_dim and by_dim["pay"].text.strip()
            else f"{comp['postings_with_pay']} of {total} postings disclosed annual {comp['currency']} pay."
        )

    if top_skills_list:
        lead = top_skills_list[0]
        lead_name = lead.get("display_name") or display_skill_name(lead["skill"])
        lead_pct = round((lead["count"] / total) * 100) if total > 0 else 0
        fallback_skills = f"{lead_name} appears in {lead['count']} of {total} postings ({lead_pct}%)."
    else:
        fallback_skills = "No recurring technical skills were extracted from the analysed postings."

    skills_text = (
        by_dim["skills"].text
        if "skills" in by_dim and by_dim["skills"].text.strip()
        else fallback_skills
    )

    return [
        Insight(
            text=demand_text,
            dimension="demand",
            confidence=demand["confidence"],
            posting_count=total,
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
    """Generate the final MarketBrief via structured output, enforce plain English, and overwrite computed fields."""
    raw_req = state.get("request")
    req = raw_req if isinstance(raw_req, HiringRequest) else HiringRequest.model_validate(raw_req)
    analysis = state.get("analysis") or {}
    qa_log = state.get("qa_log", [])
    assumptions = list(state.get("assumptions", []))
    run_notes_raw = list(state.get("run_notes", []))
    fetch_attempts = int(state.get("fetch_attempts", 0))
    search_plan = state.get("search_plan") or {}
    page_budget = int(search_plan.get("max_pages") or _max_pages_per_run())
    pages_used = int(state.get("pages_used", 0))

    demand = analysis["demand"]
    comp = analysis["compensation"]
    skills = analysis["skills"]
    outlook = analysis["outlook"]

    if comp.get("excluded_other_currency", 0) > 0:
        assumptions.append(
            f"Excluded {comp['excluded_other_currency']} posting(s) with non-{comp['currency']} salary currency."
        )

    run_notes = RunNotes(
        location=req.location,
        questions_asked=[q.get("question", "") for q in qa_log],
        answers=[q.get("answer", "") for q in qa_log],
        postings_analysed=demand["relevant_count"],
        fetch_attempts=fetch_attempts,
        page_budget=page_budget,
        pages_used=pages_used,
        outlook_score=OutlookScoreBreakdown.model_validate(outlook.get("breakdown") or {}),
        queries_run=run_notes_raw,
        assumptions=assumptions,
        data_source="JSearch /search-v2",
    )

    prompt_inputs = {
        "outlook_label": outlook["label"],
        "job_title": req.role,
        "postings_count": demand["relevant_count"],
        "page_budget": page_budget,
        "request_json": json.dumps(req.model_dump(), ensure_ascii=False),
        "analysis_json": json.dumps(analysis, ensure_ascii=False),
        "run_notes_json": json.dumps(run_notes.model_dump(), ensure_ascii=False),
        "extra_instruction": "",
    }

    draft: MarketBrief = invoke_structured(
        WRITE_BRIEF_PROMPT,
        prompt_inputs,
        MarketBrief,
        llm=llm,
    )

    violations = _find_jargon_violations(draft)
    if violations:
        retry_inputs = {
            **prompt_inputs,
            "extra_instruction": (
                "CORRECTION REQUIRED: Your previous draft contained forbidden technical identifiers or raw decimals: "
                f"{', '.join(violations)}. Rewrite in plain English with NO snake_case identifiers and NO raw "
                "decimals like 0.2059 (use rounded whole percentages like 21%)."
            ),
        }
        draft = invoke_structured(
            WRITE_BRIEF_PROMPT,
            retry_inputs,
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

    top_skill_names = [
        s.get("display_name") or display_skill_name(s["skill"])
        for s in (skills.get("top_skills") or [])[:8]
    ]

    reason = draft.hiring_outlook.reason.strip()
    label_prefix = re.compile(rf"^{re.escape(outlook['label'])}\s*[-—:]*\s*", re.IGNORECASE)
    reason = label_prefix.sub("", reason).strip()
    if reason:
        reason = reason[0].upper() + reason[1:]

    final_brief = MarketBrief(
        summary=draft.summary,
        insights=_build_computed_insights(draft.insights, analysis, page_budget),
        recommendations=Recommendations(
            job_title=req.role,
            salary_band=salary_band,
            top_skills=top_skill_names,
        ),
        hiring_outlook=HiringOutlook(
            label=outlook["label"],
            reason=reason,
        ),
        run_notes=run_notes,
    )

    return {"brief": final_brief.model_dump()}
