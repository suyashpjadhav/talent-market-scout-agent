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
_RANGE_WORD_RE = re.compile(r"\b(?:range|ranges|ranging)\b", re.IGNORECASE)


def _find_jargon_violations(
    brief: MarketBrief,
    comp: dict[str, Any] | None = None,
) -> list[str]:
    texts = [brief.summary, brief.hiring_outlook.reason, *(ins.text for ins in brief.insights)]
    violations: list[str] = []
    band_strs: list[str] = []
    if comp and comp.get("postings_with_pay", 0) > 0:
        for key in ("p25", "p75"):
            val = comp.get(key)
            if val is not None:
                band_strs.append(f"{val:,.0f}")
                band_strs.append(f"{int(round(val))}")
    for txt in texts:
        violations.extend(_SNAKE_CASE_RE.findall(txt))
        violations.extend(_RAW_DECIMAL_RE.findall(txt))
        if band_strs and _RANGE_WORD_RE.search(txt) and any(b in txt for b in band_strs):
            violations.append("range (use 'middle 50%' for p25-p75)")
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
        pay_text = f"None of the {total} postings disclosed a salary, so no pay band can be given."
    else:
        draft_pay = by_dim["pay"].text.strip() if "pay" in by_dim and by_dim["pay"].text else ""
        contradicts_pay = any(
            phrase in draft_pay.lower()
            for phrase in ("none of the", "no salary", "no pay", "disclosed a salary, so no")
        )
        uses_range = bool(_RANGE_WORD_RE.search(draft_pay))
        missing_middle50 = "middle 50%" not in draft_pay.lower()
        if draft_pay and not contradicts_pay and not uses_range and not missing_middle50:
            pay_text = draft_pay
        else:
            pay_text = (
                f"Median {comp['currency']} {comp['median']:,.0f} a year; "
                f"middle 50% between {comp['currency']} {comp['p25']:,.0f} and {comp['currency']} {comp['p75']:,.0f} "
                f"({comp['postings_with_pay']} of {total} postings disclosed pay)."
            )

    no_skills_count = max(0, total - int(skills.get("postings_with_skills", 0)))
    if top_skills_list:
        lead = top_skills_list[0]
        lead_name = lead.get("display_name") or display_skill_name(lead["skill"])
        lead_pct = round((lead["count"] / total) * 100) if total > 0 else 0
        base_skills = f"{lead_name} appears in {lead['count']} of {total} postings ({lead_pct}%)"
        if no_skills_count > 0:
            noun = "posting" if no_skills_count == 1 else "postings"
            fallback_skills = f"{base_skills}; {no_skills_count} {noun} listed no specific skills."
        else:
            fallback_skills = f"{base_skills}."
    else:
        fallback_skills = "No recurring technical skills were extracted from the analysed postings."

    draft_skills = by_dim["skills"].text.strip() if "skills" in by_dim and by_dim["skills"].text else ""
    if not draft_skills or "with skills" in draft_skills.lower():
        skills_text = fallback_skills
    elif no_skills_count > 0 and "no specific skills" not in draft_skills.lower() and "no extractable skills" not in draft_skills.lower():
        noun = "posting" if no_skills_count == 1 else "postings"
        skills_text = draft_skills.rstrip(".") + f"; {no_skills_count} {noun} listed no specific skills."
    else:
        skills_text = draft_skills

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
            posting_count=total,
            sample_posting_ids=skill_sample_ids,
        ),
    ]


def _summarize_search_failure(search_errors: list[str]) -> str:
    joined = " | ".join(search_errors).lower()
    if "jsearch_offline=true" in joined:
        return "offline mode enabled with no cached results"
    if "page budget exhausted" in joined:
        return "live page budget exhausted before any query succeeded"
    if "rapidapi_key" in joined:
        return "RAPIDAPI_KEY missing"
    if "http 5" in joined or "timeout" in joined or "request failed" in joined:
        return "job search API errors/timeouts"
    if search_errors:
        first = search_errors[0].strip().splitlines()[0]
        return first[:80]
    return "job search service returned no responses"


def _fallback_outlook_reason(label: str, demand: dict[str, Any]) -> str:
    relevant = int(demand.get("relevant_count", 0))
    employers = int(demand.get("distinct_employers", 0))
    within_7d = int(demand.get("within_7d", 0))
    if label == "Competitive":
        return (
            f"{employers} employers posted similar roles, {within_7d} in the last 7 days, "
            "so expect competition for candidates; based on demand signals only."
        )
    if label == "Hard to fill":
        return (
            f"Only {relevant} relevant postings were found even after broadening the search, "
            "so expect a long or difficult search; low evidence, demand signals only."
        )
    return (
        f"Demand is modest ({relevant} postings from {employers} employers), "
        "so standard pay and a clear job ad should attract candidates; demand signals only."
    )


def _is_clean_outlook_reason(reason: str, label: str, demand: dict[str, Any]) -> bool:
    if not reason:
        return False
    lower_r = reason.lower()
    if lower_r.startswith("based on demand signals such as"):
        return False
    sentences = [s for s in re.split(r"[.!?]+(?:\s+|$)", reason.strip()) if s.strip()]
    if len(sentences) != 1:
        return False
    if demand.get("confidence") == "Low" and label == "Hard to fill":
        claims_competition = any(
            phrase in lower_r
            for phrase in ("competition looks real", "intense competition", "heavy competition")
        )
        mentions_thin = any(
            phrase in lower_r
            for phrase in ("thin", "low confidence", "low evidence", "small sample", "few ")
        )
        if claims_competition or not mentions_thin:
            return False
    return True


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
        preferences_used=list(state.get("preferences_used", [])),
        data_source="JSearch /search-v2",
    )

    if demand["relevant_count"] == 0:
        search_succeeded = bool(analysis.get("search_succeeded", True))
        if not search_succeeded:
            short_reason = _summarize_search_failure(list(analysis.get("search_errors") or []))
            zero_brief = MarketBrief(
                summary=(
                    f"The job search for {req.role} in {req.location} could not be completed "
                    f"because no postings could be retrieved ({short_reason})."
                ),
                insights=[
                    Insight(
                        text=f"Demand could not be assessed because the job search failed ({short_reason}).",
                        dimension="demand",
                        confidence="Low",
                        posting_count=0,
                    ),
                    Insight(
                        text=f"Pay could not be assessed because no postings were retrieved ({short_reason}).",
                        dimension="pay",
                        confidence="Low",
                        posting_count=0,
                    ),
                    Insight(
                        text=f"Skills could not be assessed because no postings were retrieved ({short_reason}).",
                        dimension="skills",
                        confidence="Low",
                        posting_count=0,
                    ),
                ],
                recommendations=Recommendations(
                    job_title=req.role,
                    salary_band=None,
                    top_skills=[],
                ),
                hiring_outlook=HiringOutlook(
                    label="Competitive",
                    reason=f"Not assessed: no postings could be retrieved ({short_reason}); treat this label as a placeholder.",
                ),
                run_notes=run_notes,
            )
            return {"brief": zero_brief.model_dump()}

        zero_ok_brief = MarketBrief(
            summary=(
                f"In a sample of 0 postings fetched (page budget {page_budget}) for {req.role} in {req.location}, "
                f"no matching postings were found even after broadening. Because the evidence is thin and no pay or "
                f"skills data was available, this role aligns with a {outlook['label']} hiring outlook."
            ),
            insights=[
                Insight(
                    text=(
                        f"In a sample of 0 postings fetched (page budget {page_budget}), no relevant postings "
                        "were found across employers."
                    ),
                    dimension="demand",
                    confidence="Low",
                    posting_count=0,
                ),
                Insight(
                    text="None of the 0 postings disclosed a salary, so no pay band can be given.",
                    dimension="pay",
                    confidence="Low",
                    posting_count=0,
                ),
                Insight(
                    text="No skills were extracted because 0 postings were retrieved.",
                    dimension="skills",
                    confidence="Low",
                    posting_count=0,
                ),
            ],
            recommendations=Recommendations(
                job_title=req.role,
                salary_band=None,
                top_skills=[],
            ),
            hiring_outlook=HiringOutlook(
                label=outlook["label"],
                reason=(
                    "Only 0 relevant postings were found even after broadening the search, so the evidence "
                    "is thin (Low confidence) and local talent supply appears scarce; talent-supply data is not available."
                ),
            ),
            run_notes=run_notes,
        )
        return {"brief": zero_ok_brief.model_dump()}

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

    violations = _find_jargon_violations(draft, comp=comp)
    if violations:
        retry_inputs = {
            **prompt_inputs,
            "extra_instruction": (
                "CORRECTION REQUIRED: Your previous draft contained forbidden terms or decimals: "
                f"{', '.join(violations)}. Rewrite in plain English with NO snake_case identifiers, NO raw "
                "decimals like 0.2059 (use rounded whole percentages like 21%), and NEVER call p25-p75 a 'range' "
                "(state the median and 'middle 50%')."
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

    if not _is_clean_outlook_reason(reason, outlook["label"], demand):
        reason = _fallback_outlook_reason(outlook["label"], demand)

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
