from typing import Any

from agent.analysis.numbers import compute_numbers
from agent.analysis.skills import merge_skills
from agent.schemas import HiringRequest
from agent.state import AgentState


def analyse_node(state: AgentState) -> dict[str, Any]:
    """Compute quantitative demand, compensation, outlook, and merged skills from postings."""
    raw_req = state.get("request")
    req = raw_req if isinstance(raw_req, HiringRequest) else HiringRequest.model_validate(raw_req)
    postings = state.get("postings", [])
    extracted_skills = state.get("extracted_skills", [])

    target_currency = (req.currency or "USD").upper()
    pages_fetched = max(1, len(state.get("run_notes", [])))
    fetch_attempts = int(state.get("fetch_attempts", 1))
    search_succeeded = bool(state.get("search_succeeded", True)) or bool(postings)
    search_errors = list(state.get("search_errors", []))
    numbers = compute_numbers(
        postings,
        target_currency=target_currency,
        pages_fetched=pages_fetched,
        fetch_attempts=fetch_attempts,
        search_succeeded=search_succeeded,
    )
    skills = merge_skills(extracted_skills, len(postings))

    text_salary_count = sum(
        1
        for p in postings
        if (p.get("salary_source") if isinstance(p, dict) else getattr(p, "salary_source", None)) == "text"
    )
    assumptions: list[str] = []
    if text_salary_count > 0 and numbers["compensation"]["postings_with_pay"] > 0:
        assumptions.append(
            f"{text_salary_count} salary range(s) extracted from posting descriptions because structured salary fields were empty."
        )

    analysis = {
        **numbers,
        "skills": skills,
        "search_succeeded": search_succeeded,
        "search_errors": search_errors,
    }
    return {"analysis": analysis, "assumptions": assumptions}
