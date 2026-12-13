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
    numbers = compute_numbers(
        postings,
        target_currency=target_currency,
        pages_fetched=pages_fetched,
        fetch_attempts=fetch_attempts,
    )
    skills = merge_skills(extracted_skills, len(postings))

    analysis = {
        **numbers,
        "skills": skills,
    }
    return {"analysis": analysis}
