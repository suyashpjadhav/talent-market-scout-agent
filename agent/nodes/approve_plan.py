from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from agent.schemas import SearchPlan
from agent.state import AgentState


def approve_plan_node(state: AgentState) -> dict[str, Any]:
    """Pause execution via interrupt() for user approval or editing of the SearchPlan."""
    original_plan = dict(state.get("search_plan") or {})
    decision = interrupt({"type": "plan_approval", "plan": original_plan})

    if not isinstance(decision, dict):
        return {"run_notes": ["Search plan approved by user as proposed."]}

    edited_raw = decision.get("plan")
    if edited_raw is None:
        return {"run_notes": ["Search plan approved by user as proposed."]}

    try:
        validated = SearchPlan.model_validate(edited_raw)
        cleaned_variants = [v.strip() for v in validated.title_variants if v and v.strip()]
        if not cleaned_variants or not validated.location.strip() or not validated.country_code.strip():
            raise ValueError("SearchPlan fields must be non-empty.")
        normalized = validated.model_copy(
            update={
                "title_variants": list(dict.fromkeys(cleaned_variants))[:6],
                "location": validated.location.strip(),
                "country_code": validated.country_code.strip().lower(),
            }
        )
    except (ValidationError, ValueError, TypeError):
        return {
            "search_plan": original_plan,
            "assumptions": ["Edited search plan was invalid; kept original search plan."],
            "run_notes": ["Search plan approved (invalid edits ignored; original plan kept)."],
        }

    return {
        "search_plan": normalized.model_dump(),
        "run_notes": ["Search plan approved by user with edits."],
    }
