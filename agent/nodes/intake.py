from typing import Any

from agent.llm import get_llm
from agent.prompts import INTAKE_PROMPT
from agent.schemas import HiringRequest, IntakeResult
from agent.state import AgentState

MAX_CLARIFICATION_ROUNDS = 2


def _format_qa_history(qa_log: list[dict[str, str]]) -> str:
    if not qa_log:
        return "None"
    return "\n".join(
        f"Q: {item.get('question', '')}\nA: {item.get('answer', '')}"
        for item in qa_log
    )


def _apply_defaults_for_cap(req: HiringRequest) -> tuple[HiringRequest, list[str]]:
    """Fill sensible defaults when clarification reaches the 2-round limit."""
    assumptions: list[str] = []
    updated = req.model_copy()

    if not updated.role or updated.role.strip().lower() in {"engineer", "developer", "manager", "analyst"}:
        old_role = updated.role or "unspecified role"
        if old_role.strip().lower() == "engineer":
            updated.role = "Software Engineer"
            assumptions.append("Assumed 'Software Engineer' for broad 'Engineer' role after 2 clarification rounds.")
        elif old_role.strip().lower() == "developer":
            updated.role = "Software Developer"
            assumptions.append("Assumed 'Software Developer' for broad 'Developer' role after 2 clarification rounds.")
        else:
            assumptions.append(f"Proceeded with broad role '{old_role}' after 2 clarification rounds.")

    if not updated.location or not updated.location.strip():
        updated.location = "United States" if updated.country_code == "us" else "India"
        assumptions.append(f"Assumed location '{updated.location}' after 2 clarification rounds.")
    else:
        assumptions.append(f"Proceeded with location '{updated.location}' as provided after 2 clarification rounds.")

    if not updated.country_code or len(updated.country_code.strip()) != 2:
        updated.country_code = "us"
        assumptions.append("Assumed country_code 'us' because no valid country was specified.")

    if updated.seniority is None:
        assumptions.append("Assumed all seniority levels (no seniority filter applied).")

    return updated, assumptions


def intake_node(state: AgentState, llm: Any = None) -> dict[str, Any]:
    """Parse the hiring request, evaluate clarity, or apply defaults after 2 rounds."""
    raw_request = state.get("raw_request", "")
    qa_log = state.get("qa_log", [])
    clarification_round = state.get("clarification_round", 0)
    at_cap = clarification_round >= MAX_CLARIFICATION_ROUNDS

    extra_instruction = (
        "Clarification limit (2 rounds) reached. You MUST set is_clear=True, "
        "questions=[], and fill in sensible defaults for any remaining ambiguity."
        if at_cap
        else "Evaluate clarity and return up to 3 targeted questions only if needed."
    )

    model = llm if llm is not None else get_llm(cheap=False)
    structured_llm = model.with_structured_output(IntakeResult)
    chain = INTAKE_PROMPT | structured_llm

    result: IntakeResult = chain.invoke(
        {
            "raw_request": raw_request,
            "qa_history": _format_qa_history(qa_log),
            "extra_instruction": extra_instruction,
        }
    )

    if at_cap and not result.is_clear:
        fixed_request, new_assumptions = _apply_defaults_for_cap(result.request)
        return {
            "request": fixed_request,
            "is_clear": True,
            "pending_questions": [],
            "assumptions": new_assumptions,
        }

    if at_cap:
        # Even if the LLM marked is_clear=True at cap, ensure no questions remain.
        return {
            "request": result.request,
            "is_clear": True,
            "pending_questions": [],
        }

    return {
        "request": result.request,
        "is_clear": result.is_clear,
        "pending_questions": [] if result.is_clear else result.questions[:3],
    }
