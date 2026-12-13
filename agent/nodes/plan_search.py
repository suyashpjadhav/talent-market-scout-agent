import json
from typing import Any

from agent.llm import invoke_structured
from agent.prompts import PLAN_SEARCH_PROMPT
from agent.schemas import HiringRequest, SearchPlan
from agent.state import AgentState
from agent.tools.jsearch import _max_pages_per_run


def _format_qa(qa_log: list[dict[str, str]]) -> str:
    if not qa_log:
        return "None"
    return "\n".join(f"Q: {item.get('question', '')}\nA: {item.get('answer', '')}" for item in qa_log)


def plan_search_node(state: AgentState, llm: Any = None) -> dict[str, Any]:
    """Build a SearchPlan from the normalized HiringRequest, Q&A log, and assumptions."""
    raw_req = state.get("request")
    if isinstance(raw_req, HiringRequest):
        req = raw_req
    elif isinstance(raw_req, dict):
        req = HiringRequest.model_validate(raw_req)
    else:
        raise ValueError("plan_search_node requires a valid HiringRequest in state['request'].")

    qa_log = state.get("qa_log", [])
    assumptions = state.get("assumptions", [])
    max_pages_limit = _max_pages_per_run()

    plan: SearchPlan = invoke_structured(
        PLAN_SEARCH_PROMPT,
        {
            "max_pages_limit": max_pages_limit,
            "request_json": json.dumps(req.model_dump(), ensure_ascii=False),
            "qa_history": _format_qa(qa_log),
            "assumptions": "\n".join(f"- {a}" for a in assumptions) if assumptions else "None",
        },
        SearchPlan,
        llm=llm,
    )

    variants = [v.strip() for v in plan.title_variants if v and v.strip()]
    if not variants:
        variants = [req.role]
    deduped_variants = list(dict.fromkeys(variants))[:4]

    normalized_plan = plan.model_copy(
        update={
            "title_variants": deduped_variants,
            "location": plan.location.strip() or req.location,
            "country_code": req.country_code.strip().lower(),
            "max_pages": min(max(1, plan.max_pages), max_pages_limit),
        }
    )

    return {"search_plan": normalized_plan.model_dump()}
