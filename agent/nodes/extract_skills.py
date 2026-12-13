import json
from typing import Any

from agent.llm import invoke_structured
from agent.prompts import SKILL_EXTRACT_PROMPT
from agent.schemas import SkillBatchResult
from agent.state import AgentState

SKILL_BATCH_SIZE = 20
_MAX_DESC_CHARS = 3000


def extract_skills_node(state: AgentState | dict[str, Any], llm: Any = None) -> dict[str, Any]:
    """Extract technical skills for a batch of postings using the cheap model."""
    batch = state.get("batch") or []
    if not batch:
        return {"extracted_skills": []}

    compact_batch = [
        {
            "posting_id": str(p.get("id", "")),
            "title": str(p.get("title", "")),
            "qualifications": p.get("qualifications") or [],
            "description": str(p.get("description") or "")[:_MAX_DESC_CHARS],
        }
        for p in batch
    ]

    result: SkillBatchResult = invoke_structured(
        SKILL_EXTRACT_PROMPT,
        {"batch_json": json.dumps(compact_batch, ensure_ascii=False)},
        SkillBatchResult,
        llm=llm,
        cheap=True,
    )

    return {
        "extracted_skills": [item.model_dump() for item in result.items],
    }
