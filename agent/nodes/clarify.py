from typing import Any

from langgraph.types import interrupt

from agent.state import AgentState


def clarify_node(state: AgentState) -> dict[str, Any]:
    """Pause execution via interrupt() to collect answers to clarifying questions."""
    questions = state.get("pending_questions", [])
    answers = interrupt({"type": "clarify", "questions": questions})

    qa_entries: list[dict[str, str]] = []
    if isinstance(answers, list):
        for idx, question in enumerate(questions):
            ans = str(answers[idx]).strip() if idx < len(answers) else ""
            qa_entries.append({"question": question, "answer": ans})
    elif isinstance(answers, dict):
        for question in questions:
            ans = str(answers.get(question, "")).strip()
            qa_entries.append({"question": question, "answer": ans})
    else:
        ans_text = "" if answers is None else str(answers).strip()
        for idx, question in enumerate(questions):
            qa_entries.append({"question": question, "answer": ans_text if idx == 0 else ""})

    return {
        "qa_log": qa_entries,
        "clarification_round": state.get("clarification_round", 0) + 1,
        "pending_questions": [],
    }
