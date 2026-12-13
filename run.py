import json
import sys
import uuid
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command

from agent.graph import build_graph
from agent.llm import LLMUnavailableError


def _serialize(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def main() -> int:
    load_dotenv()

    if len(sys.argv) < 2 or not sys.argv[1].strip():
        print('Usage: python run.py "<hiring request>"')
        return 1

    raw_request = " ".join(sys.argv[1:]).strip()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    graph = build_graph()
    payload: Any = {
        "raw_request": raw_request,
        "clarification_round": 0,
        "qa_log": [],
        "assumptions": [],
        "postings": [],
        "fetch_attempts": 0,
        "pages_used": 0,
        "run_notes": [],
    }

    while True:
        try:
            result = graph.invoke(payload, config=config)
        except LLMUnavailableError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        interrupts = result.get("__interrupt__")
        if not interrupts:
            break

        intr = interrupts[0]
        value = intr.value if hasattr(intr, "value") else intr
        questions = value.get("questions", []) if isinstance(value, dict) else []

        print("\nClarification needed:")
        answers: list[str] = []
        for idx, question in enumerate(questions, start=1):
            print(f"  {idx}. {question}")
            answer = input("  Your answer: ").strip()
            answers.append(answer)

        payload = Command(resume=answers)

    postings = result.get("postings", [])
    output = {
        "thread_id": thread_id,
        "request": _serialize(result.get("request")),
        "search_plan": result.get("search_plan"),
        "postings_count": len(postings),
        "sample_titles": [p.get("title") for p in postings[:5]],
        "fetch_attempts": result.get("fetch_attempts", 0),
        "pages_used": result.get("pages_used", 0),
        "qa_log": result.get("qa_log", []),
        "assumptions": result.get("assumptions", []),
        "run_notes": result.get("run_notes", []),
    }
    print("\nFinal state:")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
