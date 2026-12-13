import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command

from agent.analysis.markdown import render_brief_markdown
from agent.graph import build_graph
from agent.llm import LLMUnavailableError, get_call_counts, reset_call_counts


def _serialize(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", nargs="+", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--out", dest="out_dir", default=None, help="Directory to save brief and artifacts")
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        default=False,
        help="Pause after search planning for plan approval/edits",
    )
    parser.add_argument(
        "--user",
        dest="user_id",
        default="local",
        help="User ID for saved preferences (default: local)",
    )
    return parser.parse_args(argv)


def main() -> int:
    load_dotenv()

    try:
        args = _parse_args(sys.argv[1:])
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    raw_request = " ".join(args.request).strip()
    if not raw_request:
        print('Usage: python run.py "<hiring request>" [--out <dir>]')
        return 1

    thread_id = str(uuid.uuid4())
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    config: dict[str, Any] = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": (args.user_id or "local").strip() or "local",
            "require_plan_approval": bool(args.approve_plan),
        },
        "max_concurrency": 2 if provider == "google" else 3,
    }
    reset_call_counts()

    graph = build_graph()
    payload: Any = {
        "raw_request": raw_request,
        "clarification_round": 0,
        "qa_log": [],
        "assumptions": [],
        "postings": [],
        "fetch_attempts": 0,
        "pages_used": 0,
        "search_succeeded": False,
        "search_errors": [],
        "extracted_skills": [],
        "run_notes": [],
        "preferences_used": [],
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
        intr_type = value.get("type", "clarify") if isinstance(value, dict) else "clarify"

        if intr_type == "plan_approval":
            plan = value.get("plan", {}) if isinstance(value, dict) else {}
            print("\nProposed search plan:")
            print(json.dumps(plan, indent=2))
            choice = input("  Approve as-is? [Y/n]: ").strip().lower()
            if choice in ("", "y", "yes"):
                payload = Command(resume={"approve": True})
            else:
                edited_raw = input("  Enter edited plan JSON (leave blank to approve as-is): ").strip()
                if not edited_raw:
                    payload = Command(resume={"approve": True})
                else:
                    try:
                        edited_plan = json.loads(edited_raw)
                        payload = Command(resume={"approve": True, "plan": edited_plan})
                    except json.JSONDecodeError:
                        payload = Command(resume={"approve": True, "plan": edited_raw})
        else:
            questions = value.get("questions", []) if isinstance(value, dict) else []

            print("\nClarification needed:")
            answers: list[str] = []
            for idx, question in enumerate(questions, start=1):
                print(f"  {idx}. {question}")
                answer = input("  Your answer: ").strip()
                answers.append(answer)

            payload = Command(resume=answers)

    brief = _serialize(result.get("brief"))
    brief_md = render_brief_markdown(brief) if brief else ""

    if args.out_dir:
        out_path = Path(args.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "brief.json").write_text(
            json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_path / "brief.md").write_text(brief_md, encoding="utf-8")
        (out_path / "questions.json").write_text(
            json.dumps(result.get("qa_log", []), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_path / "postings.json").write_text(
            json.dumps(result.get("postings", []), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if brief_md:
        print("\n" + brief_md)
    else:
        print(json.dumps({"thread_id": thread_id, "analysis": result.get("analysis")}, indent=2))
    call_counts = get_call_counts()
    if call_counts:
        print(f"LLM calls: {json.dumps(call_counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
