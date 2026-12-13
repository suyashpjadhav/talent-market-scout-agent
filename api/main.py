import os
import threading
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from agent.analysis.markdown import render_brief_markdown
from agent.graph import DEFAULT_STORE, build_graph
from agent.llm import LLMUnavailableError
from agent.store import clear_user_prefs, load_user_prefs

load_dotenv()

RunStatus = Literal["running", "waiting", "done", "error"]


class CreateRunRequest(BaseModel):
    request: str = Field(..., min_length=1, max_length=200)
    require_plan_approval: bool = True
    user_id: str = "anonymous"

    @field_validator("request")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned or len(cleaned) > 200:
            raise ValueError("request must be 1-200 non-whitespace characters.")
        return cleaned

    @field_validator("user_id")
    @classmethod
    def _clean_user_id(cls, v: str) -> str:
        return (v or "anonymous").strip() or "anonymous"


class CreateRunResponse(BaseModel):
    thread_id: str
    status: RunStatus


class InterruptInfo(BaseModel):
    type: str
    payload: dict[str, Any]


class RunStateResponse(BaseModel):
    thread_id: str
    status: RunStatus
    current_node: Optional[str] = None
    interrupt: Optional[InterruptInfo] = None
    brief: Optional[dict[str, Any]] = None
    brief_markdown: Optional[str] = None
    metrics: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class ResumeRunRequest(BaseModel):
    value: Any


def _allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return ["http://localhost:3000"]
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost:3000"]


def _initial_state(raw_request: str) -> dict[str, Any]:
    return {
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


def _extract_interrupt(raw_interrupts: Any) -> Optional[dict[str, Any]]:
    if not raw_interrupts:
        return None
    first = raw_interrupts[0] if isinstance(raw_interrupts, (list, tuple)) else raw_interrupts
    val = first.value if hasattr(first, "value") else first
    if not isinstance(val, dict):
        return {"type": "clarify", "payload": {"questions": []}}
    intr_type = str(val.get("type") or "clarify")
    payload = {k: v for k, v in val.items() if k != "type"}
    return {"type": intr_type, "payload": payload}


def _serialize_brief(brief: Any) -> Optional[dict[str, Any]]:
    if brief is None:
        return None
    if hasattr(brief, "model_dump"):
        return brief.model_dump()
    if isinstance(brief, dict):
        return brief
    return None


def _extract_metrics(analysis: Any) -> Optional[dict[str, Any]]:
    if not isinstance(analysis, dict):
        return None
    comp = analysis.get("compensation") or {}
    skills = analysis.get("skills") or {}
    top_skills = [
        {
            "name": s.get("display_name") or s.get("skill") or "",
            "count": int(s.get("count", 0)),
        }
        for s in (skills.get("top_skills") or [])[:8]
        if s.get("display_name") or s.get("skill")
    ]
    return {
        "median_pay": comp.get("median"),
        "currency": comp.get("currency"),
        "period": comp.get("period"),
        "postings_with_pay": int(comp.get("postings_with_pay", 0)),
        "top_skills": top_skills,
    }


def _validate_resume_value(intr: dict[str, Any], value: Any) -> None:
    intr_type = intr.get("type")
    payload = intr.get("payload") or {}

    if intr_type == "clarify":
        questions = payload.get("questions") or []
        if not isinstance(value, list):
            raise HTTPException(
                status_code=422,
                detail="Clarify resume value must be a list of answer strings.",
            )
        if len(value) != len(questions):
            raise HTTPException(
                status_code=422,
                detail=f"Expected {len(questions)} answer(s), got {len(value)}.",
            )
        if not all(isinstance(item, str) for item in value):
            raise HTTPException(
                status_code=422,
                detail="Each clarify answer must be a string.",
            )
        return

    if intr_type == "plan_approval":
        if not isinstance(value, dict) or "approve" not in value or not isinstance(value["approve"], bool):
            raise HTTPException(
                status_code=422,
                detail="Plan approval resume value must be an object with a boolean 'approve' field.",
            )
        if "plan" in value and value["plan"] is not None and not isinstance(value["plan"], dict):
            raise HTTPException(
                status_code=422,
                detail="Edited 'plan' must be an object.",
            )
        return

    raise HTTPException(status_code=422, detail=f"Unsupported interrupt type: {intr_type}")


def create_app(llm: Any = None, jsearch_client: Any = None, store: Any = None) -> FastAPI:
    Path(".cache").mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="Talent Market Scout API")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    active_store = store if store is not None else DEFAULT_STORE
    graph = build_graph(llm=llm, jsearch_client=jsearch_client, store=active_store)
    runs: dict[str, dict[str, Any]] = {}
    runs_lock = threading.Lock()

    def _run_graph(
        thread_id: str,
        payload: Any,
        require_plan_approval: bool,
        user_id: str,
    ) -> None:
        provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        config: dict[str, Any] = {
            "configurable": {
                "thread_id": thread_id,
                "user_id": user_id,
                "require_plan_approval": require_plan_approval,
            },
            "max_concurrency": 2 if provider == "google" else 3,
        }

        pending_interrupt: Optional[dict[str, Any]] = None
        try:
            for chunk in graph.stream(payload, config=config, stream_mode="updates"):
                if not isinstance(chunk, dict):
                    continue
                if "__interrupt__" in chunk:
                    pending_interrupt = _extract_interrupt(chunk["__interrupt__"])
                    if pending_interrupt:
                        node_hint = (
                            "approve_plan"
                            if pending_interrupt["type"] == "plan_approval"
                            else "clarify"
                        )
                        with runs_lock:
                            if thread_id in runs:
                                runs[thread_id]["current_node"] = node_hint
                    continue

                for node_name in chunk.keys():
                    if node_name and not str(node_name).startswith("__"):
                        with runs_lock:
                            if thread_id in runs:
                                runs[thread_id]["current_node"] = str(node_name)

            snapshot = graph.get_state(config)
            if pending_interrupt is None and getattr(snapshot, "interrupts", None):
                pending_interrupt = _extract_interrupt(snapshot.interrupts)

            if pending_interrupt is not None:
                with runs_lock:
                    if thread_id in runs:
                        runs[thread_id]["status"] = "waiting"
                        runs[thread_id]["interrupt"] = pending_interrupt
                return

            values = getattr(snapshot, "values", {}) or {}
            brief = _serialize_brief(values.get("brief"))
            brief_md = render_brief_markdown(brief) if brief else None
            metrics = _extract_metrics(values.get("analysis"))
            with runs_lock:
                if thread_id in runs:
                    runs[thread_id]["status"] = "done"
                    runs[thread_id]["interrupt"] = None
                    runs[thread_id]["brief"] = brief
                    runs[thread_id]["brief_markdown"] = brief_md
                    runs[thread_id]["metrics"] = metrics
        except LLMUnavailableError:
            with runs_lock:
                if thread_id in runs:
                    runs[thread_id]["status"] = "error"
                    runs[thread_id]["interrupt"] = None
                    runs[thread_id]["error"] = "Model quota exhausted, try again later"
        except Exception:
            with runs_lock:
                if thread_id in runs:
                    runs[thread_id]["status"] = "error"
                    runs[thread_id]["interrupt"] = None
                    runs[thread_id]["error"] = "Run failed due to an unexpected error."

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "name": "Talent Market Scout API",
            "health": "/health",
            "docs": "/docs",
        }

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/prefs/{user_id}")
    def get_prefs(user_id: str) -> dict[str, Any]:
        return {"user_id": user_id, "preferences": load_user_prefs(active_store, user_id)}

    @app.delete("/prefs/{user_id}")
    def delete_prefs(user_id: str) -> dict[str, Any]:
        clear_user_prefs(active_store, user_id)
        return {"user_id": user_id, "preferences": {}}

    @app.post("/runs", response_model=CreateRunResponse)
    def create_run(body: CreateRunRequest) -> CreateRunResponse:
        thread_id = str(uuid.uuid4())
        with runs_lock:
            runs[thread_id] = {
                "thread_id": thread_id,
                "status": "running",
                "current_node": "intake",
                "interrupt": None,
                "brief": None,
                "brief_markdown": None,
                "metrics": None,
                "error": None,
                "require_plan_approval": body.require_plan_approval,
                "user_id": body.user_id,
            }

        worker = threading.Thread(
            target=_run_graph,
            args=(thread_id, _initial_state(body.request), body.require_plan_approval, body.user_id),
            daemon=True,
        )
        worker.start()
        return CreateRunResponse(thread_id=thread_id, status="running")

    @app.get("/runs/{thread_id}", response_model=RunStateResponse)
    def get_run(thread_id: str) -> RunStateResponse:
        with runs_lock:
            entry = runs.get(thread_id)
            if entry is None:
                raise HTTPException(status_code=404, detail="Run not found")
            data = dict(entry)

        return RunStateResponse(
            thread_id=data["thread_id"],
            status=data["status"],
            current_node=data["current_node"],
            interrupt=InterruptInfo(**data["interrupt"]) if data["interrupt"] else None,
            brief=data["brief"],
            brief_markdown=data["brief_markdown"],
            metrics=data.get("metrics"),
            error=data["error"],
        )

    @app.post("/runs/{thread_id}/resume", response_model=CreateRunResponse)
    def resume_run(thread_id: str, body: ResumeRunRequest) -> CreateRunResponse:
        with runs_lock:
            entry = runs.get(thread_id)
            if entry is None:
                raise HTTPException(status_code=404, detail="Run not found")
            if entry["status"] != "waiting" or entry["interrupt"] is None:
                raise HTTPException(status_code=422, detail="Run is not waiting for input.")
            intr = dict(entry["interrupt"])
            require_plan_approval = bool(entry["require_plan_approval"])
            user_id = str(entry.get("user_id") or "anonymous")

        _validate_resume_value(intr, body.value)

        with runs_lock:
            runs[thread_id]["status"] = "running"
            runs[thread_id]["interrupt"] = None

        worker = threading.Thread(
            target=_run_graph,
            args=(thread_id, Command(resume=body.value), require_plan_approval, user_id),
            daemon=True,
        )
        worker.start()
        return CreateRunResponse(thread_id=thread_id, status="running")

    return app


app = create_app()
