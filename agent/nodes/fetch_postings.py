import json
import re
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agent.llm import (
    LLMUnavailableError,
    _invoke_with_retry,
    _sanitize_error_reason,
    get_llm,
    get_model_names,
)
from agent.prompts import FETCH_POSTINGS_SYSTEM_PROMPT
from agent.schemas import HiringRequest, Posting
from agent.state import AgentState
from agent.tools.jsearch import JSearchClient, _max_pages_per_run, make_search_jobs_tool

MIN_POSTINGS = 15
_MAX_TOOL_ITERATIONS = 8

_STOP_MODIFIERS = {
    "senior", "junior", "lead", "staff", "principal", "associate", "intern",
    "entry", "level", "mid", "sr", "jr", "i", "ii", "iii", "iv",
    "remote", "onsite", "hybrid", "in", "and", "or", "of", "for", "the", "a", "with",
}


def _norm_token(tok: str) -> str:
    if tok == "biology":
        return "biologist"
    return tok


def _phrase_token_sets(role: str, variants: list[str]) -> tuple[list[str], list[set[str]]]:
    phrases = [p.strip().lower() for p in [role, *variants] if p and p.strip()]
    token_sets: list[set[str]] = []
    for phrase in phrases:
        toks = {
            _norm_token(tok)
            for tok in re.findall(r"[a-z0-9]+", phrase)
            if tok not in _STOP_MODIFIERS and (len(tok) >= 3 or tok in {"ai", "bi", "ml", "qa", "hr", "ui", "ux"})
        }
        if toks:
            token_sets.append(toks)
    return phrases, token_sets


def is_relevant_title(title: str, role: str, variants: list[str]) -> bool:
    """Return True if posting title matches the role or a full planned variant phrase."""
    title_lower = (title or "").strip().lower()
    if not title_lower:
        return False
    phrases, token_sets = _phrase_token_sets(role, variants)
    if not phrases and not token_sets:
        return True
    if any(phrase in title_lower for phrase in phrases):
        return True
    title_tokens = {_norm_token(tok) for tok in re.findall(r"[a-z0-9]+", title_lower)}
    return any(p_tokens <= title_tokens for p_tokens in token_sets)


def dedupe_and_filter_postings(
    postings: list[Posting],
    role: str,
    variants: list[str],
) -> list[Posting]:
    """Deduplicate by id and (title, employer, city), and drop clearly irrelevant titles."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    result: list[Posting] = []

    for p in postings:
        if not is_relevant_title(p.title, role, variants):
            continue
        if p.id in seen_ids:
            continue
        norm_key = (
            p.title.strip().lower(),
            (p.employer or "").strip().lower(),
            (p.city or "").strip().lower(),
        )
        if norm_key[0] and norm_key in seen_keys:
            continue
        seen_ids.add(p.id)
        if norm_key[0]:
            seen_keys.add(norm_key)
        result.append(p)

    return result


def fetch_postings_node(
    state: AgentState,
    llm: Any = None,
    jsearch_client: Optional[JSearchClient] = None,
) -> dict[str, Any]:
    """Use the LLM with search_jobs tool to fetch, normalize, dedupe, and filter postings."""
    raw_req = state.get("request")
    req = raw_req if isinstance(raw_req, HiringRequest) else HiringRequest.model_validate(raw_req)
    plan = state.get("search_plan") or {}
    variants = list(plan.get("title_variants") or [req.role])
    country_code = str(plan.get("country_code") or req.country_code).lower()
    date_posted = str(plan.get("date_posted") or "month")
    location = str(plan.get("location") or req.location)
    target_postings = int(plan.get("target_postings") or 50)

    already_used = int(state.get("pages_used", 0))
    plan_cap = int(plan.get("max_pages") or _max_pages_per_run())
    env_cap = _max_pages_per_run()
    remaining_budget = max(0, min(plan_cap, env_cap) - already_used)

    client = jsearch_client or JSearchClient(max_pages=remaining_budget)
    collected: list[Posting] = []
    query_log: list[dict[str, Any]] = []
    search_tool = make_search_jobs_tool(client, collector=collected, query_log=query_log)

    if client.pages_remaining > 0:
        model = llm if llm is not None else get_llm(cheap=False, for_tools=True)
        bound_model = model.bind_tools([search_tool])

        sys_msg = SystemMessage(
            content=FETCH_POSTINGS_SYSTEM_PROMPT.format(
                country_code=country_code,
                date_posted=date_posted,
                target_postings=target_postings,
            )
        )
        human_msg = HumanMessage(
            content=(
                f"SearchPlan: {json.dumps(plan, ensure_ascii=False)}\n"
                f"Role: {req.role}\n"
                f"Location: {location}\n"
                f"Remote preference: {req.remote}\n"
                f"Remaining live page budget: {client.pages_remaining}\n"
                f"Postings already collected: {len(state.get('postings', []))}"
            )
        )
        messages: list[Any] = [sys_msg, human_msg]

        model_label = get_model_names()[0] if llm is None else None
        for _ in range(_MAX_TOOL_ITERATIONS):
            try:
                response = _invoke_with_retry(
                    bound_model,
                    messages,
                    max_attempts=2,
                    backoff_seconds=0.5,
                    model_label=model_label,
                )
            except Exception as exc:
                raise LLMUnavailableError(
                    f"Tool-calling LLM call failed in fetch_postings: {_sanitize_error_reason(exc)}"
                ) from exc

            messages.append(response)
            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                break

            for tc in tool_calls:
                tc_name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                tc_args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
                tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
                if tc_name == search_tool.name:
                    tool_output = search_tool.invoke(tc_args)
                else:
                    tool_output = f"ERROR: Unknown tool '{tc_name}'"
                messages.append(ToolMessage(content=str(tool_output), tool_call_id=tc_id))

            if client.pages_remaining <= 0:
                break

    existing = [
        p if isinstance(p, Posting) else Posting.model_validate(p)
        for p in state.get("postings", [])
    ]
    merged = dedupe_and_filter_postings(existing + collected, req.role, variants)

    # Enforce target_postings / budget / variant & cursor exhaustion in code if the model stopped early.
    if client.pages_remaining > 0 and len(merged) < target_postings:
        seen_query_cursors: set[tuple[str, str]] = set()
        seen_queries: set[str] = set()
        pending_cursors: list[tuple[str, str]] = []
        for entry in query_log:
            q_norm = " ".join(str(entry.get("query") or "").strip().lower().split())
            seen_queries.add(q_norm)
            seen_query_cursors.add((q_norm, str(entry.get("cursor") or "")))
            cur = entry.get("next_cursor")
            if cur and int(entry.get("results") or 0) > 0:
                if (q_norm, str(cur)) not in seen_query_cursors:
                    pending_cursors.append((str(entry.get("query") or ""), str(cur)))

        max_extra = max(1, client.pages_remaining + len(variants) + 2)
        steps = 0
        while len(merged) < target_postings and client.pages_remaining > 0 and steps < max_extra:
            steps += 1
            call_args: Optional[dict[str, Any]] = None
            if pending_cursors:
                q_str, cur_str = pending_cursors.pop(0)
                q_norm = " ".join(q_str.strip().lower().split())
                if (q_norm, cur_str) in seen_query_cursors:
                    continue
                seen_query_cursors.add((q_norm, cur_str))
                call_args = {
                    "query": q_str,
                    "country": country_code,
                    "date_posted": date_posted,
                    "num_pages": 1,
                    "cursor": cur_str,
                }
            else:
                next_q: Optional[str] = None
                for var in variants:
                    candidate = f"{var} in {location}".strip()
                    c_norm = " ".join(candidate.lower().split())
                    if c_norm not in seen_queries:
                        seen_queries.add(c_norm)
                        seen_query_cursors.add((c_norm, ""))
                        next_q = candidate
                        break
                if not next_q:
                    break
                call_args = {
                    "query": next_q,
                    "country": country_code,
                    "date_posted": date_posted,
                    "num_pages": 1,
                }

            if req.remote is True:
                call_args["work_from_home"] = True

            before_len = len(query_log)
            search_tool.invoke(call_args)
            if len(query_log) > before_len:
                last_entry = query_log[-1]
                new_cur = last_entry.get("next_cursor")
                if new_cur and int(last_entry.get("results") or 0) > 0:
                    q_norm = " ".join(str(last_entry.get("query") or "").strip().lower().split())
                    if (q_norm, str(new_cur)) not in seen_query_cursors:
                        pending_cursors.append((str(last_entry.get("query") or ""), str(new_cur)))

            merged = dedupe_and_filter_postings(existing + collected, req.role, variants)

    new_attempts = int(state.get("fetch_attempts", 0)) + 1

    run_notes: list[str] = []
    for entry in query_log:
        page_label = entry.get("page_label", "1")
        if entry.get("error"):
            run_notes.append(
                f"Query '{entry['query']}' (country={entry['country']}, "
                f"date_posted={entry['date_posted']}) failed: {entry['error']}"
            )
        else:
            run_notes.append(
                f"Query '{entry['query']}' (page {page_label}, country={entry['country']}, "
                f"date_posted={entry['date_posted']}, cached={entry['cached']}) -> {entry['results']} postings"
            )
    if not query_log and client.pages_remaining <= 0:
        run_notes.append("Fetch skipped: live page budget already exhausted.")

    new_assumptions: list[str] = []
    if new_attempts >= 3 and len(merged) < MIN_POSTINGS:
        new_assumptions.append(f"only {len(merged)} relevant postings found")

    any_succeeded_now = any(not entry.get("error") for entry in query_log)
    search_succeeded = bool(state.get("search_succeeded", False)) or any_succeeded_now or bool(merged)
    search_errors = [str(entry["error"]) for entry in query_log if entry.get("error")]
    if not query_log and client.pages_remaining <= 0 and not search_succeeded:
        search_errors.append("live page budget exhausted before any query succeeded")

    return {
        "postings": [p.model_dump() for p in merged],
        "fetch_attempts": new_attempts,
        "pages_used": already_used + client.pages_used,
        "search_succeeded": search_succeeded,
        "search_errors": search_errors,
        "run_notes": run_notes,
        "assumptions": new_assumptions,
    }
