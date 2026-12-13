# Agent Graph

Generated from `build_graph().get_graph().draw_mermaid()`:

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	clarify(clarify)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_postings(fetch_postings)
	broaden(broaden)
	fan_out_skills(fan_out_skills)
	extract_skills(extract_skills)
	analyse(analyse)
	write_brief(write_brief)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse --> write_brief;
	approve_plan --> fetch_postings;
	broaden --> fetch_postings;
	clarify --> intake;
	extract_skills --> analyse;
	fan_out_skills -.-> analyse;
	fan_out_skills -.-> extract_skills;
	fetch_postings -.-> broaden;
	fetch_postings -.-> fan_out_skills;
	intake -.-> clarify;
	intake -.-> plan_search;
	plan_search -.-> approve_plan;
	plan_search -.-> fetch_postings;
	write_brief --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Nodes

- `intake`: Parses the raw request and any clarifying answers into a `HiringRequest`, decides whether the request is clear, loads saved user preferences from the `InMemoryStore` for empty fields, and saves explicit preferences (`currency`, `seniority`, `remote`).
- `clarify`: Pauses the graph via `interrupt({"type": "clarify", "questions": ...})` and appends the returned answers to `qa_log`.
- `plan_search`: Builds a `SearchPlan` (2 to 4 title variants, location, `country_code`, `date_posted`, `target_postings`, `max_pages` capped by `MAX_PAGES_PER_RUN`).
- `approve_plan`: Pauses via `interrupt({"type": "plan_approval", "plan": ...})` so the user can approve or edit the search plan. Invalid edits fall back to the original plan and record an assumption.
- `fetch_postings`: Runs a tool-calling loop with the `search_jobs` `@tool` bound to the model, deduplicating postings by job id and by `(title, employer, city)`, filtering for relevance, and stopping when `target_postings` or the page budget is reached.
- `broaden`: Expands the `SearchPlan` when too few postings are found (widening `date_posted` to `"all"`, adding fallback title variants, or stepping location up to state/country).
- `fan_out_skills`: Pass-through barrier node that triggers `route_skill_batches`.
- `extract_skills`: Runs in parallel over 20-posting batches to extract structured technical skills from posting descriptions and qualifications.
- `analyse`: Pure-Python step that computes demand counts, annual local-currency salary percentiles (with text salary fallback), merged skill counts, confidence tiers, and the hiring-pressure score.
- `write_brief`: Generates the `MarketBrief` via structured output, enforces plain-English checks (no snake_case, no raw decimals, no calling p25-p75 a "range"), overwrites computed numeric fields from `analysis`, and handles zero-posting runs.

## Decision Points

1. **Clarify or skip (`route_after_intake`)**: Routes to `clarify` if `is_clear` is `False` and `clarification_round < 2`. Otherwise routes to `plan_search` (applying deterministic defaults if the 2-round cap was reached).
2. **Approve plan (`route_after_plan_search`)**: Routes to `approve_plan` when `configurable.require_plan_approval` is `True` (default in the FastAPI backend and `run.py --approve-plan`), or skips straight to `fetch_postings` when `False`.
3. **Enough postings or broaden (`route_after_fetch`)**: Routes to `broaden` when `len(postings) < 15` (`MIN_POSTINGS`) and `fetch_attempts < 3` (at most 2 broaden retries). Otherwise routes to `fan_out_skills`.

## `Send` Fan-Out (`route_skill_batches`)

If `postings` is empty, `route_skill_batches` skips directly to `analyse`. Otherwise it splits `postings` into slices of `SKILL_BATCH_SIZE = 20` and emits a `Send("extract_skills", {"batch": ...})` for each slice. LangGraph runs those batches concurrently (capped by `max_concurrency`) and merges their outputs into `extracted_skills` via `operator.add` before `analyse` runs.
