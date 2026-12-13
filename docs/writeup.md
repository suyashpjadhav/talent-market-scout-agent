# Talent Market Scout: Engineering Writeup

## Architecture

I separated the agent into an LLM layer for intent parsing, tool calling, skill extraction, and prose, and a pure-Python analysis layer (`agent/analysis/`) for every number in the brief. The LangGraph `StateGraph` runs `intake -> plan_search -> fetch_postings -> fan_out_skills -> extract_skills -> analyse -> write_brief`. Postings are split into batches of 20 and processed concurrently via LangGraph `Send`. In `write_brief`, the model produces a structured `MarketBrief`, then Python overwrites `insights` counts and confidence, `salary_band`, `top_skills`, and `hiring_outlook.label` from `analysis`. A post-check rejects drafts containing snake_case identifiers, raw decimals, or "range" around p25-p75 and retries once. The FastAPI backend (`api/main.py`) runs the graph in a background thread with `stream_mode="updates"` so the Next.js UI can poll `current_node` every 1.5s through `/api/*` rewrites.

## Human-in-the-loop

Two `interrupt()` pauses run on top of `MemorySaver` and resume with `Command(resume=...)` using the same `thread_id`:

- Clarification (`clarify`) pauses when the role or location is too broad, asking up to 3 questions. A 2-round cap ensures the graph always progresses using deterministic defaults if answers stay vague.
- Plan approval (`approve_plan`) pauses after `plan_search` when `require_plan_approval` is enabled (default in the API, `--approve-plan` in `run.py`). Users can edit title variants, location, date range, and target postings; invalid edits fall back to the original plan and record an assumption.

An `InMemoryStore` (`("prefs", user_id)`) persists explicit `currency`, `seniority`, and `remote` preferences across runs without overriding values stated in a new request.

## Failure modes observed and fixed

- Salary: The Austin Software Engineer run initially showed 0 of 37 postings with pay, which looked like a bug. Inspecting the cached JSearch payloads showed that JSearch returned no structured salary fields at all, while about 10 of 40 Austin descriptions stated pay in text. I added a conservative text extractor in `agent/tools/jsearch.py` tagged `salary_source="text"`. Bangalore postings rarely mention pay even in text, so those briefs honestly report pay as not disclosed.
- Outlook: My first scoring formula pointed the wrong way and labelled strong-demand markets as Favourable. The first fix overshot, scoring Data Analyst in Bangalore as Hard to fill because employer spread is near 1.0 in any sample. I cut the employer-spread weight and recalibrated against tests for big-metro, niche, and small-location cases.
- Skills: Early runs found SQL in only 7 of 34 Data Analyst postings. Descriptions were truncated at 1500 characters and the extraction prompt was loose. Raising the limit to 3000 characters and tightening the extraction prompt brought SQL to a believable share.
- Failed search vs thin market: An offline cache-miss run returned 0 postings and looked identical to a niche role with no matches. Tracking `search_succeeded` separately from `len(postings)` separated API or offline failures from a genuinely thin market.

## What it still gets wrong

- The keyword relevance filter lets adjacent roles in, such as general Business Analyst roles under a Data Analyst search.
- The model phrases search queries slightly differently across runs, so sampled postings vary from run to run.
- Counts are a page-budget sample, not total market size.
- Text salary extraction misses unusual or non-standard pay formats.
- The hiring outlook is demand-only because job boards do not provide applicant counts.
- The clarify step sometimes asks questions on requests that are already specific enough, such as Marine Biologist in Shimla.
- In-memory state (run registry, `MemorySaver`, and `InMemoryStore`) resets when the Render instance restarts or sleeps.

## What's next

- Move the checkpointer and preference store to Postgres or SQLite so state survives restarts and supports multiple workers.
- Add supply-side signals such as candidate counts or talent-pool estimates alongside job-board demand.
- Replace the keyword title filter with a lightweight relevance classifier.
- Run automated evals over a fixed set of requests whenever prompts change.
- Stream node progress over Server-Sent Events instead of 1.5s polling.
