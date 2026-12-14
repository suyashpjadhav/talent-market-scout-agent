# Talent Market Scout

I built Talent Market Scout as a human-in-the-loop LangGraph agent that turns a hiring request like "Data Analyst, Bangalore" into an evidence-backed talent market brief. It reports how many jobs are open in the fetched sample, what they pay, which skills employers ask for, and how hard the role is to hire.

- **Live app**: https://talent-market-scout-agent-nine.vercel.app
- **API health check**: https://talent-market-scout-api-xbzm.onrender.com/health

The API runs on a free Render instance, so it may take up to a minute to wake up after sitting idle.

## How it works

The agent runs as a compiled LangGraph `StateGraph` documented in [docs/graph.md](docs/graph.md). All nodes share a typed `AgentState`:

| Field | Type | Why it exists |
| --- | --- | --- |
| `raw_request` | `str` | Original unmodified hiring request from the user. |
| `request` | `Optional[HiringRequest]` | Structured role, location, country code, seniority, remote, and currency parsed at intake. |
| `is_clear` | `bool` | Controls whether intake pauses for clarification or moves to search planning. |
| `pending_questions` | `list[str]` | Up to 3 clarifying questions for the current pause. |
| `clarification_round` | `int` | Tracks clarification rounds so the loop stops after 2 rounds. |
| `qa_log` | `Annotated[list[dict[str, str]], operator.add]` | Question and answer pairs collected across clarification rounds. |
| `assumptions` | `Annotated[list[str], operator.add]` | Records defaulted fields, saved preferences applied, and salary or currency fallbacks. |
| `search_plan` | `Optional[dict[str, Any]]` | Title variants, location, date range, target postings, and page cap used by the fetcher. |
| `postings` | `list[dict[str, Any]]` | Deduplicated, relevance-filtered job postings from JSearch. |
| `fetch_attempts` | `int` | Counts fetch and broaden cycles so broadening stops after at most 2 retries. |
| `pages_used` | `int` | Live JSearch pages consumed in the run against `MAX_PAGES_PER_RUN`. |
| `search_succeeded` | `bool` | Separates an API or network failure from a thin market with 0 matches. |
| `search_errors` | `Annotated[list[str], operator.add]` | Error messages from failed JSearch calls. |
| `extracted_skills` | `Annotated[list[dict[str, Any]], operator.add]` | Per-posting skill lists merged across parallel `Send` batches. |
| `analysis` | `Optional[dict[str, Any]]` | Pure-Python demand, compensation, skills, and outlook numbers. |
| `brief` | `Optional[dict[str, Any]]` | Final structured `MarketBrief` rendered to JSON and Markdown. |
| `run_notes` | `Annotated[list[str], operator.add]` | Queries run and plan-approval notes shown in Run Notes. |
| `preferences_used` | `list[str]` | Saved user preferences applied during intake for the current run. |

Two human-in-the-loop pauses use LangGraph's `interrupt()` and resume with `Command(resume=...)` through a `MemorySaver` checkpointer keyed by `thread_id`:

- Clarification (`clarify`) fires when the role or location is too broad, such as "Engineer, Texas". It is capped at 2 rounds, after which deterministic defaults apply.
- Plan approval (`approve_plan`) fires after `plan_search` when `require_plan_approval` is enabled (default `true` in the API, optional via `--approve-plan` in `run.py`). You can approve the search plan as proposed or edit title variants, location, date range, and target postings.

## Design decisions

- All counts, shares, salary percentiles, and outlook scores are computed in Python (`agent/analysis/`). The LLM only parses requests, drives the search tool, extracts skills, and writes the prose summary and insights, then `write_brief` overwrites numeric fields from `analysis`.
- Confidence is tagged High (>= 30), Medium (10-29), or Low (< 10). Demand confidence uses total analysed postings, while pay confidence uses the number of postings that disclosed a salary.
- Because job boards do not expose applicant supply, the hiring outlook (`Favourable`, `Competitive`, `Hard to fill`) is a deterministic hiring-pressure score built from demand signals (volume per page, employer spread, 7-day recency, seniority asks, pay premium, and thin supply after broadening), with the breakdown printed in Run Notes.
- Disclosed salaries are normalised to annual local currency without exchange-rate conversion. When JSearch leaves structured salary fields empty, a conservative regex in `agent/tools/jsearch.py` extracts pay from the posting description (`salary_source="text"`).
- Skills are counted at most once per posting and merged through an alias table (`postgres` to `postgresql`, `k8s` to `kubernetes`, `powerbi` to `power bi`).
- Postings are split into batches of 20 and fanned out concurrently via LangGraph `Send` so large result sets do not overflow context or rate limits.
- Structured LLM calls retry transient and parse errors, fall back to a secondary model on failure, and support disk caching in `.cache/llm/`. The `write_brief` node rejects drafts with snake_case identifiers, raw decimals, or "range" around p25-p75 and retries once.
- An `InMemoryStore` under namespace `("prefs", user_id)` saves explicit `currency`, `seniority`, and `remote` preferences across runs without overriding anything stated in a new request.

## Data source and LLM

- I used JSearch (`/search-v2` on RapidAPI, backed by Google for Jobs) instead of Adzuna, because Adzuna now requires a card for more than 25 test calls and the assessment allows any public jobs API. Responses are cached on disk under `.cache/jsearch/`, capped by `MAX_PAGES_PER_RUN=8`, and can run offline with `JSEARCH_OFFLINE=true`.
- By default the agent uses Gemini Flash Lite (`gemini-3.5-flash-lite` with `gemini-3.1-flash-lite` fallback; free tier is 15 requests/min and 500/day per model). A typical run uses about 5 to 13 LLM calls depending on clarification rounds and posting batch count. OpenAI is also supported via `LLM_PROVIDER=openai`.

## Setup and run

Requires Python 3.12 (tested on 3.12.8, the same version Render uses).

```powershell
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
# Optional, for tests and pyflakes:
pip install -r requirements-dev.txt
```

Copy `.env.example` to `.env`. A live run needs a Gemini API key and a JSearch key (free RapidAPI plan). Without keys you can still run the test suite, which uses saved fixtures and fake LLMs. `JSEARCH_OFFLINE=true` makes searches read only from your local cache, which fills up as you run live searches.

Run from the CLI:

```powershell
.venv\Scripts\python.exe run.py "Data Analyst, Bangalore" --out out\da
.venv\Scripts\python.exe run.py "Engineer, Texas" --approve-plan --user suyash
```

Run the API and Next.js web app locally:

```powershell
# Terminal 1 (API)
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 (Web UI)
cd web
npm install
npm run dev
```

For production deployment on Render and Vercel, see [DEPLOY.md](DEPLOY.md).

Run tests and lint:

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pyflakes agent api run.py tests
```

## Samples

- [samples/clear_request](samples/clear_request): "Data Analyst, Bangalore" with 17 postings analysed, 0 salaries disclosed, and a Competitive outlook.
- [samples/ambiguous_request](samples/ambiguous_request): "Engineer, Texas" clarified to Software Engineer in Austin, Texas, with 52 postings analysed, 18 with pay disclosed, and a Competitive outlook.
- [samples/niche_request](samples/niche_request): "Marine Biologist, Shimla" with 2 postings analysed after broadening and a Hard to fill outlook.

## Known limitations

- Searches are capped by `MAX_PAGES_PER_RUN`, so counts reflect the fetched sample rather than total market size.
- Live searches are constrained by JSearch's free monthly quota, which is why the disk cache and `JSEARCH_OFFLINE` mode exist.
- Indian postings rarely disclose pay even in descriptions, so Indian briefs often report pay as not disclosed.
- Text salary extraction is conservative and misses unusual or non-standard pay formats.
- Title relevance filtering is keyword-based and lets some adjacent roles through.
- The hiring outlook uses demand signals only because public job boards do not expose candidate-supply data.
- The run registry, `MemorySaver` checkpointer, and `InMemoryStore` live in process memory and reset when the Render instance restarts or sleeps.
- `uvicorn` runs with `--workers 1` by design so all requests share the same in-memory state.
