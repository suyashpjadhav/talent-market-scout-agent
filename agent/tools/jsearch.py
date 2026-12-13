import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from agent.schemas import Posting

load_dotenv()

JSEARCH_HOST = "jsearch.p.rapidapi.com"
JSEARCH_URL = f"https://{JSEARCH_HOST}/search-v2"
CACHE_DIR = Path(".cache") / "jsearch"

DEFAULT_FIELDS = ",".join(
    [
        "job_id",
        "job_title",
        "employer_name",
        "job_city",
        "job_state",
        "job_country",
        "job_posted_at_datetime_utc",
        "job_min_salary",
        "job_max_salary",
        "job_salary_period",
        "job_salary_currency",
        "job_is_remote",
        "job_description",
        "job_highlights",
        "job_publisher",
        "job_apply_link",
    ]
)


class JSearchError(RuntimeError):
    """Raised when a JSearch API call fails or is blocked by offline/budget rules."""


class _RetryableHTTPError(JSearchError):
    """Internal error for transient HTTP statuses (429, 5xx) that tenacity should retry."""


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, (_RetryableHTTPError, httpx.TimeoutException, httpx.TransportError))


def _offline_mode() -> bool:
    return os.getenv("JSEARCH_OFFLINE", "false").strip().lower() in {"1", "true", "yes"}


def _max_pages_per_run() -> int:
    raw = os.getenv("MAX_PAGES_PER_RUN", "8").strip()
    try:
        val = int(raw)
        return max(1, val)
    except ValueError:
        return 8


def _canonical_params(
    *,
    query: str,
    country: str,
    date_posted: str = "month",
    num_pages: int = 1,
    cursor: Optional[str] = None,
    work_from_home: Optional[bool] = None,
    employment_types: Optional[str] = None,
    job_requirements: Optional[str] = None,
    fields: Optional[str] = DEFAULT_FIELDS,
) -> dict[str, str]:
    params: dict[str, str] = {
        "query": query.strip(),
        "country": country.strip().lower(),
        "date_posted": date_posted.strip().lower(),
        "num_pages": str(max(1, int(num_pages))),
    }
    if cursor:
        params["cursor"] = cursor
    if work_from_home is not None:
        params["work_from_home"] = "true" if work_from_home else "false"
    if employment_types:
        params["employment_types"] = employment_types.strip()
    if job_requirements:
        params["job_requirements"] = job_requirements.strip()
    if fields:
        params["fields"] = fields
    return params


def _normalized_cache_params(params: dict[str, str]) -> dict[str, str]:
    norm = dict(params)
    if "query" in norm:
        norm["query"] = " ".join(norm["query"].strip().lower().split())
    if "country" in norm:
        norm["country"] = norm["country"].strip().lower()
    if "date_posted" in norm:
        norm["date_posted"] = norm["date_posted"].strip().lower()
    return norm


def _cache_path(params: dict[str, str], cache_dir: Path = CACHE_DIR) -> Path:
    canonical = json.dumps(_normalized_cache_params(params), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.json"


def _legacy_cache_path(params: dict[str, str], cache_dir: Path = CACHE_DIR) -> Path:
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.json"


class JSearchClient:
    """HTTP client for JSearch /search-v2 with disk caching, retries, and page-budget enforcement."""

    def __init__(
        self,
        *,
        max_pages: Optional[int] = None,
        cache_dir: Path = CACHE_DIR,
        offline: Optional[bool] = None,
        transport: Optional[httpx.BaseTransport] = None,
        timeout: float = 20.0,
    ) -> None:
        self.max_pages = max_pages if max_pages is not None else _max_pages_per_run()
        self.cache_dir = cache_dir
        self.offline = _offline_mode() if offline is None else offline
        self.transport = transport
        self.timeout = timeout
        self.pages_used = 0

    @property
    def pages_remaining(self) -> int:
        return max(0, self.max_pages - self.pages_used)

    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        reraise=True,
    )
    def _send_request(self, params: dict[str, str], api_key: str) -> dict[str, Any]:
        headers = {
            "X-RapidAPI-Key": api_key,
            "X-RapidAPI-Host": JSEARCH_HOST,
        }
        client_kwargs: dict[str, Any] = {"timeout": self.timeout}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport
        with httpx.Client(**client_kwargs) as client:
            resp = client.get(JSEARCH_URL, params=params, headers=headers)
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            raise _RetryableHTTPError(f"JSearch transient HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise JSearchError(f"JSearch HTTP {resp.status_code}")
        try:
            return resp.json()
        except ValueError as exc:
            raise JSearchError("JSearch returned invalid JSON") from exc

    def search_raw(
        self,
        *,
        query: str,
        country: str,
        date_posted: str = "month",
        num_pages: int = 1,
        cursor: Optional[str] = None,
        work_from_home: Optional[bool] = None,
        employment_types: Optional[str] = None,
        job_requirements: Optional[str] = None,
        fields: Optional[str] = DEFAULT_FIELDS,
    ) -> tuple[dict[str, Any], bool]:
        """Fetch raw JSearch /search-v2 JSON, returning (payload, from_cache)."""
        requested_pages = max(1, int(num_pages))
        params = _canonical_params(
            query=query,
            country=country,
            date_posted=date_posted,
            num_pages=requested_pages,
            cursor=cursor,
            work_from_home=work_from_home,
            employment_types=employment_types,
            job_requirements=job_requirements,
            fields=fields,
        )
        cache_file = _cache_path(params, self.cache_dir)
        legacy_file = _legacy_cache_path(params, self.cache_dir)
        if cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            return data, True
        if legacy_file.exists():
            data = json.loads(legacy_file.read_text(encoding="utf-8"))
            return data, True

        if self.offline:
            raise JSearchError(
                f"JSEARCH_OFFLINE=true and no cached response for query='{params['query']}'."
            )

        if self.pages_remaining <= 0:
            raise JSearchError(
                f"Page budget exhausted ({self.pages_used}/{self.max_pages} live pages used)."
            )

        if requested_pages > self.pages_remaining:
            requested_pages = self.pages_remaining
            params = _canonical_params(
                query=query,
                country=country,
                date_posted=date_posted,
                num_pages=requested_pages,
                cursor=cursor,
                work_from_home=work_from_home,
                employment_types=employment_types,
                job_requirements=job_requirements,
                fields=fields,
            )
            cache_file = _cache_path(params, self.cache_dir)
            legacy_file = _legacy_cache_path(params, self.cache_dir)
            if cache_file.exists():
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                return data, True
            if legacy_file.exists():
                data = json.loads(legacy_file.read_text(encoding="utf-8"))
                return data, True

        api_key = os.getenv("RAPIDAPI_KEY", "").strip()
        if not api_key:
            raise JSearchError("RAPIDAPI_KEY is missing. Set it in .env.")

        try:
            payload = self._send_request(params, api_key)
        except JSearchError:
            raise
        except Exception as exc:
            raise JSearchError(f"JSearch request failed: {type(exc).__name__}") from exc

        self.pages_used += requested_pages
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload, False


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,18}\d)(?!\w)")


def redact(text: str) -> str:
    """Mask email addresses and phone numbers in posting text."""
    if not text:
        return text
    cleaned = _EMAIL_RE.sub("[EMAIL_REDACTED]", text)

    def _replace_phone(match: re.Match[str]) -> str:
        candidate = match.group(0)
        digits = sum(ch.isdigit() for ch in candidate)
        if 10 <= digits <= 15:
            return "[PHONE_REDACTED]"
        return candidate

    return _PHONE_RE.sub(_replace_phone, cleaned)


def _clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _clean_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


_NON_SALARY_CONTEXT_RE = re.compile(
    r"\b(?:bonus|sign[- ]?on|signing|stipend|relocation|equity|rsu|401\s*\(?k\)?|revenue|funding|budget|sales|grant|tuition)\b",
    re.IGNORECASE,
)

_USD_RANGE_RE = re.compile(
    r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*([kK])?\s*(?:-|–|—|to)\s*\$?\s?(\d[\d,]*(?:\.\d+)?)\s*([kK])?"
    r"(?:\s*(USD|CAD|AUD|SGD|NZD|HKD))?"
    r"(?:\s*(per\s+(?:year|yr|annum|hour|hr|month|mo)|/\s*(?:year|yr|hour|hr|month|mo)|annually|hourly|a\s+year|an\s+hour))?",
    re.IGNORECASE,
)

_INR_LPA_RANGE_RE = re.compile(
    r"(?:₹|INR)?\s*(\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(?:₹|INR)?\s*(\d+(?:\.\d+)?)\s*LPA\b",
    re.IGNORECASE,
)


def _parse_amount(num_str: str, k_suffix: Optional[str]) -> Optional[float]:
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    if k_suffix:
        val *= 1000.0
    return val


def extract_salary_from_text(
    text: str,
) -> tuple[Optional[float], Optional[float], Optional[str], Optional[str]]:
    """Conservatively extract an unambiguous salary range from job description text.

    Returns (salary_min, salary_max, salary_period, salary_currency), or all None.
    """
    if not text:
        return None, None, None, None

    for m in _USD_RANGE_RE.finditer(text):
        low = _parse_amount(m.group(1), m.group(2))
        high = _parse_amount(m.group(3), m.group(4))
        cur_tag = (m.group(5) or "USD").upper()
        unit = (m.group(6) or "").lower()

        if low is None or high is None or low <= 0 or high < low:
            continue
        if cur_tag != "USD":
            continue

        prefix = text[max(0, m.start() - 40) : m.start()]
        if _NON_SALARY_CONTEXT_RE.search(prefix):
            continue

        is_hourly = any(tok in unit for tok in ("hour", "hr"))
        is_monthly = any(tok in unit for tok in ("month", "mo"))
        if is_monthly:
            continue

        if is_hourly:
            if 10.0 <= low <= high <= 500.0:
                return round(low, 2), round(high, 2), "HOUR", "USD"
            continue

        is_annual_unit = any(tok in unit for tok in ("year", "yr", "annum", "annual"))
        if is_annual_unit and 20_000.0 <= low <= high <= 1_000_000.0:
            return round(low, 2), round(high, 2), "YEAR", "USD"
        if not unit and 25_000.0 <= low <= high <= 1_000_000.0:
            return round(low, 2), round(high, 2), "YEAR", "USD"

    for m in _INR_LPA_RANGE_RE.finditer(text):
        try:
            low_lpa = float(m.group(1))
            high_lpa = float(m.group(2))
        except ValueError:
            continue
        if 1.0 <= low_lpa <= high_lpa <= 300.0:
            return round(low_lpa * 100_000.0, 2), round(high_lpa * 100_000.0, 2), "YEAR", "INR"

    return None, None, None, None


def normalize_posting(raw: dict[str, Any]) -> Posting:
    """Convert a raw JSearch /search-v2 job dict into a normalized Posting."""
    title = _clean_str(raw.get("job_title")) or ""
    employer = _clean_str(raw.get("employer_name"))
    city = _clean_str(raw.get("job_city"))
    raw_id = _clean_str(raw.get("job_id"))
    if not raw_id:
        fallback_key = f"{title.lower()}|{(employer or '').lower()}|{(city or '').lower()}"
        raw_id = hashlib.sha256(fallback_key.encode("utf-8")).hexdigest()[:16]

    highlights = raw.get("job_highlights")
    quals: list[str] = []
    if isinstance(highlights, dict):
        raw_quals = highlights.get("Qualifications")
        if isinstance(raw_quals, list):
            quals = [redact(str(q).strip()) for q in raw_quals if q and str(q).strip()]

    is_remote_raw = raw.get("job_is_remote")
    is_remote = bool(is_remote_raw) if is_remote_raw is not None else None

    description = redact(str(raw.get("job_description") or ""))
    sal_min = _clean_float(raw.get("job_min_salary"))
    sal_max = _clean_float(raw.get("job_max_salary"))
    sal_period = _clean_str(raw.get("job_salary_period"))
    sal_currency = _clean_str(raw.get("job_salary_currency"))
    sal_source: Optional[str] = None

    if sal_min is not None or sal_max is not None:
        sal_source = "structured"
    else:
        t_min, t_max, t_period, t_currency = extract_salary_from_text(description)
        if t_min is not None and t_max is not None:
            sal_min, sal_max, sal_period, sal_currency = t_min, t_max, t_period, t_currency
            sal_source = "text"

    return Posting(
        id=raw_id,
        title=title,
        employer=employer,
        city=city,
        state=_clean_str(raw.get("job_state")),
        country=_clean_str(raw.get("job_country")),
        posted_at=_clean_str(raw.get("job_posted_at_datetime_utc")),
        salary_min=sal_min,
        salary_max=sal_max,
        salary_period=sal_period,
        salary_currency=sal_currency,
        salary_source=sal_source,  # type: ignore[arg-type]
        is_remote=is_remote,
        description=description,
        qualifications=quals,
        publisher=_clean_str(raw.get("job_publisher")),
        apply_url=_clean_str(raw.get("job_apply_link")),
    )


def normalize_response(payload: dict[str, Any]) -> tuple[list[Posting], Optional[str]]:
    """Extract normalized Postings and pagination cursor from a JSearch /search-v2 response."""
    data = payload.get("data")
    cursor: Optional[str] = None
    if isinstance(data, dict):
        raw_jobs = data.get("jobs") or []
        raw_cursor = data.get("cursor")
        cursor = str(raw_cursor) if raw_cursor else None
    elif isinstance(data, list):
        raw_jobs = data
    else:
        raw_jobs = []

    postings = [normalize_posting(item) for item in raw_jobs if isinstance(item, dict)]
    return postings, cursor


def make_search_jobs_tool(
    client: JSearchClient,
    collector: Optional[list[Posting]] = None,
    query_log: Optional[list[dict[str, Any]]] = None,
):
    """Create a LangChain @tool bound to a run-scoped JSearchClient and posting collector."""
    query_pages: dict[str, int] = {}
    cursor_owner: dict[str, str] = {}

    @tool
    def search_jobs(
        query: str,
        country: str,
        date_posted: str = "month",
        num_pages: int = 1,
        cursor: Optional[str] = None,
        work_from_home: Optional[bool] = None,
        employment_types: Optional[str] = None,
        job_requirements: Optional[str] = None,
    ) -> str:
        """Search live job postings via JSearch /search-v2.

        Args:
            query: Search query combining role and location, e.g. "data analyst in bangalore".
            country: Required lowercase 2-letter ISO country code, e.g. "in" for India or "us" for US.
            date_posted: Posting recency filter: "all", "today", "3days", "week", or "month".
            num_pages: Number of pages to fetch (10 results per page; each live page costs 1 credit).
            cursor: Optional pagination cursor from a previous search_jobs response.
            work_from_home: Optional remote filter (True for remote only, False for onsite, None for all).
            employment_types: Optional comma-separated types: FULLTIME, CONTRACTOR, PARTTIME, INTERN.
            job_requirements: Optional comma-separated filters: under_3_years_experience, more_than_3_years_experience, no_experience, no_degree.
        """
        try:
            norm_q = " ".join(query.strip().lower().split())
            q_key = f"{norm_q}|{country.strip().lower()}|{date_posted.strip().lower()}"
            effective_cursor = cursor
            if effective_cursor:
                owner = cursor_owner.get(effective_cursor)
                if q_key not in query_pages or (owner is not None and owner != q_key):
                    effective_cursor = None

            payload, from_cache = client.search_raw(
                query=query,
                country=country,
                date_posted=date_posted,
                num_pages=num_pages,
                cursor=effective_cursor,
                work_from_home=work_from_home,
                employment_types=employment_types,
                job_requirements=job_requirements,
            )
            postings, next_cursor = normalize_response(payload)
            if next_cursor:
                cursor_owner[next_cursor] = q_key
            if collector is not None:
                collector.extend(postings)
            if query_log is not None:
                if effective_cursor and q_key in query_pages:
                    page_num = query_pages[q_key] + 1
                    query_pages[q_key] = page_num
                    page_label = f"{page_num} via cursor"
                else:
                    query_pages[q_key] = 1
                    page_label = "1"
                query_log.append(
                    {
                        "query": query,
                        "country": country,
                        "date_posted": date_posted,
                        "num_pages": num_pages,
                        "cursor": effective_cursor or "",
                        "next_cursor": next_cursor,
                        "page_label": page_label,
                        "cached": from_cache,
                        "results": len(postings),
                    }
                )
            summary = {
                "count": len(postings),
                "cursor": next_cursor,
                "cached": from_cache,
                "pages_remaining": client.pages_remaining,
                "sample_titles": [p.title for p in postings[:5]],
            }
            return json.dumps(summary, ensure_ascii=False)
        except Exception as exc:
            if query_log is not None:
                query_log.append(
                    {
                        "query": query,
                        "country": country,
                        "date_posted": date_posted,
                        "num_pages": num_pages,
                        "page_label": "1",
                        "cached": False,
                        "results": 0,
                        "error": str(exc),
                    }
                )
            return f"ERROR: {exc}"

    return search_jobs


search_jobs = make_search_jobs_tool(JSearchClient())
