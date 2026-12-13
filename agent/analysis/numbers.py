import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from agent.schemas import Posting

_SENIORITY_RE = re.compile(
    r"\b(senior|sr\.?|lead|principal|staff|architect|manager|head|director|"
    r"[4-9]\+?\s*(?:-\s*\d+\s*)?years?|1\d\+?\s*years?)\b",
    re.IGNORECASE,
)

# Confidence thresholds based on sample size: >=30 gives reliable market signal, 10-29 is directional, <10 is sparse.
CONFIDENCE_HIGH_MIN = 30
CONFIDENCE_MEDIUM_MIN = 10

HOURS_PER_YEAR = 2080
DAYS_PER_YEAR = 260
WEEKS_PER_YEAR = 52
MONTHS_PER_YEAR = 12

_PERIOD_MULTIPLIER: dict[str, int] = {
    "YEAR": 1,
    "YEARLY": 1,
    "ANNUAL": 1,
    "ANNUM": 1,
    "MONTH": MONTHS_PER_YEAR,
    "MONTHLY": MONTHS_PER_YEAR,
    "WEEK": WEEKS_PER_YEAR,
    "WEEKLY": WEEKS_PER_YEAR,
    "DAY": DAYS_PER_YEAR,
    "DAILY": DAYS_PER_YEAR,
    "HOUR": HOURS_PER_YEAR,
    "HOURLY": HOURS_PER_YEAR,
}


def confidence_for_count(count: int) -> Literal["High", "Medium", "Low"]:
    """Map supporting posting count to High/Medium/Low confidence."""
    if count >= CONFIDENCE_HIGH_MIN:
        return "High"
    if count >= CONFIDENCE_MEDIUM_MIN:
        return "Medium"
    return "Low"


def _parse_posted_at(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _annualize_salary(posting: Posting, target_currency: str) -> tuple[Optional[float], bool]:
    """Return (annual_local_midpoint, excluded_due_to_other_currency)."""
    s_min = posting.salary_min
    s_max = posting.salary_max
    if s_min is None and s_max is None:
        return None, False

    if posting.salary_currency:
        if posting.salary_currency.strip().upper() != target_currency.strip().upper():
            return None, True

    if s_min is not None and s_max is not None:
        base = (s_min + s_max) / 2.0
    else:
        base = s_min if s_min is not None else float(s_max)  # type: ignore[arg-type]

    if base <= 0:
        return None, False

    period_key = (posting.salary_period or "YEAR").strip().upper()
    mult = _PERIOD_MULTIPLIER.get(period_key)
    if mult is None:
        return None, False

    return round(base * mult, 2), False


def compute_outlook_label(
    *,
    relevant_count: int,
    pages_fetched: int = 1,
    distinct_employers: int,
    recency_30d_share: float,
    recency_7d_share: float = 0.0,
    seniority_ask_share: float = 0.0,
    above_median_pay_signal: bool = False,
    fetch_attempts: int = 1,
    search_succeeded: bool = True,
) -> tuple[Literal["Favourable", "Competitive", "Hard to fill"], int, dict[str, int]]:
    """Compute hiring outlook label from a 0-100 hiring-pressure score (demand signals only).

    Components (0-100):
      - volume_per_page (0-15): min(15, round((relevant_count / max(1, pages_fetched)) * 1.5))
      - employer_spread (0-10): min(10, round(distinct_employers * 0.35))
      - recency_urgency (0-20): round(recency_30d_share * 10 + recency_7d_share * 10)
      - seniority_asks (0-30): round(seniority_ask_share * 30)
      - pay_premium (0-15): 15 if p75 >= 1.25 * median else 0
      - thin_supply_after_broaden (0-70): 70 if fetch_attempts >= 2 and relevant_count < 15 else 0

    Thresholds (0-100):
      - < 35  -> "Favourable" (low hiring pressure)
      - 35-69 -> "Competitive" (moderate hiring pressure)
      - >= 70 -> "Hard to fill" (high hiring pressure)
    """
    if not search_succeeded and relevant_count == 0:
        breakdown = {
            "volume_per_page": 0,
            "employer_spread": 0,
            "recency_urgency": 0,
            "seniority_asks": 0,
            "pay_premium": 0,
            "thin_supply_after_broaden": 0,
            "total": 0,
        }
        return "Competitive", 0, breakdown

    per_page = relevant_count / max(1, pages_fetched)
    volume_pts = min(15, round(per_page * 1.5))
    employer_pts = min(10, round(max(0, distinct_employers) * 0.35))
    recency_pts = round(
        max(0.0, min(1.0, recency_30d_share)) * 10
        + max(0.0, min(1.0, recency_7d_share)) * 10
    )
    seniority_pts = round(max(0.0, min(1.0, seniority_ask_share)) * 30)
    pay_pts = 15 if above_median_pay_signal else 0
    thin_supply_pts = 70 if (search_succeeded and fetch_attempts >= 2 and relevant_count < 15) else 0

    score = min(100, volume_pts + employer_pts + recency_pts + seniority_pts + pay_pts + thin_supply_pts)
    breakdown = {
        "volume_per_page": volume_pts,
        "employer_spread": employer_pts,
        "recency_urgency": recency_pts,
        "seniority_asks": seniority_pts,
        "pay_premium": pay_pts,
        "thin_supply_after_broaden": thin_supply_pts,
        "total": score,
    }

    if score < 35:
        return "Favourable", score, breakdown
    if score < 70:
        return "Competitive", score, breakdown
    return "Hard to fill", score, breakdown


def compute_numbers(
    postings: list[Posting | dict[str, Any]],
    *,
    target_currency: str,
    pages_fetched: int = 1,
    fetch_attempts: int = 1,
    search_succeeded: bool = True,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Compute demand, recency, top employers, annual compensation, and outlook in pure Python."""
    items = [p if isinstance(p, Posting) else Posting.model_validate(p) for p in postings]
    ref_now = now or datetime.now(timezone.utc)
    total = len(items)

    within_7d_ids: list[str] = []
    within_30d_ids: list[str] = []
    older_ids: list[str] = []
    unknown_date_ids: list[str] = []

    employer_counts: Counter[str] = Counter()
    employer_ids: dict[str, list[str]] = defaultdict(list)

    annual_salaries: list[float] = []
    salary_posting_ids: list[str] = []
    excluded_other_currency_ids: list[str] = []
    seniority_ask_count = 0

    for p in items:
        text_for_sen = f"{p.title} {' '.join(p.qualifications)} {p.description[:1000]}"
        if _SENIORITY_RE.search(text_for_sen):
            seniority_ask_count += 1
        dt = _parse_posted_at(p.posted_at)
        if dt is None:
            unknown_date_ids.append(p.id)
        else:
            age_days = (ref_now - dt).total_seconds() / 86400.0
            if age_days <= 7.0:
                within_7d_ids.append(p.id)
                within_30d_ids.append(p.id)
            elif age_days <= 30.0:
                within_30d_ids.append(p.id)
            else:
                older_ids.append(p.id)

        if p.employer:
            emp = p.employer.strip()
            if emp:
                employer_counts[emp] += 1
                employer_ids[emp].append(p.id)

        annual_val, excluded_currency = _annualize_salary(p, target_currency)
        if excluded_currency:
            excluded_other_currency_ids.append(p.id)
        elif annual_val is not None:
            annual_salaries.append(annual_val)
            salary_posting_ids.append(p.id)

    top_employers = [
        {
            "employer": emp,
            "count": count,
            "posting_ids": employer_ids[emp][:3],
        }
        for emp, count in employer_counts.most_common(5)
    ]

    pay_count = len(annual_salaries)
    if pay_count == 0:
        median_val = p25_val = p75_val = None
    elif pay_count == 1:
        median_val = p25_val = p75_val = float(round(annual_salaries[0]))
    else:
        median_val = float(round(statistics.median(annual_salaries)))
        q25, _, q75 = statistics.quantiles(annual_salaries, n=4, method="inclusive")
        p25_val = float(round(q25))
        p75_val = float(round(q75))

    disclosure_rate = round(pay_count / total, 4) if total > 0 else 0.0
    recency_30d_share = (len(within_30d_ids) / total) if total > 0 else 0.0
    recency_7d_share = (len(within_7d_ids) / total) if total > 0 else 0.0
    seniority_ask_share = (seniority_ask_count / total) if total > 0 else 0.0
    above_median_pay = bool(
        median_val is not None and p75_val is not None and median_val > 0 and p75_val >= 1.25 * median_val
    )
    distinct_employers = len(employer_counts)

    outlook_label, outlook_score, outlook_breakdown = compute_outlook_label(
        relevant_count=total,
        pages_fetched=pages_fetched,
        distinct_employers=distinct_employers,
        recency_30d_share=recency_30d_share,
        recency_7d_share=recency_7d_share,
        seniority_ask_share=seniority_ask_share,
        above_median_pay_signal=above_median_pay,
        fetch_attempts=fetch_attempts,
        search_succeeded=search_succeeded,
    )

    return {
        "demand": {
            "relevant_count": total,
            "confidence": confidence_for_count(total),
            "sample_posting_ids": [p.id for p in items[:5]],
            "distinct_employers": distinct_employers,
            "recency": {
                "within_7d": len(within_7d_ids),
                "within_7d_ids": within_7d_ids[:5],
                "within_30d": len(within_30d_ids),
                "within_30d_ids": within_30d_ids[:5],
                "older": len(older_ids),
                "older_ids": older_ids[:5],
                "unknown": len(unknown_date_ids),
                "unknown_ids": unknown_date_ids[:5],
            },
            "top_employers": top_employers,
        },
        "compensation": {
            "currency": target_currency.upper(),
            "period": "YEAR",
            "postings_with_pay": pay_count,
            "confidence": confidence_for_count(pay_count),
            "disclosure_rate": disclosure_rate,
            "median": median_val,
            "p25": p25_val,
            "p75": p75_val,
            "salary_posting_ids": salary_posting_ids[:5],
            "excluded_other_currency": len(excluded_other_currency_ids),
            "excluded_other_currency_ids": excluded_other_currency_ids[:5],
        },
        "outlook": {
            "label": outlook_label,
            "score": outlook_score,
            "breakdown": outlook_breakdown,
        },
    }
