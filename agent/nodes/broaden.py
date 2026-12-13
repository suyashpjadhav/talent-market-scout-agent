from typing import Any

from agent.schemas import HiringRequest
from agent.state import AgentState

_COUNTRY_NAMES = {
    "in": "India",
    "us": "United States",
    "gb": "United Kingdom",
    "ca": "Canada",
    "au": "Australia",
    "sg": "Singapore",
    "de": "Germany",
    "fr": "France",
}

_CITY_TO_STATE = {
    "bangalore": "Karnataka",
    "bengaluru": "Karnataka",
    "mumbai": "Maharashtra",
    "pune": "Maharashtra",
    "hyderabad": "Telangana",
    "chennai": "Tamil Nadu",
    "delhi": "Delhi NCR",
    "gurgaon": "Haryana",
    "noida": "Uttar Pradesh",
    "austin": "Texas",
    "dallas": "Texas",
    "houston": "Texas",
    "san francisco": "California",
    "los angeles": "California",
    "seattle": "Washington",
    "new york": "New York",
}


def _extra_variants_for_role(role: str, existing: list[str]) -> list[str]:
    existing_lower = {v.strip().lower() for v in existing}
    role_lower = role.strip().lower()
    candidates: list[str] = []
    if "analyst" in role_lower:
        candidates.extend(["Business Intelligence Analyst", "Reporting Analyst", "Analytics Specialist"])
    elif "engineer" in role_lower or "developer" in role_lower:
        candidates.extend([f"Senior {role}", f"{role} Specialist", "Software Developer"])
    elif "scientist" in role_lower:
        candidates.extend(["Applied Scientist", "Machine Learning Engineer", "Data Analyst"])
    else:
        candidates.extend([f"Senior {role}", f"Associate {role}", f"{role} Specialist"])

    return [c for c in candidates if c.lower() not in existing_lower][:2]


def broaden_node(state: AgentState) -> dict[str, Any]:
    """Deterministically widen the SearchPlan when too few postings were found."""
    plan = dict(state.get("search_plan") or {})
    raw_req = state.get("request")
    req = raw_req if isinstance(raw_req, HiringRequest) else HiringRequest.model_validate(raw_req)

    attempts = int(state.get("fetch_attempts", 1))
    assumptions: list[str] = []

    variants = list(plan.get("title_variants") or [req.role])
    old_date = str(plan.get("date_posted") or "month")
    old_loc = str(plan.get("location") or req.location)
    cc = str(plan.get("country_code") or req.country_code).lower()

    if attempts <= 1:
        added = _extra_variants_for_role(req.role, variants)
        if added:
            variants.extend(added)
            plan["title_variants"] = variants
            assumptions.append(f"Added broader title variants: {', '.join(added)}.")
        if old_date != "all":
            plan["date_posted"] = "all"
            assumptions.append(f"Widened date_posted from '{old_date}' to 'all'.")
    else:
        if old_date != "all":
            plan["date_posted"] = "all"
            assumptions.append(f"Widened date_posted from '{old_date}' to 'all'.")

        country_name = _COUNTRY_NAMES.get(cc, cc.upper())
        state_name = _CITY_TO_STATE.get(old_loc.strip().lower())
        if state_name and old_loc.strip().lower() != state_name.lower():
            plan["location"] = state_name
            assumptions.append(f"Widened location from '{old_loc}' to '{state_name}'.")
        elif old_loc.strip().lower() != country_name.lower():
            plan["location"] = country_name
            assumptions.append(f"Widened location from '{old_loc}' to '{country_name}'.")

    return {
        "search_plan": plan,
        "assumptions": assumptions,
    }
