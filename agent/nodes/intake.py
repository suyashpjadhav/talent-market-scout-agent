import re
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from agent.llm import invoke_structured
from agent.prompts import INTAKE_PROMPT
from agent.schemas import HiringRequest, IntakeResult
from agent.state import AgentState
from agent.store import load_user_prefs, save_user_prefs

MAX_CLARIFICATION_ROUNDS = 2

_BROAD_ROLES = {"engineer", "developer", "manager", "analyst", "designer", "consultant", "specialist"}

_US_STATES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut",
    "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa",
    "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts", "michigan",
    "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada", "new hampshire",
    "new jersey", "new mexico", "new york", "north carolina", "north dakota", "ohio",
    "oklahoma", "oregon", "pennsylvania", "rhode island", "south carolina", "south dakota",
    "tennessee", "texas", "utah", "vermont", "virginia", "washington", "west virginia",
    "wisconsin", "wyoming",
}

_COUNTRY_NAMES = {"india", "us", "usa", "united states", "uk", "united kingdom", "canada", "australia", "germany", "singapore"}

_COUNTRY_CURRENCY: dict[str, tuple[str, str]] = {
    "in": ("INR", "India"),
    "us": ("USD", "the US"),
    "gb": ("GBP", "the UK"),
    "ca": ("CAD", "Canada"),
    "au": ("AUD", "Australia"),
    "sg": ("SGD", "Singapore"),
    "de": ("EUR", "Germany"),
    "fr": ("EUR", "France"),
}

_CURRENCY_MENTION_RE = re.compile(r"\b(INR|USD|EUR|GBP|CAD|AUD|SGD|rupees?|dollars?|rs\.?)\b|[₹$€£]", re.IGNORECASE)


def _format_qa_history(qa_log: list[dict[str, str]]) -> str:
    if not qa_log:
        return "None"
    return "\n".join(
        f"Q: {item.get('question', '')}\nA: {item.get('answer', '')}"
        for item in qa_log
    )


def _user_mentioned_currency(raw_request: str, qa_log: list[dict[str, str]]) -> bool:
    combined = " ".join([raw_request, *[item.get("answer", "") for item in qa_log]])
    return bool(_CURRENCY_MENTION_RE.search(combined))


def _unresolved_fields(req: HiringRequest | None) -> list[str]:
    if req is None:
        return ["role/discipline", "location", "seniority", "remote"]
    fields: list[str] = []
    if not req.role or req.role.strip().lower() in _BROAD_ROLES:
        fields.append("role/discipline")
    loc_lower = (req.location or "").strip().lower()
    if not loc_lower or loc_lower in _US_STATES or loc_lower in _COUNTRY_NAMES:
        fields.append("location")
    if req.seniority is None:
        fields.append("seniority")
    if req.remote is None:
        fields.append("remote")
    return fields


def _apply_currency_default(
    req: HiringRequest, raw_request: str, qa_log: list[dict[str, str]]
) -> tuple[HiringRequest, list[str]]:
    """Ensure local currency is set and record an assumption if defaulted or overridden."""
    updated = req.model_copy()
    assumptions: list[str] = []
    cc = (updated.country_code or "us").strip().lower()
    if len(cc) != 2:
        cc = "us"
        updated.country_code = cc
        assumptions.append("Country defaulted to 'us' because no valid country was specified.")

    local_currency, country_label = _COUNTRY_CURRENCY.get(cc, ("USD", cc.upper()))
    requested_currency = (updated.currency or "").strip().upper()
    mentioned = _user_mentioned_currency(raw_request, qa_log)

    if mentioned and requested_currency and requested_currency != local_currency:
        updated.currency = local_currency
        assumptions.append(
            f"Requested currency {requested_currency} was not applied; kept local currency {local_currency} for {country_label} without FX conversion."
        )
    elif not mentioned or not requested_currency:
        updated.currency = local_currency
        assumptions.append(
            f"Currency set to {local_currency}, the local currency for {country_label}."
        )

    return updated, assumptions


def _apply_cap_assumptions(req: HiringRequest) -> tuple[HiringRequest, list[str]]:
    """Deterministically record defaults/broad scope when the 2-round cap is reached."""
    updated = req.model_copy()
    assumptions: list[str] = []

    role = (updated.role or "").strip()
    role_lower = role.lower()
    if not role:
        updated.role = "Software Engineer"
        assumptions.append("Role defaulted to 'Software Engineer' after 2 unclear answers.")
    elif role_lower in _BROAD_ROLES:
        if role_lower == "engineer":
            assumptions.append(
                "Role left broad as 'Engineer' after 2 unclear answers; results will mix software, civil, mechanical and other disciplines."
            )
        else:
            assumptions.append(
                f"Role left broad as '{role}' after 2 unclear answers; results will mix specialties."
            )

    location = (updated.location or "").strip()
    loc_lower = location.lower()
    if not location:
        updated.location = "United States" if updated.country_code == "us" else "India"
        assumptions.append(f"Location defaulted to '{updated.location}' after 2 unclear answers.")
    elif loc_lower in _US_STATES:
        assumptions.append(f"Location taken as the whole state of {location}.")
    elif loc_lower in _COUNTRY_NAMES:
        assumptions.append(f"Location taken as the whole country of {location}.")

    if updated.seniority is None:
        assumptions.append("Seniority not specified; results will include all experience levels.")
    if updated.remote is None:
        assumptions.append("Remote preference not specified; results will include both onsite and remote roles.")

    return updated, assumptions


def _apply_saved_preferences(
    req: HiringRequest,
    saved_prefs: dict[str, Any],
    raw_request: str,
    qa_log: list[dict[str, str]],
) -> tuple[HiringRequest, list[str], list[str], bool]:
    """Apply saved preferences only to fields left empty in req. Returns (req, assumptions, prefs_used, handled_currency)."""
    updated = req.model_copy()
    assumptions: list[str] = []
    prefs_used: list[str] = []
    handled_currency = False

    if updated.seniority is None and saved_prefs.get("seniority"):
        sen = str(saved_prefs["seniority"]).strip()
        updated.seniority = sen
        assumptions.append(f"Using your saved preference: {sen} level.")
        prefs_used.append(f"seniority: {sen} level")

    if updated.remote is None and saved_prefs.get("remote") is not None:
        rem = bool(saved_prefs["remote"])
        updated.remote = rem
        label = "remote roles" if rem else "onsite roles"
        assumptions.append(f"Using your saved preference: {label}.")
        prefs_used.append(f"remote: {label}")

    if not _user_mentioned_currency(raw_request, qa_log) and saved_prefs.get("currency"):
        saved_curr = str(saved_prefs["currency"]).strip().upper()
        cc = (updated.country_code or "us").strip().lower()
        local_curr, _ = _COUNTRY_CURRENCY.get(cc, ("USD", cc.upper()))
        updated.currency = local_curr
        handled_currency = True
        if saved_curr != local_curr:
            assumptions.append(
                f"Your saved currency is {saved_curr}; figures are shown in {local_curr} (local) because no conversion is applied."
            )
            prefs_used.append(f"currency: {saved_curr} (kept local {local_curr})")
        else:
            assumptions.append(f"Using your saved preference: {saved_curr} currency.")
            prefs_used.append(f"currency: {saved_curr}")

    return updated, assumptions, prefs_used, handled_currency


def _extract_explicit_preferences(
    req: HiringRequest, raw_request: str, qa_log: list[dict[str, str]]
) -> dict[str, Any]:
    """Extract only preferences explicitly stated by the user in this request or clarifying answers."""
    updates: dict[str, Any] = {}
    if req.seniority and req.seniority.strip().lower() not in {"", "none", "any", "all"}:
        updates["seniority"] = req.seniority.strip().lower()
    if req.remote is not None:
        updates["remote"] = bool(req.remote)
    if _user_mentioned_currency(raw_request, qa_log) and req.currency and req.currency.strip():
        updates["currency"] = req.currency.strip().upper()
    return updates


def intake_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
    store: Optional[BaseStore] = None,
    llm: Any = None,
) -> dict[str, Any]:
    """Parse the hiring request, evaluate clarity, or apply defaults after 2 rounds."""
    raw_request = state.get("raw_request", "")
    qa_log = state.get("qa_log", [])
    clarification_round = state.get("clarification_round", 0)
    at_cap = clarification_round >= MAX_CLARIFICATION_ROUNDS
    user_id = str(((config or {}).get("configurable") or {}).get("user_id") or "anonymous")
    saved_prefs = load_user_prefs(store, user_id)

    if at_cap:
        extra_instruction = (
            "Clarification limit (2 rounds) reached. You MUST set is_clear=True and questions=[]. "
            "Keep any still-unresolved broad role or location as-is rather than inventing specifics."
        )
    elif clarification_round > 0:
        unresolved = ", ".join(_unresolved_fields(state.get("request"))) or "none"
        extra_instruction = (
            f"Follow-up round {clarification_round}. Unresolved search-relevant fields: {unresolved}. "
            "ONLY ask follow-up questions about fields that are still unresolved and change the search "
            "(role/discipline, location, seniority, remote). Never ask about skills, tools, or degrees."
        )
    else:
        extra_instruction = (
            "Evaluate clarity and return up to 3 targeted questions only if needed. "
            "Only ask about search-relevant fields (role/discipline, location, seniority, remote); "
            "never ask about skills, tools, or degrees."
        )

    result: IntakeResult = invoke_structured(
        INTAKE_PROMPT,
        {
            "raw_request": raw_request,
            "clarification_round": clarification_round,
            "qa_history": _format_qa_history(qa_log),
            "extra_instruction": extra_instruction,
        },
        IntakeResult,
        llm=llm,
    )

    updated_request = result.request
    new_assumptions: list[str] = []

    explicit_prefs = _extract_explicit_preferences(updated_request, raw_request, qa_log)
    if explicit_prefs and store is not None:
        save_user_prefs(store, user_id, explicit_prefs)

    if at_cap:
        updated_request, pref_assumptions, prefs_used, handled_currency = _apply_saved_preferences(
            updated_request, saved_prefs, raw_request, qa_log
        )
        updated_request, cap_assumptions = _apply_cap_assumptions(updated_request)
        new_assumptions.extend(pref_assumptions)
        new_assumptions.extend(cap_assumptions)
        if not handled_currency:
            updated_request, currency_assumptions = _apply_currency_default(
                updated_request, raw_request, qa_log
            )
            new_assumptions.extend(currency_assumptions)
        return {
            "request": updated_request,
            "is_clear": True,
            "pending_questions": [],
            "assumptions": new_assumptions,
            "preferences_used": prefs_used,
        }

    if result.is_clear:
        updated_request, pref_assumptions, prefs_used, handled_currency = _apply_saved_preferences(
            updated_request, saved_prefs, raw_request, qa_log
        )
        new_assumptions.extend(pref_assumptions)
        if not handled_currency:
            updated_request, currency_assumptions = _apply_currency_default(
                updated_request, raw_request, qa_log
            )
            new_assumptions.extend(currency_assumptions)
        return {
            "request": updated_request,
            "is_clear": True,
            "pending_questions": [],
            "assumptions": new_assumptions,
            "preferences_used": prefs_used,
        }

    return {
        "request": updated_request,
        "is_clear": False,
        "pending_questions": result.questions[:3],
    }
