from typing import Any, Optional

from langgraph.store.base import BaseStore

PREF_KEYS = ("currency", "seniority", "remote")
_PREF_ITEM_KEY = "preferences"


def _prefs_namespace(user_id: str) -> tuple[str, str]:
    uid = (user_id or "anonymous").strip() or "anonymous"
    return ("prefs", uid)


def load_user_prefs(store: Optional[BaseStore], user_id: str) -> dict[str, Any]:
    """Load saved user preferences (currency, seniority, remote) from the LangGraph store."""
    if store is None:
        return {}
    item = store.get(_prefs_namespace(user_id), _PREF_ITEM_KEY)
    if item is None or not isinstance(item.value, dict):
        return {}
    return {k: v for k, v in item.value.items() if k in PREF_KEYS and v is not None}


def save_user_prefs(
    store: Optional[BaseStore], user_id: str, updates: dict[str, Any]
) -> dict[str, Any]:
    """Merge and persist explicit user preferences into the LangGraph store."""
    if store is None:
        return {}
    clean_updates = {k: v for k, v in updates.items() if k in PREF_KEYS and v is not None}
    if not clean_updates:
        return load_user_prefs(store, user_id)
    existing = load_user_prefs(store, user_id)
    merged = {**existing, **clean_updates}
    store.put(_prefs_namespace(user_id), _PREF_ITEM_KEY, merged)
    return merged


def clear_user_prefs(store: Optional[BaseStore], user_id: str) -> None:
    """Delete saved preferences for user_id from the LangGraph store."""
    if store is None:
        return
    store.delete(_prefs_namespace(user_id), _PREF_ITEM_KEY)
