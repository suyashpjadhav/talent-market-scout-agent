import hashlib
import json
import os
import re
import threading
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()
warnings.filterwarnings(
    "ignore",
    message=r".*uses fixed sampling defaults.*",
    category=UserWarning,
)

T = TypeVar("T", bound=BaseModel)

_CACHE_DIR = Path(".cache") / "llm"
_CALL_LOCK = threading.Lock()
_CALL_COUNTS: Counter[str] = Counter()


def reset_call_counts() -> None:
    with _CALL_LOCK:
        _CALL_COUNTS.clear()


def record_llm_call(model_name: str) -> None:
    with _CALL_LOCK:
        _CALL_COUNTS[model_name] += 1


def get_call_counts() -> dict[str, int]:
    with _CALL_LOCK:
        return dict(_CALL_COUNTS)


_TRANSIENT_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "timeout",
    "timed out",
    "500",
    "502",
    "503",
    "504",
    "internal server error",
    "service unavailable",
    "bad gateway",
    "overloaded",
    "connection error",
)


class LLMUnavailableError(RuntimeError):
    """Raised when both primary and fallback LLM calls fail."""


def _is_reasoning_model(model_name: str) -> bool:
    lower = model_name.lower()
    return lower.startswith(("gpt-5", "o1", "o3", "o4"))


def _get_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower() or "openai"
    if provider not in {"openai", "google"}:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. Expected 'openai' or 'google'."
        )
    return provider


def get_model_names() -> tuple[str, str]:
    """Return (primary_model_name, fallback_model_name) for the configured provider."""
    provider = _get_provider()
    if provider == "openai":
        primary = os.getenv("LLM_MODEL", "gpt-5.4-mini").strip() or "gpt-5.4-mini"
        fallback = os.getenv("LLM_FALLBACK_MODEL", "gpt-5.4-nano").strip() or "gpt-5.4-nano"
    else:
        primary = os.getenv("LLM_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"
        fallback = os.getenv("LLM_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    return primary, fallback


def get_llm(cheap: bool = False, for_tools: bool = False) -> Any:
    """Build a chat model client from environment variables."""
    provider = _get_provider()
    primary_name, fallback_name = get_model_names()
    model_name = fallback_name if cheap else primary_name

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Set it in your .env file (see .env.example)."
            )
        kwargs: dict[str, Any] = {
            "model": model_name,
            "api_key": api_key,
            "temperature": 0,
            "timeout": 60.0,
            "max_retries": 0,
        }
        if _is_reasoning_model(model_name):
            kwargs["reasoning_effort"] = "none" if for_tools else "low"
        return ChatOpenAI(**kwargs)

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Set it in your .env file (see .env.example)."
        )
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0,
    )


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "perday",
            "per_day",
            "requests per day",
            "daily quota",
            "generaterequestsperday",
        )
    )


def _extract_retry_delay_seconds(exc: Exception, max_seconds: float = 60.0) -> Optional[float]:
    msg = str(exc)
    for pattern in (
        r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s",
        r"retry_delay\s*\{\s*seconds:\s*(\d+(?:\.\d+)?)",
        r"retrydelay[\"']?\s*:\s*[\"']?(\d+(?:\.\d+)?)s?",
    ):
        m = re.search(pattern, msg, re.IGNORECASE)
        if m:
            try:
                return min(max_seconds, max(0.0, float(m.group(1))))
            except ValueError:
                return None
    return None


def _is_transient_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or 500 <= status < 600):
        return True
    name = type(exc).__name__.lower()
    if any(k in name for k in ("ratelimit", "timeout", "internalserver", "apiconnection", "serviceunavailable")):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def _is_malformed_output_error(exc: Exception) -> bool:
    if isinstance(exc, (ValidationError, OutputParserException, json.JSONDecodeError)):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("validation error", "json", "structured output", "failed to parse"))


def _sanitize_error_reason(exc: Exception) -> str:
    msg = str(exc).strip() or type(exc).__name__
    msg = re.sub(r"sk-[A-Za-z0-9_\-]+", "[REDACTED]", msg)
    msg = re.sub(r"AIza[A-Za-z0-9_\-]+", "[REDACTED]", msg)
    return msg.splitlines()[0][:200]


def _with_structured(model: Any, schema: Type[T]) -> Any:
    if isinstance(model, ChatOpenAI):
        return model.with_structured_output(schema, method="json_schema", strict=True)
    try:
        return model.with_structured_output(schema, method="json_schema")
    except TypeError:
        return model.with_structured_output(schema)


def _cache_enabled() -> bool:
    return os.getenv("LLM_CACHE", "false").strip().lower() in {"1", "true", "yes"}


def _cache_path(model_label: str, schema: Type[T], prompt_text: str) -> Path:
    digest = hashlib.sha256(
        f"{model_label}|{schema.__name__}|{prompt_text}".encode("utf-8")
    ).hexdigest()
    return _CACHE_DIR / f"{digest}.json"


def _invoke_with_retry(
    chain: Any,
    inputs: Any,
    max_attempts: int = 2,
    backoff_seconds: float = 0.5,
    retry_on_malformed: bool = False,
    model_label: Optional[str] = None,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            if model_label:
                record_llm_call(model_label)
            out = chain.invoke(inputs)
            if retry_on_malformed and out is None:
                raise OutputParserException("Structured output returned None")
            return out
        except Exception as exc:
            last_exc = exc
            if _is_daily_quota_error(exc):
                raise
            retryable = _is_transient_error(exc) or (retry_on_malformed and _is_malformed_output_error(exc))
            if not retryable or attempt + 1 >= max_attempts:
                raise
            if _is_transient_error(exc):
                parsed_delay = _extract_retry_delay_seconds(exc, max_seconds=60.0)
                if parsed_delay is not None:
                    time.sleep(parsed_delay)
                else:
                    time.sleep(backoff_seconds * (2 ** attempt))
    assert last_exc is not None
    raise last_exc


def invoke_structured(
    prompt: ChatPromptTemplate,
    inputs: dict[str, Any],
    schema: Type[T],
    llm: Any = None,
    fallback_llm: Any = None,
    cheap: bool = False,
    retry_backoff: float = 0.5,
) -> T:
    """Invoke a structured-output chain with transient retries, fallback model, and optional disk cache."""
    primary_name, fallback_name = get_model_names()
    model_label = fallback_name if cheap else primary_name
    prompt_text = prompt.format_prompt(**inputs).to_string()

    if _cache_enabled() and llm is None:
        cache_file = _cache_path(model_label, schema, prompt_text)
        if cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            return schema.model_validate(data)

    primary_model = llm if llm is not None else get_llm(cheap=cheap)
    primary_chain = prompt | _with_structured(primary_model, schema)

    try:
        result = _invoke_with_retry(
            primary_chain,
            inputs,
            max_attempts=2,
            backoff_seconds=retry_backoff,
            retry_on_malformed=True,
            model_label=model_label,
        )
    except Exception as primary_exc:
        if not (_is_transient_error(primary_exc) or _is_malformed_output_error(primary_exc)):
            raise LLMUnavailableError(
                f"LLM call failed on {model_label}: {_sanitize_error_reason(primary_exc)}"
            ) from primary_exc

        if llm is not None and fallback_llm is None:
            raise LLMUnavailableError(
                f"LLM call failed on {model_label} (no fallback configured): "
                f"{_sanitize_error_reason(primary_exc)}"
            ) from primary_exc

        fb_model = fallback_llm if fallback_llm is not None else get_llm(cheap=True)
        fb_chain = prompt | _with_structured(fb_model, schema)
        try:
            result = _invoke_with_retry(
                fb_chain,
                inputs,
                max_attempts=2,
                backoff_seconds=retry_backoff,
                retry_on_malformed=True,
                model_label=fallback_name,
            )
        except Exception as fb_exc:
            raise LLMUnavailableError(
                f"LLM unavailable (primary={model_label}, fallback={fallback_name}): "
                f"{_sanitize_error_reason(fb_exc)}"
            ) from fb_exc

    if _cache_enabled() and llm is None and isinstance(result, BaseModel):
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = _cache_path(model_label, schema, prompt_text)
        cache_file.write_text(
            json.dumps(result.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return result
