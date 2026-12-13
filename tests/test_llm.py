import sys

import pytest
from langchain_core.runnables import RunnableLambda

import run as run_cli
from agent import llm as llm_module
from agent.llm import LLMUnavailableError, invoke_structured
from agent.prompts import INTAKE_PROMPT
from agent.schemas import HiringRequest, IntakeResult


class FakeModel:
    def __init__(self, fn):
        self._fn = fn

    def with_structured_output(self, _schema, **_kwargs):
        return RunnableLambda(self._fn)


def _sample_inputs():
    return {
        "raw_request": "Data Analyst, Bangalore",
        "clarification_round": 0,
        "qa_history": "None",
        "extra_instruction": "Evaluate clarity.",
    }


def test_rate_limit_falls_back_to_fallback_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "gpt-5.4-nano")
    monkeypatch.setenv("LLM_CACHE", "false")

    primary_calls = {"n": 0}
    fallback_calls = {"n": 0}

    def primary_fn(_prompt):
        primary_calls["n"] += 1
        raise RuntimeError("429 Rate limit reached")

    def fallback_fn(_prompt):
        fallback_calls["n"] += 1
        return IntakeResult(
            request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            is_clear=True,
            questions=[],
        )

    result = invoke_structured(
        INTAKE_PROMPT,
        _sample_inputs(),
        IntakeResult,
        llm=FakeModel(primary_fn),
        fallback_llm=FakeModel(fallback_fn),
        retry_backoff=0.0,
    )

    assert primary_calls["n"] == 2
    assert fallback_calls["n"] == 1
    assert result.request.role == "Data Analyst"


def test_both_models_fail_raises_llm_unavailable_without_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "gpt-5.4-nano")
    monkeypatch.setenv("LLM_CACHE", "false")

    def always_fail(_prompt):
        raise RuntimeError("503 Service Unavailable with sk-secret123456")

    with pytest.raises(LLMUnavailableError) as exc_info:
        invoke_structured(
            INTAKE_PROMPT,
            _sample_inputs(),
            IntakeResult,
            llm=FakeModel(always_fail),
            fallback_llm=FakeModel(always_fail),
            retry_backoff=0.0,
        )

    msg = str(exc_info.value)
    assert "gpt-5.4-mini" in msg
    assert "gpt-5.4-nano" in msg
    assert "sk-secret123456" not in msg


def test_run_py_catches_llm_unavailable_clean_exit(monkeypatch, capsys):
    class FailingGraph:
        def invoke(self, _payload, config=None):
            raise LLMUnavailableError("LLM unavailable (primary=gpt-5.4-mini, fallback=gpt-5.4-nano): 429 rate limit")

    monkeypatch.setattr(run_cli, "build_graph", lambda: FailingGraph())
    monkeypatch.setattr(sys, "argv", ["run.py", "Data Analyst, Bangalore"])

    code = run_cli.main()
    captured = capsys.readouterr()

    assert code == 1
    assert "gpt-5.4-mini" in captured.err
    assert "Traceback" not in captured.err


def test_llm_disk_cache_hits_on_second_call(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "gpt-5.4-nano")
    monkeypatch.setenv("LLM_CACHE", "true")
    monkeypatch.setattr(llm_module, "_CACHE_DIR", tmp_path)

    calls = {"n": 0}

    def ok_fn(_prompt):
        calls["n"] += 1
        return IntakeResult(
            request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            is_clear=True,
            questions=[],
        )

    monkeypatch.setattr(llm_module, "get_llm", lambda cheap=False: FakeModel(ok_fn))

    r1 = invoke_structured(INTAKE_PROMPT, _sample_inputs(), IntakeResult, retry_backoff=0.0)
    r2 = invoke_structured(INTAKE_PROMPT, _sample_inputs(), IntakeResult, retry_backoff=0.0)

    assert calls["n"] == 1
    assert r1.request.role == r2.request.role == "Data Analyst"
