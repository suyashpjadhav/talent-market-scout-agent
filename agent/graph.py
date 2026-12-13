import inspect
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send
from pydantic import BaseModel

from agent import schemas as agent_schemas
from agent.nodes.analyse import analyse_node
from agent.nodes.approve_plan import approve_plan_node
from agent.nodes.broaden import broaden_node
from agent.nodes.clarify import clarify_node
from agent.nodes.extract_skills import SKILL_BATCH_SIZE, extract_skills_node
from agent.nodes.fetch_postings import MIN_POSTINGS, fetch_postings_node
from agent.nodes.intake import MAX_CLARIFICATION_ROUNDS, intake_node
from agent.nodes.plan_search import plan_search_node
from agent.nodes.write_brief import write_brief_node
from agent.state import AgentState

_ALLOWED_SCHEMA_MODELS = [
    cls
    for _, cls in inspect.getmembers(agent_schemas, inspect.isclass)
    if issubclass(cls, BaseModel) and cls.__module__ == agent_schemas.__name__
]


def _default_checkpointer() -> MemorySaver:
    serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_SCHEMA_MODELS)
    return MemorySaver(serde=serde)


# InMemoryStore resets when the process restarts; a persistent store (Postgres/SQLite) is the production fix.
DEFAULT_STORE = InMemoryStore()


def route_after_intake(state: AgentState) -> Literal["clarify", "plan_search"]:
    """Route to clarify if the request is ambiguous and under the 2-round cap."""
    if state.get("is_clear", False):
        return "plan_search"
    if state.get("clarification_round", 0) >= MAX_CLARIFICATION_ROUNDS:
        return "plan_search"
    return "clarify"


def route_after_plan_search(
    state: AgentState, config: RunnableConfig
) -> Literal["approve_plan", "fetch_postings"]:
    """Route to approve_plan when require_plan_approval is enabled in config."""
    configurable = (config or {}).get("configurable", {})
    if configurable.get("require_plan_approval", False):
        return "approve_plan"
    return "fetch_postings"


def route_after_fetch(state: AgentState) -> Literal["broaden", "fan_out_skills"]:
    """Broaden the search if fewer than MIN_POSTINGS were found and retries remain."""
    postings = state.get("postings", [])
    attempts = state.get("fetch_attempts", 0)
    if len(postings) < MIN_POSTINGS and attempts < 3:
        return "broaden"
    return "fan_out_skills"


def route_skill_batches(state: AgentState) -> list[Send] | Literal["analyse"]:
    """Fan out skill extraction in batches of SKILL_BATCH_SIZE using LangGraph Send."""
    postings = state.get("postings", [])
    if not postings:
        return "analyse"
    return [
        Send("extract_skills", {"batch": postings[i : i + SKILL_BATCH_SIZE]})
        for i in range(0, len(postings), SKILL_BATCH_SIZE)
    ]


def build_graph(
    llm: Any = None,
    checkpointer: Any = None,
    jsearch_client: Any = None,
    store: BaseStore | None = None,
):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    def _intake_node(
        state: AgentState,
        config: RunnableConfig,
        store: BaseStore | None = None,
    ) -> dict[str, Any]:
        return intake_node(state, config=config, store=store, llm=llm)

    builder.add_node("intake", _intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", lambda state: plan_search_node(state, llm=llm))
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node(
        "fetch_postings",
        lambda state: fetch_postings_node(state, llm=llm, jsearch_client=jsearch_client),
    )
    builder.add_node("broaden", broaden_node)
    builder.add_node("fan_out_skills", lambda _state: {})
    builder.add_node("extract_skills", lambda state: extract_skills_node(state, llm=llm))
    builder.add_node("analyse", analyse_node)
    builder.add_node("write_brief", lambda state: write_brief_node(state, llm=llm))

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "intake")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan_search,
        {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"},
    )
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden": "broaden", "fan_out_skills": "fan_out_skills"},
    )
    builder.add_edge("broaden", "fetch_postings")
    builder.add_conditional_edges(
        "fan_out_skills",
        route_skill_batches,
        ["extract_skills", "analyse"],
    )
    builder.add_edge("extract_skills", "analyse")
    builder.add_edge("analyse", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(
        checkpointer=checkpointer or _default_checkpointer(),
        store=store if store is not None else DEFAULT_STORE,
    )
