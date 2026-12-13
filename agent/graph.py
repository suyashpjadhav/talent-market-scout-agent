import inspect
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agent import schemas as agent_schemas
from agent.nodes.analyse import analyse_node
from agent.nodes.broaden import broaden_node
from agent.nodes.clarify import clarify_node
from agent.nodes.fetch_postings import MIN_POSTINGS, fetch_postings_node
from agent.nodes.intake import MAX_CLARIFICATION_ROUNDS, intake_node
from agent.nodes.plan_search import plan_search_node
from agent.state import AgentState

_ALLOWED_SCHEMA_MODELS = [
    cls
    for _, cls in inspect.getmembers(agent_schemas, inspect.isclass)
    if issubclass(cls, BaseModel) and cls.__module__ == agent_schemas.__name__
]


def _default_checkpointer() -> MemorySaver:
    serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_SCHEMA_MODELS)
    return MemorySaver(serde=serde)


def route_after_intake(state: AgentState) -> Literal["clarify", "plan_search"]:
    """Route to clarify if the request is ambiguous and under the 2-round cap."""
    if state.get("is_clear", False):
        return "plan_search"
    if state.get("clarification_round", 0) >= MAX_CLARIFICATION_ROUNDS:
        return "plan_search"
    return "clarify"


def route_after_fetch(state: AgentState) -> Literal["broaden", "analyse"]:
    """Broaden the search if fewer than MIN_POSTINGS were found and retries remain."""
    postings = state.get("postings", [])
    attempts = state.get("fetch_attempts", 0)
    if len(postings) < MIN_POSTINGS and attempts < 3:
        return "broaden"
    return "analyse"


def build_graph(llm: Any = None, checkpointer: Any = None, jsearch_client: Any = None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", lambda state: intake_node(state, llm=llm))
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", lambda state: plan_search_node(state, llm=llm))
    builder.add_node(
        "fetch_postings",
        lambda state: fetch_postings_node(state, llm=llm, jsearch_client=jsearch_client),
    )
    builder.add_node("broaden", broaden_node)
    builder.add_node("analyse", analyse_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "intake")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden": "broaden", "analyse": "analyse"},
    )
    builder.add_edge("broaden", "fetch_postings")
    builder.add_edge("analyse", END)

    return builder.compile(checkpointer=checkpointer or _default_checkpointer())
