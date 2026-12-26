"""LangGraph StateGraph compilation with conditional routing and clinical guardrail loop."""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from dengue_ai.agents.nodes import DengueWorkflowNodes
from dengue_ai.agents.state import DengueAgentState
from dengue_ai.config import Settings, get_settings
from dengue_ai.data.ibge_client import IBGELocalitiesClient
from dengue_ai.domain.schemas import IntentType
from dengue_ai.infrastructure.graph_store import Neo4jGraphRepository
from dengue_ai.infrastructure.vector_store import QdrantVectorRepository
from dengue_ai.ml.clinical_classifier import ClinicalSeverityClassifier
from dengue_ai.ml.epidemiological_forecaster import EpidemiologicalForecaster


def _route_after_retrieval(
    state: DengueAgentState,
) -> Literal["clinical_triage", "epidemiological_forecast", "synthesis"]:
    intent = state.get("intent", IntentType.KNOWLEDGE)
    if intent in {IntentType.CLINICAL, IntentType.HYBRID} and state.get("patient_data") is not None:
        return "clinical_triage"
    if intent in {IntentType.EPIDEMIOLOGICAL, IntentType.HYBRID}:
        return "epidemiological_forecast"
    return "synthesis"


def _route_after_guardrail(
    state: DengueAgentState,
) -> Literal["clinical_triage", "epidemiological_forecast", "synthesis"]:
    if state.get("validation_errors"):
        return "clinical_triage"
    if state.get("intent") == IntentType.HYBRID:
        return "epidemiological_forecast"
    return "synthesis"


def build_dengue_graph(
    llm: BaseChatModel | None = None,
    vector_repo: QdrantVectorRepository | None = None,
    graph_repo: Neo4jGraphRepository | None = None,
    classifier: ClinicalSeverityClassifier | None = None,
    forecaster: EpidemiologicalForecaster | None = None,
    ibge_client: IBGELocalitiesClient | None = None,
    settings: Settings | None = None,
    use_checkpointer: bool = True,
):
    """Build and compile the multi-node LangGraph workflow."""
    cfg = settings or get_settings()
    nodes = DengueWorkflowNodes(
        llm=llm,
        vector_repo=vector_repo,
        graph_repo=graph_repo,
        classifier=classifier,
        forecaster=forecaster,
        ibge_client=ibge_client,
        settings=cfg,
    )

    builder = StateGraph(DengueAgentState)
    builder.add_node("router", nodes.router_node)
    builder.add_node("retrieval", nodes.retrieval_node)
    builder.add_node("clinical_triage", nodes.clinical_triage_node)
    builder.add_node("protocol_guardrail", nodes.protocol_guardrail_node)
    builder.add_node("epidemiological_forecast", nodes.epidemiological_forecast_node)
    builder.add_node("synthesis", nodes.synthesis_node)

    builder.add_edge(START, "router")
    builder.add_edge("router", "retrieval")
    builder.add_conditional_edges(
        "retrieval",
        _route_after_retrieval,
        {
            "clinical_triage": "clinical_triage",
            "epidemiological_forecast": "epidemiological_forecast",
            "synthesis": "synthesis",
        },
    )
    builder.add_edge("clinical_triage", "protocol_guardrail")
    builder.add_conditional_edges(
        "protocol_guardrail",
        _route_after_guardrail,
        {
            "clinical_triage": "clinical_triage",
            "epidemiological_forecast": "epidemiological_forecast",
            "synthesis": "synthesis",
        },
    )
    builder.add_edge("epidemiological_forecast", "synthesis")
    builder.add_edge("synthesis", END)

    checkpointer = MemorySaver() if use_checkpointer else None
    return builder.compile(checkpointer=checkpointer)
