"""Typed LangGraph state definition for the multi-agent Dengue workflow."""

from __future__ import annotations

from typing import Any, TypedDict

from dengue_ai.domain.schemas import (
    AgentWorkflowResponse,
    ClinicalMLPrediction,
    ClinicalRiskAssessment,
    EpidemiologicalForecast,
    IntentType,
    PatientClinicalInput,
)


class DengueAgentState(TypedDict, total=False):
    """Shared graph state flowing across router, retrieval, ML, guardrail, and synthesis nodes."""

    query: str
    intent: IntentType
    patient_data: PatientClinicalInput | None
    municipality_geocode: int | None
    municipality_name: str | None
    municipality_uf: str | None
    horizon_weeks: int

    # Retrieved context (Hybrid RAG + GraphRAG)
    rag_chunks: list[dict[str, Any]]
    graph_insights: list[str]

    # Model & clinical outputs
    clinical_ml_prediction: ClinicalMLPrediction | None
    clinical_assessment: ClinicalRiskAssessment | None
    epidemiological_forecast: EpidemiologicalForecast | None

    # Cyclic guardrail state
    validation_errors: list[str]
    retry_count: int

    # Final consolidated output
    final_response: AgentWorkflowResponse | None
