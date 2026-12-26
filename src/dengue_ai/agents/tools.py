"""Reusable LangChain @tool wrappers for RAG, GraphRAG, clinical ML, and forecasting."""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from dengue_ai.domain.schemas import PatientClinicalInput
from dengue_ai.infrastructure.graph_store import Neo4jGraphRepository
from dengue_ai.infrastructure.vector_store import QdrantVectorRepository
from dengue_ai.ml.clinical_classifier import ClinicalSeverityClassifier
from dengue_ai.ml.epidemiological_forecaster import EpidemiologicalForecaster


def create_dengue_tools(
    vector_repo: QdrantVectorRepository,
    graph_repo: Neo4jGraphRepository,
    classifier: ClinicalSeverityClassifier,
    forecaster: EpidemiologicalForecaster,
) -> list[BaseTool]:
    """Bind project repositories and ML models into LangChain tools via closure injection."""

    @tool
    def search_dengue_protocol(query: str, top_k: int = 4) -> str:
        """Busca trechos do protocolo clínico do Ministério da Saúde e dicionário SINAN no Qdrant."""
        docs = vector_repo.search(query=query, top_k=top_k)
        if not docs:
            return "Nenhum trecho encontrado na base vetorial."
        return "\n\n".join(
            f"[{d.metadata.get('source', 'doc')} | score={d.metadata.get('score', 0)}] {d.page_content}"
            for d in docs
        )

    @tool
    def query_dengue_knowledge_graph(
        sinan_columns: list[str],
        serotype: str = "DESCONHECIDO",
        geocode: int | None = None,
    ) -> str:
        """Consulta relações clínicas e epidemiológicas (sintomas, grupos, sorotipos) no Neo4j."""
        insights = graph_repo.query_clinical_context(
            sinan_columns=sinan_columns,
            serotype=serotype,
            geocode=geocode,
        )
        return "\n".join(f"- {item}" for item in insights) if insights else "Sem registros no grafo."

    @tool
    def predict_clinical_severity(patient_json: str) -> str:
        """Executa o classificador XGBoost (GPU/CUDA) para estimar risco de gravidade (SINAN)."""
        patient = PatientClinicalInput.model_validate_json(patient_json)
        prediction = classifier.predict(patient)
        return prediction.model_dump_json(indent=2)

    @tool
    def forecast_municipality_dengue(geocode: int, horizon_weeks: int = 4) -> str:
        """Prevê casos semanais de dengue e nível de alerta para um município (código IBGE)."""
        forecast = forecaster.forecast_municipality(geocode=geocode, horizon_weeks=horizon_weeks)
        return forecast.model_dump_json(indent=2)

    return [
        search_dengue_protocol,
        query_dengue_knowledge_graph,
        predict_clinical_severity,
        forecast_municipality_dengue,
    ]
