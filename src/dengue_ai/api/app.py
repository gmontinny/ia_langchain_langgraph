"""FastAPI REST API for clinical triage, epidemiological forecasting, and GraphRAG ingestion."""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from dengue_ai import __version__
from dengue_ai.agents.graph import build_dengue_graph
from dengue_ai.config import Settings, get_settings
from dengue_ai.data.knowledge_seed import CLINICAL_ONTOLOGY, load_knowledge_documents
from dengue_ai.domain.schemas import (
    AgentWorkflowResponse,
    EpidemiologicalForecast,
    PatientClinicalInput,
)
from dengue_ai.infrastructure.graph_store import Neo4jGraphRepository
from dengue_ai.infrastructure.llm_factory import build_chat_model
from dengue_ai.infrastructure.vector_store import QdrantVectorRepository
from dengue_ai.logging_config import setup_logging
from dengue_ai.ml.clinical_classifier import ClinicalSeverityClassifier
from dengue_ai.ml.epidemiological_forecaster import EpidemiologicalForecaster

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    """Unified request payload for the LangGraph multi-agent endpoint."""

    query: str = Field(..., min_length=3, description="Pergunta clínica, epidemiológica ou híbrida.")
    patient_data: PatientClinicalInput | None = None
    municipality_geocode: int | None = None
    horizon_weeks: int = Field(default=4, ge=1, le=12)
    thread_id: str | None = Field(default=None, description="ID opcional para memória de sessão.")


class ForecastRequest(BaseModel):
    """Direct municipal forecast payload."""

    municipality_geocode: int = Field(default=3550308, description="Código IBGE de 7 dígitos.")
    horizon_weeks: int = Field(default=4, ge=1, le=12)


class ServiceContainer:
    """Lazy dependency container so tests and Docker startup remain fast and isolated."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.vector_repo = QdrantVectorRepository(settings=settings)
        self.graph_repo = Neo4jGraphRepository(settings=settings)
        self.classifier = ClinicalSeverityClassifier(settings=settings)
        self.forecaster = EpidemiologicalForecaster(settings=settings)
        self._graph = None

    def get_graph(self):
        if self._graph is None:
            llm = None
            try:
                llm = build_chat_model(settings=self.settings)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM não inicializado (%s); grafo rodará em modo determinístico.", exc)
            self._graph = build_dengue_graph(
                llm=llm,
                vector_repo=self.vector_repo,
                graph_repo=self.graph_repo,
                classifier=self.classifier,
                forecaster=self.forecaster,
                settings=self.settings,
            )
        return self._graph


@lru_cache(maxsize=1)
def get_container() -> ServiceContainer:
    settings = get_settings()
    setup_logging(settings.log_level)
    return ServiceContainer(settings=settings)


def create_app(container: ServiceContainer | None = None) -> FastAPI:
    """Application factory enabling easy dependency override during tests."""
    application = FastAPI(
        title="Dengue AI — LangChain & LangGraph API",
        version=__version__,
        description=(
            "Orquestração multiagente para triagem clínica (Grupos A–D), "
            "previsão epidemiológica (InfoDengue + XGBoost GPU) e RAG/GraphRAG (Qdrant + Neo4j)."
        ),
    )

    def _svc() -> ServiceContainer:
        return container or get_container()

    @application.get("/health")
    def health() -> dict[str, Any]:
        svc = _svc()
        device = svc.settings.resolve_torch_device()
        return {
            "status": "ok",
            "version": __version__,
            "llm_provider": svc.settings.vlm_provider,
            "ollama_text_model": svc.settings.effective_ollama_text_model,
            "compute_device": device,
            "qdrant_healthy": svc.vector_repo.health_check(),
            "neo4j_healthy": svc.graph_repo.health_check(),
        }

    @application.post("/ingest")
    def ingest_knowledge() -> dict[str, Any]:
        """Ingest clinical protocol docs into Qdrant (GPU embeddings) and ontology into Neo4j."""
        svc = _svc()
        docs = load_knowledge_documents(svc.settings.knowledge_base_dir)
        qdrant_count = svc.vector_repo.upsert_documents(docs)
        neo4j_counts = svc.graph_repo.seed_clinical_ontology(CLINICAL_ONTOLOGY)
        return {
            "qdrant_chunks_upserted": qdrant_count,
            "neo4j_ontology_counts": neo4j_counts,
        }

    @application.post("/train")
    def train_clinical_model() -> dict[str, Any]:
        """Train and persist the GPU-accelerated clinical severity classifier (SINAN schema)."""
        svc = _svc()
        return svc.classifier.train()

    @application.post("/forecast", response_model=EpidemiologicalForecast)
    def forecast(req: ForecastRequest) -> EpidemiologicalForecast:
        """Run multi-week municipal dengue forecast using InfoDengue + XGBoost."""
        svc = _svc()
        return svc.forecaster.forecast_municipality(
            geocode=req.municipality_geocode,
            horizon_weeks=req.horizon_weeks,
        )

    @application.post("/ask", response_model=AgentWorkflowResponse)
    def ask(req: AskRequest) -> AgentWorkflowResponse:
        """Execute the full LangGraph workflow (router -> RAG/GraphRAG -> ML/Guardrail -> synthesis)."""
        svc = _svc()
        graph = svc.get_graph()
        thread_id = req.thread_id or str(uuid.uuid4())
        result = graph.invoke(
            {
                "query": req.query,
                "patient_data": req.patient_data,
                "municipality_geocode": req.municipality_geocode,
                "horizon_weeks": req.horizon_weeks,
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        final_resp = result.get("final_response")
        if not isinstance(final_resp, AgentWorkflowResponse):
            raise HTTPException(status_code=500, detail="Falha ao sintetizar resposta do grafo.")
        return final_resp

    return application


app = create_app()
