"""API REST FastAPI com documentação OpenAPI/Swagger completa em Português do Brasil."""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from dengue_ai import __version__
from dengue_ai.agents.graph import build_dengue_graph
from dengue_ai.config import Settings, get_settings
from dengue_ai.data.ibge_client import IBGELocalitiesClient
from dengue_ai.data.knowledge_seed import CLINICAL_ONTOLOGY, load_knowledge_documents
from dengue_ai.domain.schemas import (
    AgentWorkflowResponse,
    EpidemiologicalForecast,
    MunicipalityInfo,
    PatientClinicalInput,
    UFInfo,
)
from dengue_ai.infrastructure.graph_store import Neo4jGraphRepository
from dengue_ai.infrastructure.llm_factory import build_chat_model
from dengue_ai.infrastructure.vector_store import QdrantVectorRepository
from dengue_ai.logging_config import setup_logging
from dengue_ai.ml.clinical_classifier import ClinicalSeverityClassifier
from dengue_ai.ml.epidemiological_forecaster import EpidemiologicalForecaster

logger = logging.getLogger(__name__)

API_DESCRIPTION_PT_BR = """
API multiagente construída com **LangChain**, **LangGraph**, **Qdrant**, **Neo4j** e **XGBoost (CUDA)** para apoio à vigilância epidemiológica e classificação clínica de **Dengue e suas variantes (DENV-1 a DENV-4)**.

### Principais capacidades
* **Localidades IBGE (UFs e Municípios):** endpoints `/ufs` e `/municipios` para consultar qualquer uma das **27 UFs** e **5.570 cidades brasileiras** — você pode enviar **`municipality_name` + `uf`** (ou citar a cidade na pergunta) sem precisar decorar códigos IBGE.
* **Triagem Clínica (Grupos A, B, C e D):** combina classificador **XGBoost em GPU** (esquema oficial SINAN) + **RAG** (protocolo do Ministério da Saúde — 6ª ed., 2024) + **GraphRAG (Neo4j)** + **guardrail clínico cíclico** que impede subestadiamento inseguro.
* **Previsão Epidemiológica Municipal:** consulta séries históricas e variáveis climáticas da **API InfoDengue (Fiocruz/FGV)** e projeta casos e alertas para as próximas semanas.
* **Orquestração LangGraph:** roteia automaticamente entre fluxos clínicos, epidemiológicos, híbridos ou consulta pura de protocolos.

> **Aviso:** Protótipo educacional baseado em dados públicos (SINAN/InfoDengue/IBGE) e no Manual do Ministério da Saúde (6ª ed.). **Não substitui avaliação médica presencial.**
"""

OPENAPI_TAGS = [
    {
        "name": "Monitoramento e Infraestrutura",
        "description": "Verificação de saúde da API, aceleração por GPU NVIDIA (CUDA), provedor LLM ativo e conectividade com Qdrant e Neo4j.",
    },
    {
        "name": "Localidades (UFs e Municípios IBGE)",
        "description": "Consulta de estados (UFs) e municípios brasileiros com códigos IBGE de 7 dígitos (API oficial do IBGE com cache local).",
    },
    {
        "name": "Base de Conhecimento e Treinamento",
        "description": "Ingestão idempotente dos protocolos clínicos no Qdrant (vetores) e Neo4j (grafo), além do treinamento do classificador clínico em GPU.",
    },
    {
        "name": "Previsão Epidemiológica",
        "description": "Projeção semanal de casos de dengue e nível de alerta municipal integrando a API InfoDengue (Fiocruz/FGV) e XGBoost.",
    },
    {
        "name": "Orquestração Multiagente (LangGraph)",
        "description": "Execução do grafo completo LangGraph com roteamento inteligente, Hybrid RAG + GraphRAG, ML clínico, guardrail determinístico e previsão epidemiológica.",
    },
]


class HealthResponse(BaseModel):
    """Status operacional da aplicação e de suas dependências."""

    model_config = ConfigDict(title="Status de Saúde do Sistema")

    status: str = Field(description="Status geral da API ('ok' quando operacional).")
    version: str = Field(description="Versão atual da aplicação.")
    llm_provider: str = Field(description="Provedor de LLM configurado no .env (llama, openai ou gemini).")
    ollama_text_model: str = Field(description="Modelo textual efetivo usado no Ollama para raciocínio/JSON.")
    compute_device: str = Field(
        description="Dispositivo de computação detectado para PyTorch/XGBoost (cuda ou cpu)."
    )
    qdrant_healthy: bool = Field(description="Indica se o banco vetorial Qdrant está acessível.")
    neo4j_healthy: bool = Field(description="Indica se o banco de grafos Neo4j está acessível.")


class IngestResponse(BaseModel):
    """Resumo da ingestão na base vetorial (Qdrant) e no grafo de conhecimento (Neo4j)."""

    model_config = ConfigDict(title="Resultado da Ingestão RAG e GraphRAG")

    qdrant_chunks_upserted: int = Field(
        description="Quantidade de trechos (chunks) indexados/atualizados no Qdrant."
    )
    neo4j_ontology_counts: dict[str, int] = Field(
        description="Contagem de nós criados/atualizados no Neo4j (grupos clínicos, sorotipos, sintomas e comorbidades)."
    )


class TrainResponse(BaseModel):
    """Resumo do treinamento e métricas do classificador clínico XGBoost."""

    model_config = ConfigDict(title="Resultado do Treinamento Clínico")

    model_path: str = Field(description="Caminho do artefato do modelo salvo em disco.")
    source: str = Field(description="Origem do dataset SINAN utilizado no treinamento.")
    device_used: str = Field(description="Dispositivo efetivamente usado no treino (cuda ou cpu).")
    metrics: dict[str, float] = Field(
        description="Métricas de validação estratificada (f1_macro e roc_auc_ovr)."
    )


class AskRequest(BaseModel):
    """Requisição unificada para o fluxo multiagente do LangGraph."""

    model_config = ConfigDict(title="Requisição ao Grafo Multiagente")

    query: str = Field(
        ...,
        min_length=3,
        description="Pergunta em linguagem natural (clínica, epidemiológica, híbrida ou sobre protocolos/sorotipos).",
    )
    patient_data: PatientClinicalInput | None = Field(
        default=None,
        description="Dados clínicos estruturados do paciente no esquema SINAN (opcional).",
    )
    municipality_name: str | None = Field(
        default=None,
        description="Nome do município (ex.: 'Belo Horizonte', 'Campinas/SP'). Alternativa amigável ao código IBGE.",
    )
    uf: str | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="Sigla opcional da UF com 2 letras para desambiguar cidades homônimas (ex.: 'MG', 'SP').",
    )
    municipality_geocode: int | None = Field(
        default=None,
        description="Código IBGE de 7 dígitos do município (opcional; se omitido, resolve via municipality_name ou query).",
    )
    horizon_weeks: int = Field(
        default=4,
        ge=1,
        le=12,
        description="Horizonte de previsão epidemiológica em semanas futuras (1 a 12).",
    )
    thread_id: str | None = Field(
        default=None,
        description="Identificador opcional da sessão para memória de curto prazo no LangGraph (MemorySaver).",
    )


class ForecastRequest(BaseModel):
    """Parâmetros para previsão epidemiológica municipal direta (aceita nome+UF ou código IBGE)."""

    model_config = ConfigDict(title="Requisição de Previsão Epidemiológica")

    municipality_name: str | None = Field(
        default=None,
        description="Nome do município brasileiro (ex.: 'Belo Horizonte', 'Campinas/SP'). Não exige código IBGE.",
    )
    uf: str | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="Sigla da UF com 2 letras (ex.: 'MG', 'SP') para desambiguar municípios com mesmo nome.",
    )
    municipality_geocode: int | None = Field(
        default=None,
        description="Código IBGE de 7 dígitos (opcional; se omitido e sem municipality_name, usa o padrão do .env).",
    )
    horizon_weeks: int = Field(
        default=4,
        ge=1,
        le=12,
        description="Número de semanas epidemiológicas futuras a projetar (1 a 12).",
    )


FORECAST_OPENAPI_EXAMPLES: dict[str, Any] = {
    "por_nome_e_uf_bh": {
        "summary": "Por Nome + UF: Belo Horizonte/MG (Recomendado)",
        "description": "Resolve automaticamente o código IBGE (3106200) a partir do nome da cidade e UF.",
        "value": {"municipality_name": "Belo Horizonte", "uf": "MG", "horizon_weeks": 4},
    },
    "por_nome_campinas": {
        "summary": "Por Nome/UF: Campinas/SP (6 semanas)",
        "description": "Aceita o formato 'Cidade/UF' diretamente em municipality_name.",
        "value": {"municipality_name": "Campinas/SP", "horizon_weeks": 6},
    },
    "por_geocode_sp": {
        "summary": "Por Código IBGE: São Paulo/SP (3550308)",
        "description": "Também aceita o código IBGE de 7 dígitos diretamente (obtido via GET /municipios).",
        "value": {"municipality_geocode": 3550308, "horizon_weeks": 4},
    },
}

ASK_OPENAPI_EXAMPLES: dict[str, Any] = {
    "hibrido_grupo_c_por_nome": {
        "summary": "Híbrido: Paciente Grupo C + Belo Horizonte/MG (por nome)",
        "description": "Não precisa informar código IBGE: usa municipality_name + uf para triagem ML, guardrail e previsão.",
        "value": {
            "query": "Avalie o risco clínico deste paciente com sinais de alarme e a tendência de dengue em Belo Horizonte.",
            "municipality_name": "Belo Horizonte",
            "uf": "MG",
            "horizon_weeks": 4,
            "thread_id": "atendimento-bh-001",
            "patient_data": {
                "age_years": 54,
                "sex": "M",
                "days_of_symptoms": 4,
                "fever": True,
                "alarm_abdominal_pain": True,
                "alarm_persistent_vomiting": True,
                "suspected_serotype": "DENV-2",
            },
        },
    },
    "emergencia_grupo_d": {
        "summary": "Clínico: Emergência Dengue Grave (Grupo D)",
        "description": "Testa a classificação de urgência máxima e o guardrail determinístico para choque.",
        "value": {
            "query": "Classifique este paciente com sinais de choque e indique a conduta imediata.",
            "patient_data": {
                "age_years": 71,
                "sex": "M",
                "days_of_symptoms": 5,
                "fever": True,
                "hypertension": True,
                "alarm_abdominal_pain": True,
                "severe_shock": True,
                "suspected_serotype": "DENV-2",
            },
        },
    },
    "previsao_texto_livre": {
        "summary": "Epidemiológico: Cidade detectada direto no texto",
        "description": "Mesmo sem municipality_name nem geocode, o roteador identifica 'Rio de Janeiro' na pergunta.",
        "value": {
            "query": "Qual a previsão de casos e o nível de alerta de dengue para o Rio de Janeiro nas próximas semanas?",
            "horizon_weeks": 4,
        },
    },
    "consulta_protocolo": {
        "summary": "RAG: Dúvida sobre Protocolo e Sorotipos",
        "description": "Consulta a base vetorial Qdrant e o grafo Neo4j sem acionar modelos preditivos.",
        "value": {
            "query": "Quais são os critérios que diferenciam o Grupo B do Grupo C e qual o impacto da reemergência do DENV-3?"
        },
    },
}


class ServiceContainer:
    """Contêiner de dependências com inicialização preguiçosa para facilitar testes e Docker."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ibge_client = IBGELocalitiesClient(cache_dir=settings.raw_data_dir)
        self.vector_repo = QdrantVectorRepository(settings=settings)
        self.graph_repo = Neo4jGraphRepository(settings=settings)
        self.classifier = ClinicalSeverityClassifier(settings=settings)
        self.forecaster = EpidemiologicalForecaster(settings=settings, ibge_client=self.ibge_client)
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
                ibge_client=self.ibge_client,
                settings=self.settings,
            )
        return self._graph


@lru_cache(maxsize=1)
def get_container() -> ServiceContainer:
    settings = get_settings()
    setup_logging(settings.log_level)
    return ServiceContainer(settings=settings)


def create_app(container: ServiceContainer | None = None) -> FastAPI:
    """Fábrica da aplicação FastAPI com Swagger/OpenAPI completo em Português do Brasil."""
    application = FastAPI(
        title="Dengue AI — API Multiagente (LangChain & LangGraph)",
        version=__version__,
        summary="Triagem clínica (Grupos A–D), previsão epidemiológica (InfoDengue), localidades IBGE e RAG/GraphRAG em GPU.",
        description=API_DESCRIPTION_PT_BR,
        openapi_tags=OPENAPI_TAGS,
        swagger_ui_parameters={
            "docExpansion": "list",
            "defaultModelsExpandDepth": 2,
            "displayRequestDuration": True,
            "tryItOutEnabled": True,
        },
        contact={
            "name": "Equipe Dengue AI — Projeto LangChain & LangGraph",
        },
        license_info={
            "name": "Uso Educacional / Pesquisa",
        },
    )

    def _svc() -> ServiceContainer:
        return container or get_container()

    @application.get(
        "/health",
        tags=["Monitoramento e Infraestrutura"],
        summary="Verificar saúde da API, GPU e bancos de dados",
        description=(
            "Retorna o status operacional do serviço, o provedor de LLM ativo, o dispositivo de "
            "computação detectado (`cuda` na GPU NVIDIA ou `cpu`) e a conectividade em tempo real "
            "com **Qdrant** e **Neo4j**."
        ),
        response_model=HealthResponse,
        response_description="Diagnóstico completo de saúde da infraestrutura.",
    )
    def health() -> HealthResponse:
        svc = _svc()
        device = svc.settings.resolve_torch_device()
        return HealthResponse(
            status="ok",
            version=__version__,
            llm_provider=svc.settings.vlm_provider,
            ollama_text_model=svc.settings.effective_ollama_text_model,
            compute_device=device,
            qdrant_healthy=svc.vector_repo.health_check(),
            neo4j_healthy=svc.graph_repo.health_check(),
        )

    @application.get(
        "/ufs",
        tags=["Localidades (UFs e Municípios IBGE)"],
        summary="Listar todas as 27 Unidades Federativas (UFs) do Brasil",
        description=(
            "Retorna a lista oficial de estados brasileiros e Distrito Federal com sigla, nome, "
            "código IBGE e região. Permite filtrar opcionalmente por grande região."
        ),
        response_model=list[UFInfo],
        response_description="Lista de UFs ordenada por sigla.",
    )
    def list_ufs(
        regiao: Annotated[
            str | None,
            Query(
                description="Filtro opcional por região: Norte, Nordeste, Centro-Oeste, Sudeste ou Sul.",
                examples=["Sudeste"],
            ),
        ] = None,
    ) -> list[UFInfo]:
        svc = _svc()
        return svc.ibge_client.list_ufs(regiao=regiao)

    @application.get(
        "/municipios",
        tags=["Localidades (UFs e Municípios IBGE)"],
        summary="Pesquisar municípios brasileiros por UF e/ou nome",
        description=(
            "Consulta os **5.570 municípios brasileiros** a partir da API oficial de Localidades do "
            "**IBGE** (com cache local automático), retornando o `geocode` (código IBGE de 7 dígitos), "
            "nome oficial e UF. A busca ignora acentos e diferenciação entre maiúsculas/minúsculas."
        ),
        response_model=list[MunicipalityInfo],
        response_description="Lista de municípios correspondentes aos filtros informados.",
    )
    def search_municipalities(
        uf: Annotated[
            str | None,
            Query(
                min_length=2,
                max_length=2,
                description="Sigla da UF com 2 letras (ex.: MG, SP, RJ, BA).",
                examples=["MG"],
            ),
        ] = None,
        busca: Annotated[
            str | None,
            Query(
                min_length=1,
                description="Trecho ou nome completo do município (ex.: 'belo', 'campinas', 'sao paulo').",
                examples=["belo"],
            ),
        ] = None,
        limite: Annotated[
            int,
            Query(ge=1, le=500, description="Quantidade máxima de resultados retornados (1 a 500)."),
        ] = 50,
    ) -> list[MunicipalityInfo]:
        svc = _svc()
        return svc.ibge_client.search_municipalities(uf=uf, busca=busca, limite=limite)

    @application.get(
        "/municipios/{geocode}",
        tags=["Localidades (UFs e Municípios IBGE)"],
        summary="Consultar município pelo código IBGE de 7 dígitos",
        description="Retorna o nome oficial e a UF correspondentes a um código IBGE específico (ex.: `3106200` -> Belo Horizonte/MG).",
        response_model=MunicipalityInfo,
        response_description="Dados oficiais do município encontrado.",
        responses={404: {"description": "Código IBGE não encontrado na base de municípios."}},
    )
    def get_municipality_by_geocode(geocode: int) -> MunicipalityInfo:
        svc = _svc()
        found = svc.ibge_client.get_by_geocode(geocode)
        if found is None:
            raise HTTPException(
                status_code=404,
                detail=f"Município com código IBGE {geocode} não encontrado. Use GET /municipios para pesquisar.",
            )
        return found

    @application.post(
        "/ingest",
        tags=["Base de Conhecimento e Treinamento"],
        summary="Vetorizar protocolos no Qdrant e popular grafo no Neo4j",
        description=(
            "Lê os documentos Markdown/PDF em `data/knowledge_base/`, gera embeddings (em GPU CUDA "
            "quando disponível), faz *upsert* idempotente na coleção do **Qdrant** e carrega a "
            "ontologia clínica (Grupos A–D, sintomas SINAN, comorbidades e sorotipos DENV-1 a DENV-4) "
            "no **Neo4j**."
        ),
        response_model=IngestResponse,
        response_description="Quantidade de trechos vetorizados e entidades inseridas no grafo.",
        responses={500: {"description": "Erro de conexão com Qdrant, Neo4j ou falha ao gerar embeddings."}},
    )
    def ingest_knowledge() -> IngestResponse:
        svc = _svc()
        docs = load_knowledge_documents(svc.settings.knowledge_base_dir)
        qdrant_count = svc.vector_repo.upsert_documents(docs)
        neo4j_counts = svc.graph_repo.seed_clinical_ontology(CLINICAL_ONTOLOGY)
        return IngestResponse(
            qdrant_chunks_upserted=qdrant_count,
            neo4j_ontology_counts=neo4j_counts,
        )

    @application.post(
        "/train",
        tags=["Base de Conhecimento e Treinamento"],
        summary="Treinar classificador clínico XGBoost (GPU/CUDA)",
        description=(
            "Treina o classificador multiclasse **XGBoost** (`CLASSI_FIN`: 10=Dengue, 11=Sinais de Alarme, "
            "12=Dengue Grave) utilizando arquivos reais do SINAN em `data/raw/` (ou dataset *bootstrap* "
            "no mesmo esquema oficial), salvando o modelo em `data/models/`."
        ),
        response_model=TrainResponse,
        response_description="Caminho do modelo salvo, dispositivo utilizado e métricas de validação.",
        responses={500: {"description": "Falha ao carregar o dataset SINAN ou treinar o classificador."}},
    )
    def train_clinical_model() -> TrainResponse:
        svc = _svc()
        result = svc.classifier.train()
        return TrainResponse(**result)

    @application.post(
        "/forecast",
        tags=["Previsão Epidemiológica"],
        summary="Gerar previsão epidemiológica municipal (InfoDengue + XGBoost)",
        description=(
            "Aceita **`municipality_name` + `uf`** (ex.: `Belo Horizonte` + `MG`) ou `municipality_geocode` "
            "(código IBGE de 7 dígitos). Baixa ou lê do cache a série histórica semanal de casos, `Rt`, "
            "temperatura e umidade da **API InfoDengue (Fiocruz/FGV)** e projeta casos, intervalo de "
            "confiança e nível de alerta para as próximas semanas."
        ),
        response_model=EpidemiologicalForecast,
        response_description="Projeção semanal de casos, tendência, Rt atual e métricas de validação.",
        responses={
            404: {"description": "Município informado em municipality_name não encontrado no IBGE."},
            422: {"description": "Parâmetros inválidos (ex.: horizonte fora do intervalo 1–12 semanas)."},
            500: {"description": "Erro interno ao processar a série histórica do município."},
        },
    )
    def forecast(
        req: Annotated[ForecastRequest, Body(openapi_examples=FORECAST_OPENAPI_EXAMPLES)],
    ) -> EpidemiologicalForecast:
        svc = _svc()
        geocode = req.municipality_geocode
        if geocode is None and req.municipality_name:
            resolved = svc.ibge_client.resolve_municipality(name=req.municipality_name, uf=req.uf)
            if resolved is None:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"Município '{req.municipality_name}' (UF={req.uf or 'qualquer'}) não encontrado. "
                        "Consulte GET /municipios?busca=... para verificar o nome/UF."
                    ),
                )
            geocode = resolved.geocode

        return svc.forecaster.forecast_municipality(
            geocode=geocode or svc.settings.default_municipality_geocode,
            horizon_weeks=req.horizon_weeks,
        )

    @application.post(
        "/ask",
        tags=["Orquestração Multiagente (LangGraph)"],
        summary="Executar fluxo completo no grafo multiagente LangGraph",
        description=(
            "Ponto de entrada principal da arquitetura **LangGraph**. Você pode informar o município "
            "via **`municipality_name` + `uf`**, via `municipality_geocode` ou apenas citando o nome "
            "da cidade na `query`. O grafo:\n\n"
            "1. **Roteia** a intenção (`clinical`, `epidemiological`, `hybrid` ou `knowledge`);\n"
            "2. Executa busca híbrida **RAG (Qdrant) + GraphRAG (Neo4j)**;\n"
            "3. Quando há `patient_data`, roda o **XGBoost clínico** e o **guardrail determinístico** "
            "(com ciclo de autocorreção para impedir subestadiamento nos Grupos A–D);\n"
            "4. Quando há contexto municipal, executa a **previsão epidemiológica (InfoDengue)**;\n"
            "5. Consolida uma resposta estruturada com fontes, justificativa e aviso clínico."
        ),
        response_model=AgentWorkflowResponse,
        response_description="Resposta consolidada contendo síntese, estadiamento clínico, previsão e fontes.",
        responses={
            404: {"description": "Município informado em municipality_name não encontrado no IBGE."},
            422: {"description": "Payload inválido (verifique campos obrigatórios e limites)."},
            500: {"description": "Falha interna durante a execução do grafo LangGraph."},
        },
    )
    def ask(
        req: Annotated[AskRequest, Body(openapi_examples=ASK_OPENAPI_EXAMPLES)],
    ) -> AgentWorkflowResponse:
        svc = _svc()
        geocode = req.municipality_geocode
        if geocode is None and req.municipality_name:
            resolved = svc.ibge_client.resolve_municipality(name=req.municipality_name, uf=req.uf)
            if resolved is None:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"Município '{req.municipality_name}' (UF={req.uf or 'qualquer'}) não encontrado. "
                        "Consulte GET /municipios?busca=... para verificar o nome/UF."
                    ),
                )
            geocode = resolved.geocode

        graph = svc.get_graph()
        thread_id = req.thread_id or str(uuid.uuid4())
        result = graph.invoke(
            {
                "query": req.query,
                "patient_data": req.patient_data,
                "municipality_geocode": geocode,
                "municipality_name": req.municipality_name,
                "municipality_uf": req.uf,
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
