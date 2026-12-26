"""Modular LangGraph node implementations with deterministic clinical guardrails."""

from __future__ import annotations

import logging
import unicodedata
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from dengue_ai.agents.state import DengueAgentState
from dengue_ai.config import Settings, get_settings
from dengue_ai.data.ibge_client import IBGELocalitiesClient
from dengue_ai.data.knowledge_seed import CLINICAL_ONTOLOGY, load_knowledge_documents
from dengue_ai.domain.schemas import (
    AgentWorkflowResponse,
    ClinicalGroup,
    ClinicalMLPrediction,
    ClinicalRiskAssessment,
    IntentType,
    PatientClinicalInput,
)
from dengue_ai.infrastructure.graph_store import Neo4jGraphRepository
from dengue_ai.infrastructure.vector_store import QdrantVectorRepository
from dengue_ai.ml.clinical_classifier import ClinicalSeverityClassifier
from dengue_ai.ml.epidemiological_forecaster import EpidemiologicalForecaster

logger = logging.getLogger(__name__)

GROUP_ORDER: dict[ClinicalGroup, int] = {
    ClinicalGroup.A: 0,
    ClinicalGroup.B: 1,
    ClinicalGroup.C: 2,
    ClinicalGroup.D: 3,
}

GROUP_COLORS: dict[ClinicalGroup, str] = {
    ClinicalGroup.A: "Azul",
    ClinicalGroup.B: "Verde",
    ClinicalGroup.C: "Amarelo",
    ClinicalGroup.D: "Vermelho",
}

GROUP_DEFAULT_CONDUCT: dict[ClinicalGroup, tuple[str, str, list[str]]] = {
    ClinicalGroup.A: (
        "Ambulatorial (domicílio)",
        "Hidratação oral 60 mL/kg/dia (1/3 SRO + 2/3 líquidos caseiros). Evitar AAS e AINEs.",
        ["Hemograma não obrigatório (a critério médico)", "Retorno imediato se sinais de alarme"],
    ),
    ClinicalGroup.B: (
        "Unidade de saúde com leito de observação até hemograma (2–4h)",
        "Hidratação oral supervisionada 60 mL/kg/dia enquanto aguarda resultado do hemograma.",
        ["Hemograma completo imediato (hematócrito e plaquetas)", "Reavaliação diária"],
    ),
    ClinicalGroup.C: (
        "Internação hospitalar (enfermaria / observação intensiva >= 48h)",
        "Hidratação venosa imediata: SF 0,9% ou Ringer Lactato 10 mL/kg na 1ª hora com reavaliação.",
        [
            "Hemograma completo seriado",
            "Albumina sérica e transaminases (AST/ALT)",
            "Exames de imagem conforme clínica (RX tórax / USG abdominal)",
            "NS1 / RT-PCR / IgM",
        ],
    ),
    ClinicalGroup.D: (
        "Internação imediata em UTI / sala de estabilização",
        "Expansão volêmica IV rápida: 20 mL/kg em até 20 min (repetir até 3x conforme resposta).",
        [
            "Hemograma seriado, gasometria arterial, lactato, eletrólitos",
            "Função hepática (AST/ALT), função renal, coagulograma, tipagem sanguínea",
            "Monitorização hemodinâmica contínua",
        ],
    ),
}

MAX_GUARDRAIL_RETRIES = 2


def _normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _extract_active_sinan_columns(patient: PatientClinicalInput) -> list[str]:
    mapping = {
        "FEBRE": patient.fever,
        "MIALGIA": patient.myalgia,
        "CEFALEIA": patient.headache,
        "DOR_RETRO": patient.retro_orbital_pain,
        "PETEQUIA_N": patient.petechiae,
        "LACO": patient.tourniquet_test_positive,
        "DIABETES": patient.diabetes,
        "HIPERTENSA": patient.hypertension,
        "RENAL": patient.chronic_kidney_disease,
        "HEMATOLOG": patient.hematologic_disease,
        "HEPATOPAT": patient.hepatopathy,
        "AUTO_IMUNE": patient.autoimmune_disease,
        "CS_GESTANT": patient.pregnant,
        "ALRM_ABDOM": patient.alarm_abdominal_pain,
        "ALRM_VOM": patient.alarm_persistent_vomiting,
        "ALRM_HIPOT": patient.alarm_postural_hypotension,
        "ALRM_SANG": patient.alarm_mucosal_bleeding,
        "ALRM_LETAR": patient.alarm_lethargy_irritability,
        "ALRM_HEPAT": patient.alarm_hepatomegaly,
        "ALRM_LIQ": patient.alarm_fluid_accumulation,
        "ALRM_HEMAT": patient.alarm_hematocrit_rise,
        "GRAV_HIPOT": patient.severe_shock,
        "GRAV_SANG": patient.severe_bleeding,
        "GRAV_ORGAO": patient.severe_organ_dysfunction,
    }
    return [col for col, active in mapping.items() if active]


def _extract_warning_signs(patient: PatientClinicalInput) -> list[str]:
    signs: list[str] = []
    checks = [
        (patient.severe_shock, "Choque circulatório (Grupo D)"),
        (patient.severe_bleeding, "Sangramento grave (Grupo D)"),
        (patient.severe_organ_dysfunction, "Disfunção grave de órgãos (Grupo D)"),
        (patient.alarm_abdominal_pain, "Dor abdominal intensa e contínua (Sinal de Alarme)"),
        (patient.alarm_persistent_vomiting, "Vômitos persistentes (Sinal de Alarme)"),
        (patient.alarm_postural_hypotension, "Hipotensão postural / lipotimia (Sinal de Alarme)"),
        (patient.alarm_mucosal_bleeding, "Sangramento de mucosa (Sinal de Alarme)"),
        (patient.alarm_lethargy_irritability, "Letargia / irritabilidade (Sinal de Alarme)"),
        (patient.alarm_hepatomegaly, "Hepatomegalia > 2 cm (Sinal de Alarme)"),
        (patient.alarm_fluid_accumulation, "Acúmulo de líquidos (Sinal de Alarme)"),
        (patient.alarm_hematocrit_rise, "Aumento progressivo de hematócrito (Sinal de Alarme)"),
    ]
    for flag, label in checks:
        if flag:
            signs.append(label)
    return signs


class DengueWorkflowNodes:
    """Encapsulates all LangGraph nodes with clean dependency injection."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        vector_repo: QdrantVectorRepository | None = None,
        graph_repo: Neo4jGraphRepository | None = None,
        classifier: ClinicalSeverityClassifier | None = None,
        forecaster: EpidemiologicalForecaster | None = None,
        ibge_client: IBGELocalitiesClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm = llm
        self._vector_repo = vector_repo
        self._graph_repo = graph_repo
        self._ibge = ibge_client or IBGELocalitiesClient(cache_dir=self._settings.raw_data_dir)
        self._classifier = classifier or ClinicalSeverityClassifier(settings=self._settings)
        self._forecaster = forecaster or EpidemiologicalForecaster(
            settings=self._settings, ibge_client=self._ibge
        )

    def _detect_geocode_from_query(self, query: str) -> int | None:
        matched = self._ibge.detect_municipality_in_text(query)
        return matched.geocode if matched is not None else None

    def router_node(self, state: DengueAgentState) -> dict[str, Any]:
        """Classify workflow intent and infer municipality geocode when mentioned."""
        query = state.get("query", "")
        patient = state.get("patient_data")
        geocode = state.get("municipality_geocode")
        muni_name = state.get("municipality_name")
        muni_uf = state.get("municipality_uf")

        if geocode is None and muni_name:
            resolved = self._ibge.resolve_municipality(name=muni_name, uf=muni_uf)
            if resolved is not None:
                geocode = resolved.geocode
        if geocode is None and patient is not None and patient.municipality_geocode is not None:
            geocode = patient.municipality_geocode
        if geocode is None and query:
            geocode = self._detect_geocode_from_query(query)

        q_norm = _normalize_text(query)
        epi_keywords = (
            "previs",
            "forecast",
            "surto",
            "epidemiolog",
            "semana",
            "casos",
            "tendencia",
            "rt",
            "infodengue",
            "alerta",
        )
        clinical_keywords = (
            "paciente",
            "triagem",
            "grupo a",
            "grupo b",
            "grupo c",
            "grupo d",
            "hidratacao",
            "sintoma",
            "dor abdominal",
            "vomito",
            "gravidade",
            "conduta",
        )
        asks_epi = any(k in q_norm for k in epi_keywords)
        asks_clinical = any(k in q_norm for k in clinical_keywords)

        if patient is not None and (geocode is not None or asks_epi):
            intent = IntentType.HYBRID
            geocode = geocode or self._settings.default_municipality_geocode
        elif patient is not None:
            intent = IntentType.CLINICAL
        elif asks_epi and asks_clinical:
            intent = IntentType.HYBRID
            geocode = geocode or self._settings.default_municipality_geocode
        elif asks_epi or geocode is not None:
            intent = IntentType.EPIDEMIOLOGICAL
            geocode = geocode or self._settings.default_municipality_geocode
        else:
            intent = IntentType.KNOWLEDGE

        logger.info("Router definiu intent=%s, geocode=%s", intent.value, geocode)
        return {
            "intent": intent,
            "municipality_geocode": geocode,
            "horizon_weeks": state.get("horizon_weeks", 4),
            "retry_count": 0,
            "validation_errors": [],
        }

    def retrieval_node(self, state: DengueAgentState) -> dict[str, Any]:
        """Run Hybrid RAG (Qdrant) + GraphRAG (Neo4j) with graceful local fallback."""
        query = state.get("query", "protocolo manejo clinico dengue grupos A B C D")
        patient = state.get("patient_data")
        geocode = state.get("municipality_geocode")

        rag_chunks: list[dict[str, Any]] = []
        if self._vector_repo is not None:
            try:
                docs = self._vector_repo.search(query=query, top_k=4)
                rag_chunks = [
                    {
                        "source": d.metadata.get("source", "qdrant"),
                        "score": d.metadata.get("score", 0.0),
                        "content": d.page_content,
                    }
                    for d in docs
                ]
            except Exception as exc:  # noqa: BLE001
                logger.warning("Qdrant indisponível durante retrieval (%s); usando fallback local.", exc)

        if not rag_chunks:
            local_docs = load_knowledge_documents(self._settings.knowledge_base_dir)
            rag_chunks = [
                {"source": d.metadata.get("source", "local_kb"), "score": 0.0, "content": d.page_content}
                for d in local_docs[:3]
            ]

        graph_insights: list[str] = []
        active_cols = _extract_active_sinan_columns(patient) if patient else []
        serotype = patient.suspected_serotype.value if patient else None

        if self._graph_repo is not None:
            try:
                graph_insights = self._graph_repo.query_clinical_context(
                    sinan_columns=active_cols,
                    serotype=serotype,
                    geocode=geocode,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Neo4j indisponível durante retrieval (%s); usando ontologia em memória.", exc)

        if not graph_insights and active_cols:
            sym_map = {s["sinan_col"]: s for s in CLINICAL_ONTOLOGY["symptoms"]}
            com_map = {c["sinan_col"]: c for c in CLINICAL_ONTOLOGY["comorbidities"]}
            for col in active_cols:
                if col in sym_map:
                    s = sym_map[col]
                    graph_insights.append(
                        f"Sintoma '{s['name']}' ({s['severity_tier']}) -> Grupo {s['indicates_group']}."
                    )
                elif col in com_map:
                    c = com_map[col]
                    graph_insights.append(
                        f"Comorbidade '{c['name']}' exige no mínimo Grupo {c['minimum_group']}."
                    )

        return {"rag_chunks": rag_chunks, "graph_insights": graph_insights}

    def clinical_triage_node(self, state: DengueAgentState) -> dict[str, Any]:
        """Combine GPU XGBoost prediction + RAG + GraphRAG into a structured clinical assessment."""
        patient = state.get("patient_data")
        if patient is None:
            return {}

        ml_pred = state.get("clinical_ml_prediction")
        if ml_pred is None:
            ml_pred = self._classifier.predict(patient)

        rag_text = "\n\n".join(c["content"] for c in state.get("rag_chunks", [])[:3])
        graph_text = "\n".join(f"- {g}" for g in state.get("graph_insights", []))
        prior_errors = state.get("validation_errors", [])

        assessment: ClinicalRiskAssessment | None = None
        if self._llm is not None:
            try:
                structured_llm = self._llm.with_structured_output(ClinicalRiskAssessment)
                correction_block = (
                    "\nERROS DETECTADOS NA REVISÃO ANTERIOR (CORRIJA OBRIGATORIAMENTE):\n"
                    + "\n".join(f"- {e}" for e in prior_errors)
                    if prior_errors
                    else ""
                )
                messages = [
                    SystemMessage(
                        content=(
                            "Você é um assistente clínico especialista no Manual de Manejo Clínico "
                            "da Dengue do Ministério da Saúde (6ª edição, 2024). Classifique o paciente "
                            "rigorosamente em Grupo A (Azul), B (Verde), C (Amarelo) ou D (Vermelho), "
                            "retornando o objeto JSON estruturado solicitado."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Dados do paciente (esquema SINAN):\n{patient.model_dump_json(indent=2)}\n\n"
                            f"Predição do classificador ML (XGBoost):\n{ml_pred.model_dump_json(indent=2)}\n\n"
                            f"Insights do Grafo de Conhecimento (Neo4j):\n{graph_text or 'Nenhum'}\n\n"
                            f"Trechos do Protocolo (RAG):\n{rag_text}\n"
                            f"{correction_block}"
                        )
                    ),
                ]
                result = structured_llm.invoke(messages)
                if isinstance(result, ClinicalRiskAssessment):
                    assessment = result
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "LLM indisponível/falhou na triagem estruturada (%s); aplicando motor protocolar determinístico.",
                    exc,
                )

        if assessment is None:
            assessment = self._build_deterministic_assessment(patient, ml_pred, state)

        return {
            "clinical_ml_prediction": ml_pred,
            "clinical_assessment": assessment,
        }

    def _build_deterministic_assessment(
        self,
        patient: PatientClinicalInput,
        ml_pred: ClinicalMLPrediction,
        state: DengueAgentState,
    ) -> ClinicalRiskAssessment:
        """Protocol-faithful deterministic fallback ensuring reliable clinical triage."""
        group = patient.minimum_protocol_group()
        care_setting, hydration, exams = GROUP_DEFAULT_CONDUCT[group]
        warnings = _extract_warning_signs(patient)
        sources = sorted({c.get("source", "protocolo_ms_6ed") for c in state.get("rag_chunks", [])})
        rationale = (
            f"Estadiamento no Grupo {group.value} ({GROUP_COLORS[group]}) conforme critérios do "
            f"Manual do MS (6ª ed.). Classificador XGBoost (device={ml_pred.device_used}) estimou "
            f"'{ml_pred.predicted_label}'."
        )
        return ClinicalRiskAssessment(
            clinical_group=group,
            triage_color=GROUP_COLORS[group],  # type: ignore[arg-type]
            care_setting=care_setting,
            hydration_plan=hydration,
            recommended_exams=exams,
            warning_signs_detected=warnings,
            rationale=rationale,
            protocol_citations=sources or ["protocolo_manejo_clinico_ms_6ed.md"],
            guardrail_adjusted=False,
        )

    def protocol_guardrail_node(self, state: DengueAgentState) -> dict[str, Any]:
        """Deterministic safety validator enforcing hard MS 6th Ed. clinical staging rules."""
        patient = state.get("patient_data")
        assessment = state.get("clinical_assessment")
        if patient is None or assessment is None:
            return {"validation_errors": []}

        required_min = patient.minimum_protocol_group()
        errors: list[str] = []

        if GROUP_ORDER[assessment.clinical_group] < GROUP_ORDER[required_min]:
            errors.append(
                f"Subestadiamento inseguro: paciente cumpre critério mínimo para Grupo {required_min.value}, "
                f"mas foi classificado como Grupo {assessment.clinical_group.value}."
            )

        expected_color = GROUP_COLORS[assessment.clinical_group]
        if assessment.triage_color != expected_color:
            errors.append(
                f"Cor de triagem inconsistente: Grupo {assessment.clinical_group.value} deve ser '{expected_color}'."
            )

        if not errors:
            return {"validation_errors": []}

        retry_count = state.get("retry_count", 0) + 1
        logger.warning("Guardrail clínico acionado (tentativa %d): %s", retry_count, errors)

        # If max retries reached, enforce deterministic safety override
        if retry_count >= MAX_GUARDRAIL_RETRIES:
            safe_group = (
                required_min
                if GROUP_ORDER[assessment.clinical_group] < GROUP_ORDER[required_min]
                else assessment.clinical_group
            )
            care_setting, hydration, exams = GROUP_DEFAULT_CONDUCT[safe_group]
            overridden = assessment.model_copy(
                update={
                    "clinical_group": safe_group,
                    "triage_color": GROUP_COLORS[safe_group],
                    "care_setting": care_setting,
                    "hydration_plan": hydration,
                    "recommended_exams": exams,
                    "warning_signs_detected": _extract_warning_signs(patient),
                    "guardrail_adjusted": True,
                    "rationale": (
                        f"{assessment.rationale} [Guardrail clínico ajustou para Grupo "
                        f"{safe_group.value} por segurança protocolar.]"
                    ),
                }
            )
            return {
                "clinical_assessment": overridden,
                "validation_errors": [],
                "retry_count": retry_count,
            }

        return {"validation_errors": errors, "retry_count": retry_count}

    def epidemiological_forecast_node(self, state: DengueAgentState) -> dict[str, Any]:
        """Run InfoDengue + GPU XGBoost multi-week epidemiological forecasting."""
        geocode = state.get("municipality_geocode") or self._settings.default_municipality_geocode
        horizon = state.get("horizon_weeks", 4)
        forecast = self._forecaster.forecast_municipality(geocode=geocode, horizon_weeks=horizon)

        # Optionally persist latest municipal snapshot to Neo4j
        if self._graph_repo is not None:
            try:
                city_parts = forecast.municipality_name.split("/")
                city = city_parts[0]
                uf = city_parts[1] if len(city_parts) > 1 else "BR"
                alert = (
                    forecast.forecast_points[0].projected_alert_level if forecast.forecast_points else "verde"
                )
                self._graph_repo.upsert_municipality_snapshot(
                    geocode=forecast.municipality_geocode,
                    name=city,
                    uf=uf,
                    last_week=forecast.last_observed_week,
                    cases=forecast.last_observed_cases,
                    rt=forecast.current_rt,
                    alert_level=alert,
                    predominant_serotypes=forecast.predominant_serotypes,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignorando persistência do snapshot epidemiológico no Neo4j: %s", exc)

        return {"epidemiological_forecast": forecast}

    def synthesis_node(self, state: DengueAgentState) -> dict[str, Any]:
        """Assemble final Portuguese response merging RAG, GraphRAG, clinical ML, and forecasting."""
        intent = state.get("intent", IntentType.KNOWLEDGE)
        assessment = state.get("clinical_assessment")
        ml_pred = state.get("clinical_ml_prediction")
        forecast = state.get("epidemiological_forecast")
        rag_chunks = state.get("rag_chunks", [])
        graph_insights = state.get("graph_insights", [])
        rag_sources = sorted({str(c.get("source", "kb")) for c in rag_chunks})

        summary: str | None = None
        if self._llm is not None:
            try:
                context_parts = [f"Pergunta original: {state.get('query', '')}"]
                if assessment:
                    context_parts.append(f"Triagem Clínica:\n{assessment.model_dump_json(indent=2)}")
                if ml_pred:
                    context_parts.append(f"ML Clínico:\n{ml_pred.model_dump_json(indent=2)}")
                if forecast:
                    context_parts.append(f"Previsão Epidemiológica:\n{forecast.model_dump_json(indent=2)}")
                if graph_insights:
                    context_parts.append("Grafo Neo4j:\n" + "\n".join(graph_insights))
                if rag_chunks:
                    context_parts.append(
                        "Trechos RAG:\n" + "\n---\n".join(c["content"] for c in rag_chunks[:3])
                    )

                ai_msg = self._llm.invoke(
                    [
                        SystemMessage(
                            content=(
                                "Você é um especialista em vigilância epidemiológica e manejo clínico "
                                "da dengue. Escreva um resumo objetivo, claro e em português integrando "
                                "os resultados fornecidos, sem alterar o Grupo Clínico já validado."
                            )
                        ),
                        HumanMessage(content="\n\n".join(context_parts)),
                    ]
                )
                content = ai_msg.content
                summary = content if isinstance(content, str) else str(content)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Fallback determinístico na síntese final (%s).", exc)

        if not summary:
            parts: list[str] = []
            if assessment:
                parts.append(
                    f"Triagem Clínica: Grupo {assessment.clinical_group.value} "
                    f"({assessment.triage_color}) — {assessment.care_setting}. "
                    f"Hidratação: {assessment.hydration_plan}"
                )
            if ml_pred:
                parts.append(f"Classificador ML ({ml_pred.device_used}): {ml_pred.predicted_label}.")
            if forecast:
                next_wk = forecast.forecast_points[0] if forecast.forecast_points else None
                next_desc = (
                    f"próxima SE {next_wk.epidemiological_week}: ~{next_wk.predicted_cases:.0f} casos "
                    f"(alerta {next_wk.projected_alert_level})"
                    if next_wk
                    else ""
                )
                parts.append(
                    f"Previsão Epidemiológica ({forecast.municipality_name}): tendência de "
                    f"{forecast.trend} (Rt={forecast.current_rt}), {next_desc}."
                )
            if not parts and rag_chunks:
                parts.append(rag_chunks[0]["content"][:500])
            summary = " ".join(parts) or "Consulta processada com sucesso."

        response = AgentWorkflowResponse(
            intent=intent,
            summary=summary.strip(),
            clinical_assessment=assessment,
            clinical_ml_prediction=ml_pred,
            epidemiological_forecast=forecast,
            rag_sources=rag_sources,
            graph_insights=graph_insights,
        )
        return {"final_response": response}
