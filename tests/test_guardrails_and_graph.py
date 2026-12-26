"""Tests for LangGraph routing, hybrid workflow, and cyclic clinical safety guardrail."""

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from dengue_ai.agents.graph import build_dengue_graph
from dengue_ai.config import Settings
from dengue_ai.data.infodengue_client import InfoDengueClient
from dengue_ai.domain.schemas import (
    ClinicalGroup,
    ClinicalRiskAssessment,
    IntentType,
    PatientClinicalInput,
    Serotype,
)
from dengue_ai.ml.clinical_classifier import ClinicalSeverityClassifier
from dengue_ai.ml.epidemiological_forecaster import EpidemiologicalForecaster


class _FakeUnsafeStructuredLLM:
    """Simulates an LLM that mistakenly under-stages a Group D shock patient as Group A."""

    def __init__(self) -> None:
        self.structured_calls = 0

    def with_structured_output(self, schema: Any) -> "_FakeUnsafeStructuredLLM":
        return self

    def invoke(self, messages: Any) -> Any:
        # First check if being used as structured output (triage) or plain synthesis
        text = str(messages)
        if "Dados do paciente" in text:
            self.structured_calls += 1
            return ClinicalRiskAssessment(
                clinical_group=ClinicalGroup.A,
                triage_color="Azul",
                care_setting="Ambulatorial",
                hydration_plan="Oral em casa",
                recommended_exams=[],
                warning_signs_detected=[],
                rationale="Classificação propositalmente insegura para teste de guardrail.",
                protocol_citations=["teste"],
            )
        return AIMessage(content="Resumo sintetizado pelo LLM fake.")


def test_guardrail_cycle_prevents_unsafe_understaging(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, data_dir=tmp_path, hf_device="cpu")
    fake_llm = _FakeUnsafeStructuredLLM()
    classifier = ClinicalSeverityClassifier(settings=cfg)

    graph = build_dengue_graph(
        llm=fake_llm,  # type: ignore[arg-type]
        vector_repo=None,
        graph_repo=None,
        classifier=classifier,
        settings=cfg,
    )

    shock_patient = PatientClinicalInput(
        age_years=68,
        sex="M",
        fever=True,
        alarm_abdominal_pain=True,
        severe_shock=True,
        suspected_serotype=Serotype.DENV2,
    )

    state = graph.invoke(
        {
            "query": "Classifique este paciente com suspeita de dengue grave.",
            "patient_data": shock_patient,
        },
        config={"configurable": {"thread_id": "test-guardrail-1"}},
    )

    # Guardrail must retry triage at least once and finally force Group D (Vermelho)
    assert fake_llm.structured_calls == 2
    resp = state["final_response"]
    assert resp.intent == IntentType.CLINICAL
    assert resp.clinical_assessment is not None
    assert resp.clinical_assessment.clinical_group == ClinicalGroup.D
    assert resp.clinical_assessment.triage_color == "Vermelho"
    assert resp.clinical_assessment.guardrail_adjusted is True


def test_hybrid_workflow_runs_both_clinical_and_forecast(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, data_dir=tmp_path, hf_device="cpu")

    class _OfflineClient(InfoDengueClient):
        def fetch_weekly_series(self, geocode: int = 3550308, **kwargs: Any):
            return self.generate_fallback_series(geocode=geocode, n_weeks=90), "Offline test"

    forecaster = EpidemiologicalForecaster(settings=cfg, infodengue_client=_OfflineClient(tmp_path))
    classifier = ClinicalSeverityClassifier(settings=cfg)

    graph = build_dengue_graph(
        llm=None,
        vector_repo=None,
        graph_repo=None,
        classifier=classifier,
        forecaster=forecaster,
        settings=cfg,
    )

    alarm_patient = PatientClinicalInput(
        age_years=42,
        sex="F",
        fever=True,
        myalgia=True,
        alarm_abdominal_pain=True,
        alarm_persistent_vomiting=True,
        municipality_geocode=3304557,
    )

    state = graph.invoke(
        {
            "query": "Qual o risco desse paciente e a previsão epidemiológica no Rio de Janeiro?",
            "patient_data": alarm_patient,
        },
        config={"configurable": {"thread_id": "test-hybrid-1"}},
    )

    resp = state["final_response"]
    assert resp.intent == IntentType.HYBRID
    assert resp.clinical_assessment is not None
    assert resp.clinical_assessment.clinical_group == ClinicalGroup.C
    assert resp.epidemiological_forecast is not None
    assert resp.epidemiological_forecast.municipality_geocode == 3304557
    assert len(resp.epidemiological_forecast.forecast_points) == 4
