"""Strongly-typed Pydantic v2 domain schemas aligned with SINAN & MS 6th Ed. protocol."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class ClinicalGroup(StrEnum):
    """Estadiamento clínico oficial do Ministério da Saúde (6ª ed., 2024)."""

    A = "A"  # Azul — ambulatorial, sem alarme/comorbidade/sangramento
    B = "B"  # Verde — sangramento pele / prova do laço+ / comorbidade / risco social
    C = "C"  # Amarelo — sinais de alarme (internação + hidratação IV 10 mL/kg/h)
    D = "D"  # Vermelho — dengue grave / choque / sangramento grave / disfunção orgânica (UTI)


class Serotype(StrEnum):
    """Sorotipos circulantes do vírus da dengue (Orthoflavivirus denguei)."""

    DENV1 = "DENV-1"
    DENV2 = "DENV-2"
    DENV3 = "DENV-3"
    DENV4 = "DENV-4"
    UNKNOWN = "DESCONHECIDO"


class IntentType(StrEnum):
    """Roteamento de intenção no grafo LangGraph."""

    CLINICAL = "clinical"
    EPIDEMIOLOGICAL = "epidemiological"
    HYBRID = "hybrid"
    KNOWLEDGE = "knowledge"


class PatientClinicalInput(BaseModel):
    """Entrada clínica estruturada compatível com variáveis oficiais do SINAN Dengue."""

    age_years: int = Field(..., ge=0, le=120, description="Idade do paciente em anos.")
    sex: Literal["M", "F", "I"] = Field(default="I", description="Sexo: M, F ou Ignorado.")
    days_of_symptoms: int = Field(default=3, ge=0, le=30, description="Dias desde início dos sintomas.")
    pregnant: bool = Field(default=False, description="Gestante (CS_GESTANT).")
    municipality_geocode: int | None = Field(
        default=None,
        description="Código IBGE de 7 dígitos do município (ex: 3550308 para São Paulo).",
    )
    suspected_serotype: Serotype = Field(default=Serotype.UNKNOWN)

    # Sintomas clássicos (SINAN)
    fever: bool = Field(default=True, description="FEBRE")
    myalgia: bool = Field(default=False, description="MIALGIA")
    headache: bool = Field(default=False, description="CEFALEIA")
    rash: bool = Field(default=False, description="EXANTEMA")
    vomiting: bool = Field(default=False, description="VOMITO")
    nausea: bool = Field(default=False, description="NAUSEA")
    retro_orbital_pain: bool = Field(default=False, description="DOR_RETRO")
    arthralgia: bool = Field(default=False, description="ARTRALGIA")
    petechiae: bool = Field(default=False, description="PETEQUIA_N")
    tourniquet_test_positive: bool = Field(default=False, description="LACO (Prova do laço +)")
    leukopenia: bool = Field(default=False, description="LEUCOPENIA")

    # Comorbidades / condições especiais (Grupo B)
    diabetes: bool = Field(default=False, description="DIABETES")
    hypertension: bool = Field(default=False, description="HIPERTENSA")
    hematologic_disease: bool = Field(default=False, description="HEMATOLOG")
    hepatopathy: bool = Field(default=False, description="HEPATOPAT")
    chronic_kidney_disease: bool = Field(default=False, description="RENAL")
    autoimmune_disease: bool = Field(default=False, description="AUTO_IMUNE")

    # Sinais de Alarme (Grupo C — ALRM_*)
    alarm_abdominal_pain: bool = Field(default=False, description="ALRM_ABDOM")
    alarm_persistent_vomiting: bool = Field(default=False, description="ALRM_VOM")
    alarm_postural_hypotension: bool = Field(default=False, description="ALRM_HIPOT")
    alarm_mucosal_bleeding: bool = Field(default=False, description="ALRM_SANG")
    alarm_lethargy_irritability: bool = Field(default=False, description="ALRM_LETAR")
    alarm_hepatomegaly: bool = Field(default=False, description="ALRM_HEPAT")
    alarm_fluid_accumulation: bool = Field(default=False, description="ALRM_LIQ")
    alarm_hematocrit_rise: bool = Field(default=False, description="ALRM_HEMAT")

    # Sinais de Gravidade (Grupo D — GRAV_*)
    severe_shock: bool = Field(default=False, description="Choque / pulso débil / PA convergente")
    severe_bleeding: bool = Field(default=False, description="Hemorragia grave / melena / hematêmese")
    severe_organ_dysfunction: bool = Field(
        default=False, description="Disfunção orgânica grave (SNC, miocardite, AST/ALT > 1000)"
    )

    def has_severe_signs(self) -> bool:
        return any([self.severe_shock, self.severe_bleeding, self.severe_organ_dysfunction])

    def has_alarm_signs(self) -> bool:
        return any(
            [
                self.alarm_abdominal_pain,
                self.alarm_persistent_vomiting,
                self.alarm_postural_hypotension,
                self.alarm_mucosal_bleeding,
                self.alarm_lethargy_irritability,
                self.alarm_hepatomegaly,
                self.alarm_fluid_accumulation,
                self.alarm_hematocrit_rise,
            ]
        )

    def has_group_b_criteria(self) -> bool:
        return any(
            [
                self.petechiae,
                self.tourniquet_test_positive,
                self.pregnant,
                self.age_years < 2,
                self.age_years >= 65,
                self.diabetes,
                self.hypertension,
                self.hematologic_disease,
                self.hepatopathy,
                self.chronic_kidney_disease,
                self.autoimmune_disease,
            ]
        )

    def minimum_protocol_group(self) -> ClinicalGroup:
        """Determina o grupo mínimo obrigatório segundo o Manual do MS (6ª ed., 2024)."""
        if self.has_severe_signs():
            return ClinicalGroup.D
        if self.has_alarm_signs():
            return ClinicalGroup.C
        if self.has_group_b_criteria():
            return ClinicalGroup.B
        return ClinicalGroup.A


class ClinicalMLPrediction(BaseModel):
    """Saída do classificador XGBoost (GPU/CUDA) treinado no esquema SINAN."""

    predicted_class_code: int = Field(description="Código SINAN: 10=Dengue, 11=Alarme, 12=Grave")
    predicted_label: str
    probabilities: dict[str, float]
    top_risk_factors: list[str] = Field(default_factory=list)
    device_used: str = Field(default="cpu")


class ClinicalRiskAssessment(BaseModel):
    """Resultado estruturado da classificação clínica e manejo recomendado."""

    clinical_group: ClinicalGroup
    triage_color: Literal["Azul", "Verde", "Amarelo", "Vermelho"]
    care_setting: str = Field(description="Ex: Ambulatorial, Observação/Hemograma, Enfermaria, UTI")
    hydration_plan: str = Field(description="Conduta de hidratação oral ou venosa conforme MS.")
    recommended_exams: list[str] = Field(default_factory=list)
    warning_signs_detected: list[str] = Field(default_factory=list)
    rationale: str = Field(description="Justificativa clínica baseada nos dados e protocolo.")
    protocol_citations: list[str] = Field(default_factory=list)
    guardrail_adjusted: bool = Field(
        default=False,
        description="True se o nó determinístico de guardrail corrigiu o estadiamento.",
    )


class ForecastWeekPoint(BaseModel):
    """Previsão de uma semana epidemiológica futura."""

    epidemiological_week: int
    predicted_cases: float = Field(ge=0.0)
    lower_bound: float = Field(ge=0.0)
    upper_bound: float = Field(ge=0.0)
    projected_alert_level: Literal["verde", "amarelo", "laranja", "vermelho"]


class EpidemiologicalForecast(BaseModel):
    """Saída consolidada da previsão epidemiológica municipal."""

    municipality_geocode: int
    municipality_name: str
    horizon_weeks: int
    last_observed_week: int
    last_observed_cases: float
    current_rt: float | None = None
    trend: Literal["alta", "estavel", "queda"]
    predominant_serotypes: list[str] = Field(default_factory=list)
    forecast_points: list[ForecastWeekPoint] = Field(default_factory=list)
    data_source: str = Field(default="InfoDengue API")
    model_metrics: dict[str, float] = Field(default_factory=dict)


class AgentWorkflowResponse(BaseModel):
    """Resposta final unificada retornada pelo grafo LangGraph."""

    intent: IntentType
    summary: str
    clinical_assessment: ClinicalRiskAssessment | None = None
    clinical_ml_prediction: ClinicalMLPrediction | None = None
    epidemiological_forecast: EpidemiologicalForecast | None = None
    rag_sources: list[str] = Field(default_factory=list)
    graph_insights: list[str] = Field(default_factory=list)
    disclaimer: str = Field(
        default=(
            "Aviso: protótipo educacional de apoio à decisão baseado em dados públicos "
            "(SINAN/InfoDengue) e no Manual do Ministério da Saúde (6ª ed.). "
            "Não substitui avaliação médica presencial."
        )
    )
