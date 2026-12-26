"""Modelos de domínio tipados (Pydantic v2) alinhados ao SINAN e ao Manual do MS (6ª ed.)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ClinicalGroup(StrEnum):
    """Estadiamento clínico oficial do Ministério da Saúde (6ª ed., 2024)."""

    A = "A"  # Azul — ambulatorial, sem alarme/comorbidade/sangramento
    B = "B"  # Verde — sangramento de pele / prova do laço+ / comorbidade / risco social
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
    """Intenção identificada pelo nó roteador do grafo LangGraph."""

    CLINICAL = "clinical"
    EPIDEMIOLOGICAL = "epidemiological"
    HYBRID = "hybrid"
    KNOWLEDGE = "knowledge"


class UFInfo(BaseModel):
    """Unidade Federativa do Brasil conforme tabela oficial do IBGE."""

    model_config = ConfigDict(title="Unidade Federativa (UF)")

    id: int = Field(description="Código numérico IBGE da UF (ex.: 31 para Minas Gerais).")
    sigla: str = Field(description="Sigla oficial da UF com 2 letras (ex.: MG, SP, RJ).")
    nome: str = Field(description="Nome completo do estado ou Distrito Federal.")
    regiao: str = Field(
        description="Grande região do Brasil (Norte, Nordeste, Centro-Oeste, Sudeste ou Sul)."
    )


class MunicipalityInfo(BaseModel):
    """Município brasileiro com código IBGE de 7 dígitos compatível com InfoDengue e SINAN."""

    model_config = ConfigDict(title="Município Brasileiro (IBGE)")

    geocode: int = Field(
        description="Código IBGE de 7 dígitos do município (ex.: 3106200 para Belo Horizonte)."
    )
    nome: str = Field(description="Nome oficial do município (ex.: Belo Horizonte).")
    uf: str = Field(description="Sigla da Unidade Federativa (ex.: MG).")
    uf_nome: str = Field(description="Nome completo da Unidade Federativa (ex.: Minas Gerais).")


class PatientClinicalInput(BaseModel):
    """Dados clínicos estruturados do paciente compatíveis com o dicionário SINAN Dengue."""

    model_config = ConfigDict(
        title="Dados Clínicos do Paciente (SINAN)",
        json_schema_extra={
            "examples": [
                {
                    "age_years": 67,
                    "sex": "F",
                    "days_of_symptoms": 4,
                    "pregnant": False,
                    "municipality_geocode": 3550308,
                    "suspected_serotype": "DENV-3",
                    "fever": True,
                    "myalgia": True,
                    "headache": True,
                    "diabetes": True,
                    "alarm_abdominal_pain": True,
                    "alarm_persistent_vomiting": True,
                }
            ]
        },
    )

    age_years: int = Field(
        ...,
        ge=0,
        le=120,
        description="Idade do paciente em anos completos (menores de 2 e maiores/iguais a 65 anos elevam o risco).",
    )
    sex: Literal["M", "F", "I"] = Field(
        default="I",
        description="Sexo biológico conforme SINAN: M (Masculino), F (Feminino) ou I (Ignorado).",
    )
    days_of_symptoms: int = Field(
        default=3,
        ge=0,
        le=30,
        description="Dias decorridos desde o início dos sintomas (fase crítica costuma ocorrer entre o 3º e 7º dia).",
    )
    pregnant: bool = Field(
        default=False,
        description="Indica se a paciente é gestante (CS_GESTANT — critério mínimo para Grupo B).",
    )
    municipality_geocode: int | None = Field(
        default=None,
        description="Código IBGE de 7 dígitos do município de residência/atendimento (ex.: 3550308 para São Paulo).",
    )
    suspected_serotype: Serotype = Field(
        default=Serotype.UNKNOWN,
        description="Sorotipo viral confirmado ou suspeito na região (DENV-1 a DENV-4 ou DESCONHECIDO).",
    )

    # Sintomas clássicos (SINAN)
    fever: bool = Field(default=True, description="FEBRE — febre usualmente entre 2 e 7 dias.")
    myalgia: bool = Field(default=False, description="MIALGIA — dor muscular.")
    headache: bool = Field(default=False, description="CEFALEIA — dor de cabeça.")
    rash: bool = Field(default=False, description="EXANTEMA — manchas avermelhadas na pele.")
    vomiting: bool = Field(default=False, description="VOMITO — episódios isolados de vômito.")
    nausea: bool = Field(default=False, description="NAUSEA — enjoo.")
    retro_orbital_pain: bool = Field(default=False, description="DOR_RETRO — dor atrás dos olhos.")
    arthralgia: bool = Field(default=False, description="ARTRALGIA — dor articular.")
    petechiae: bool = Field(
        default=False,
        description="PETEQUIA_N — petéquias ou sangramento espontâneo de pele (critério mínimo Grupo B).",
    )
    tourniquet_test_positive: bool = Field(
        default=False,
        description="LACO — Prova do Laço positiva (critério mínimo Grupo B).",
    )
    leukopenia: bool = Field(default=False, description="LEUCOPENIA — redução de leucócitos no hemograma.")

    # Comorbidades / condições especiais (Grupo B)
    diabetes: bool = Field(default=False, description="DIABETES — diabetes mellitus.")
    hypertension: bool = Field(default=False, description="HIPERTENSA — hipertensão arterial sistêmica.")
    hematologic_disease: bool = Field(
        default=False,
        description="HEMATOLOG — doença hematológica crônica (ex.: anemia falciforme).",
    )
    hepatopathy: bool = Field(default=False, description="HEPATOPAT — hepatopatia crônica.")
    chronic_kidney_disease: bool = Field(default=False, description="RENAL — doença renal crônica.")
    autoimmune_disease: bool = Field(default=False, description="AUTO_IMUNE — doença autoimune.")

    # Sinais de Alarme (Grupo C — ALRM_*)
    alarm_abdominal_pain: bool = Field(
        default=False,
        description="ALRM_ABDOM — dor abdominal intensa (referida ou à palpação) e contínua.",
    )
    alarm_persistent_vomiting: bool = Field(
        default=False,
        description="ALRM_VOM — vômitos persistentes.",
    )
    alarm_postural_hypotension: bool = Field(
        default=False,
        description="ALRM_HIPOT — hipotensão postural e/ou lipotimia.",
    )
    alarm_mucosal_bleeding: bool = Field(
        default=False,
        description="ALRM_SANG — sangramento de mucosas (gengivorragia, epistaxe, etc.).",
    )
    alarm_lethargy_irritability: bool = Field(
        default=False,
        description="ALRM_LETAR — letargia e/ou irritabilidade.",
    )
    alarm_hepatomegaly: bool = Field(
        default=False,
        description="ALRM_HEPAT — hepatomegalia maior que 2 cm abaixo do rebordo costal.",
    )
    alarm_fluid_accumulation: bool = Field(
        default=False,
        description="ALRM_LIQ — acúmulo de líquidos (ascite, derrame pleural ou pericárdico).",
    )
    alarm_hematocrit_rise: bool = Field(
        default=False,
        description="ALRM_HEMAT — aumento progressivo do hematócrito.",
    )

    # Sinais de Gravidade (Grupo D — GRAV_*)
    severe_shock: bool = Field(
        default=False,
        description="GRAV_HIPOT — sinais de choque (pulso débil, extremidades frias, PA convergente <= 20 mmHg).",
    )
    severe_bleeding: bool = Field(
        default=False,
        description="GRAV_SANG — hemorragia grave (hematêmese, melena, metrorragia volumosa ou SNC).",
    )
    severe_organ_dysfunction: bool = Field(
        default=False,
        description="GRAV_ORGAO — disfunção grave de órgãos (miocardite, encefalite, AST/ALT > 1000 UI/L).",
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

    model_config = ConfigDict(title="Predição do Classificador ML Clínico")

    predicted_class_code: int = Field(
        description="Código SINAN previsto: 10 (Dengue), 11 (Sinais de Alarme) ou 12 (Dengue Grave)."
    )
    predicted_label: str = Field(description="Descrição textual da classe prevista pelo modelo.")
    probabilities: dict[str, float] = Field(
        description="Distribuição de probabilidades estimadas para cada classe clínica."
    )
    top_risk_factors: list[str] = Field(
        default_factory=list,
        description="Principais variáveis ativas no paciente ordenadas pelo peso no modelo XGBoost.",
    )
    device_used: str = Field(
        default="cpu",
        description="Dispositivo de hardware utilizado no treinamento do classificador (cuda ou cpu).",
    )


class ClinicalRiskAssessment(BaseModel):
    """Resultado estruturado da classificação clínica e conduta recomendada."""

    model_config = ConfigDict(title="Avaliação e Estadiamento Clínico (Grupos A–D)")

    clinical_group: ClinicalGroup = Field(
        description="Grupo clínico oficial do Ministério da Saúde: A, B, C ou D."
    )
    triage_color: Literal["Azul", "Verde", "Amarelo", "Vermelho"] = Field(
        description="Cor de classificação de risco correspondente ao grupo clínico."
    )
    care_setting: str = Field(
        description="Local de atendimento recomendado (Ambulatorial, Observação/Hemograma, Enfermaria ou UTI)."
    )
    hydration_plan: str = Field(
        description="Plano de hidratação oral ou venosa conforme Manual do MS (6ª ed.)."
    )
    recommended_exams: list[str] = Field(
        default_factory=list,
        description="Lista de exames laboratoriais e complementares recomendados para o grupo.",
    )
    warning_signs_detected: list[str] = Field(
        default_factory=list,
        description="Sinais de alarme ou de gravidade identificados nos dados do paciente.",
    )
    rationale: str = Field(
        description="Justificativa clínica detalhada integrando sintomas, ML e protocolo oficial."
    )
    protocol_citations: list[str] = Field(
        default_factory=list,
        description="Fontes documentais utilizadas via RAG para embasar a conduta.",
    )
    guardrail_adjusted: bool = Field(
        default=False,
        description="Indica se o nó determinístico de guardrail corrigiu o estadiamento para evitar subestadiamento inseguro.",
    )


class ForecastWeekPoint(BaseModel):
    """Previsão de casos e nível de alerta para uma semana epidemiológica futura."""

    model_config = ConfigDict(title="Ponto de Previsão Semanal")

    epidemiological_week: int = Field(
        description="Semana epidemiológica prevista no formato AAAASS (ex.: 202601)."
    )
    predicted_cases: float = Field(ge=0.0, description="Número estimado de casos de dengue na semana.")
    lower_bound: float = Field(ge=0.0, description="Limite inferior do intervalo de confiança.")
    upper_bound: float = Field(ge=0.0, description="Limite superior do intervalo de confiança.")
    projected_alert_level: Literal["verde", "amarelo", "laranja", "vermelho"] = Field(
        description="Nível de alerta projetado conforme distribuição histórica do município."
    )


class EpidemiologicalForecast(BaseModel):
    """Saída consolidada da previsão epidemiológica municipal."""

    model_config = ConfigDict(title="Previsão Epidemiológica Municipal")

    municipality_geocode: int = Field(description="Código IBGE de 7 dígitos do município analisado.")
    municipality_name: str = Field(description="Nome do município e Unidade Federativa (ex.: São Paulo/SP).")
    horizon_weeks: int = Field(description="Quantidade de semanas futuras projetadas.")
    last_observed_week: int = Field(description="Última semana epidemiológica disponível na série histórica.")
    last_observed_cases: float = Field(description="Casos estimados na última semana observada.")
    current_rt: float | None = Field(
        default=None,
        description="Número reprodutivo efetivo (Rt) mais recente (> 1 indica expansão da transmissão).",
    )
    trend: Literal["alta", "estavel", "queda"] = Field(
        description="Tendência projetada para o horizonte em relação à última semana observada."
    )
    predominant_serotypes: list[str] = Field(
        default_factory=list,
        description="Sorotipos predominantes associados ao monitoramento regional.",
    )
    forecast_points: list[ForecastWeekPoint] = Field(
        default_factory=list,
        description="Série prevista semana a semana com intervalos de confiança e nível de alerta.",
    )
    data_source: str = Field(
        default="InfoDengue API",
        description="Origem dos dados epidemiológicos e climáticos utilizados.",
    )
    model_metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Métricas de validação cronológica fora da amostra (val_mae e val_mape_pct).",
    )


class AgentWorkflowResponse(BaseModel):
    """Resposta unificada consolidada pelo grafo multiagente LangGraph."""

    model_config = ConfigDict(title="Resposta Consolidada do Grafo LangGraph")

    intent: IntentType = Field(
        description="Intenção roteada pelo grafo: clinical, epidemiological, hybrid ou knowledge."
    )
    summary: str = Field(
        description="Síntese final em português integrando triagem clínica, previsão e protocolo."
    )
    clinical_assessment: ClinicalRiskAssessment | None = Field(
        default=None,
        description="Estadiamento clínico nos Grupos A–D e conduta (quando aplicável).",
    )
    clinical_ml_prediction: ClinicalMLPrediction | None = Field(
        default=None,
        description="Probabilidades e fatores de risco do classificador XGBoost (quando aplicável).",
    )
    epidemiological_forecast: EpidemiologicalForecast | None = Field(
        default=None,
        description="Projeção epidemiológica semanal do município (quando aplicável).",
    )
    rag_sources: list[str] = Field(
        default_factory=list,
        description="Documentos consultados na base vetorial Qdrant (RAG).",
    )
    graph_insights: list[str] = Field(
        default_factory=list,
        description="Relações clínicas, de sorotipos e municipais recuperadas no grafo Neo4j (GraphRAG).",
    )
    disclaimer: str = Field(
        default=(
            "Aviso: protótipo educacional de apoio à decisão baseado em dados públicos "
            "(SINAN/InfoDengue) e no Manual do Ministério da Saúde (6ª ed.). "
            "Não substitui avaliação médica presencial."
        ),
        description="Aviso legal e clínico sobre o escopo educacional da ferramenta.",
    )
