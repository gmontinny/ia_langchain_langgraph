# Arquitetura do Sistema — Dengue AI

Este documento detalha a arquitetura de software, o fluxo do grafo **LangGraph**, a estratégia de **Hybrid RAG + GraphRAG** e os mecanismos de **guardrail clínico**.

---

## 1. Camadas e Boas Práticas de Engenharia

O código em `src/dengue_ai/` segue separação clara de responsabilidades (*Clean Architecture* / princípios SOLID):

| Camada | Pacote | Responsabilidade |
| :--- | :--- | :--- |
| **Configuração** | `dengue_ai.config` | Carregamento tipado via `pydantic-settings`, segredos isolados em `SecretStr` e resolução dinâmica de GPU (`cuda` vs `cpu`). |
| **Domínio** | `dengue_ai.domain` | Contratos Pydantic v2 (`PatientClinicalInput`, `ClinicalRiskAssessment`, `EpidemiologicalForecast`, `AgentWorkflowResponse`) e regras determinísticas de risco mínimo (`minimum_protocol_group`). |
| **Infraestrutura** | `dengue_ai.infrastructure` | Adaptadores de I/O externo: `llm_factory`, `QdrantVectorRepository` e `Neo4jGraphRepository`. |
| **Dados** | `dengue_ai.data` | Cliente HTTP com retry e cache Parquet para InfoDengue, normalização do esquema SINAN e ingestão de documentos Markdown/PDF. |
| **Machine Learning** | `dengue_ai.ml` | Modelos `XGBClassifier` e `XGBRegressor` acelerados em GPU (CUDA) com fallback automático para CPU. |
| **Agentes (LangGraph)** | `dengue_ai.agents` | Estado tipado (`DengueAgentState`), `@tool` wrappers, nós modulares com injeção de dependência e compilação do `StateGraph`. |
| **Interfaces** | `dengue_ai.api`, `dengue_ai.cli` | API REST FastAPI (com `ServiceContainer` injetável para testes) e CLI interativa Typer/Rich. |

---

## 2. Estado e Nós do LangGraph

O grafo compilado em `src/dengue_ai/agents/graph.py` utiliza `DengueAgentState` e persistência em memória via `MemorySaver` (permitindo conversas por `thread_id`):

1. **`router_node`**
   - Analisa a pergunta em linguagem natural, a presença de `patient_data` e o código IBGE (`municipality_geocode`, inferindo capitais brasileiras citadas no texto).
   - Define o `IntentType`:
     - `clinical`: apenas triagem/classificação de paciente;
     - `epidemiological`: apenas previsão/tendência municipal;
     - `hybrid`: paciente + contexto epidemiológico municipal;
     - `knowledge`: dúvidas gerais sobre protocolos, manejo ou sorotipos.
2. **`retrieval_node` (Hybrid RAG + GraphRAG)**
   - **Qdrant:** busca os `top_k` trechos mais relevantes do protocolo clínico e dicionário SINAN.
   - **Neo4j:** executa consultas Cypher a partir das colunas SINAN ativas no paciente, sorotipo suspeito e código IBGE do município.
   - **Resiliência:** se Qdrant ou Neo4j estiverem offline, registra aviso e faz *fallback* controlado para a base local em `data/knowledge_base/` e ontologia em memória.
3. **`clinical_triage_node`**
   - Executa o classificador **XGBoost GPU** (`ClinicalSeverityClassifier`) para estimar probabilidades de `CLASSI_FIN` (`10`, `11`, `12`) e principais fatores de risco.
   - Invoca o LLM configurado com `with_structured_output(ClinicalRiskAssessment)` recebendo paciente + ML + RAG + GraphRAG + eventuais erros de validação da iteração anterior.
4. **`protocol_guardrail_node` (Ciclo Condicional de Segurança)**
   - Valida deterministicamente o estadiamento segundo o Manual do MS (6ª ed.):
     - Presença de `GRAV_*` $\implies$ mínimo **Grupo D (Vermelho)**;
     - Presença de `ALRM_*` $\implies$ mínimo **Grupo C (Amarelo)**;
     - Presença de petéquias, prova do laço positiva, gestação, idade `< 2` ou `>= 65`, ou comorbidades $\implies$ mínimo **Grupo B (Verde)**;
     - Verifica consistência entre grupo e cor de triagem (`A->Azul`, `B->Verde`, `C->Amarelo`, `D->Vermelho`).
   - Se detectar violação e `retry_count < 2`, retorna a aresta condicional para `clinical_triage_node` com feedback corretivo explícito.
   - Se a violação persistir após 2 tentativas, aplica *override* determinístico seguro (`guardrail_adjusted=True`), garantindo que nenhum caso crítico seja subestadiado.
5. **`epidemiological_forecast_node`**
   - Executa o `EpidemiologicalForecaster` para o município alvo.
   - Atualiza o nó `(:Municipality)` e as relações `[:CIRCULATES_SEROTYPE]` no Neo4j com o snapshot epidemiológico mais recente.
6. **`synthesis_node`**
   - Consolida triagem clínica, probabilidades ML, previsão semanal, fontes RAG e insights do grafo Neo4j no objeto final `AgentWorkflowResponse`.

---

## 3. Modelo de Dados do Grafo (Neo4j)

```mermaid
erDiagram
    Symptom ||--o{ ClinicalGroup : INDICATES_GROUP
    Comorbidity ||--o{ ClinicalGroup : REQUIRES_MINIMUM_GROUP
    Municipality ||--o{ Serotype : CIRCULATES_SEROTYPE

    ClinicalGroup {
        string code PK
        string color
        string care_setting
        string hydration
    }
    Symptom {
        string sinan_col PK
        string name
        string severity_tier
    }
    Comorbidity {
        string sinan_col PK
        string name
    }
    Serotype {
        string code PK
        string genotypes
        string secondary_infection_risk
    }
    Municipality {
        int geocode PK
        string name
        string uf
        int last_week
        float current_rt
        string alert_level
    }
```

### Exemplo de Consulta Cypher no Neo4j Browser (`http://localhost:7474`)

```cypher
MATCH (n)-[r]->(m)
RETURN n, r, m
LIMIT 50;
```

---

## 4. Estratégia de Vetorização (Qdrant)

- **Modelo padrão:** `intfloat/multilingual-e5-base` (768 dimensões, excelente suporte a português clínico) executando via PyTorch CUDA (`HF_DEVICE=cuda`).
- **Alternativa via Ollama:** `nomic-embed-text` configurando `EMBEDDING_PROVIDER=ollama`.
- **Idempotência:** cada chunk gera um UUID determinístico via SHA-256 de `source::page_content`, permitindo reexecutar `dengue-ai ingest` quantas vezes quiser sem duplicar vetores.
