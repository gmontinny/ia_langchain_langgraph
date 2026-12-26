# Dengue AI — LangChain, LangGraph, RAG/GraphRAG & ML em GPU

Sistema multiagente de **triagem clínica**, **previsão epidemiológica** e **apoio à decisão baseada em protocolos** para **Dengue e suas variantes (DENV-1 a DENV-4)**, construído com **LangChain**, **LangGraph**, **Qdrant**, **Neo4j**, **XGBoost (CUDA)** e **FastAPI**.

> **Aviso:** Este projeto é um protótipo educacional e de engenharia de IA baseado em dados públicos (SINAN/DATASUS, InfoDengue/Fiocruz) e no *Manual de Diagnóstico e Manejo Clínico da Dengue (6ª edição, Ministério da Saúde)*. **Não substitui avaliação médica presencial.**

---

## Principais Recursos

- **Orquestração Multiagente com LangGraph (`StateGraph`):** roteamento automático de intenção (`clinical`, `epidemiological`, `hybrid`, `knowledge`), memória de sessão (`MemorySaver`) e **ciclo de guardrail clínico determinístico** que impede subestadiamento inseguro.
- **Hybrid RAG + GraphRAG:**
  - **Qdrant (Banco Vetorial):** busca semântica em trechos do protocolo clínico do Ministério da Saúde e dicionário SINAN com *upsert* idempotente.
  - **Neo4j (Banco de Grafos):** ontologia clínica e epidemiológica relacionando sintomas (`ALRM_*`, `GRAV_*`), comorbidades, grupos clínicos (`A`, `B`, `C`, `D`), sorotipos (`DENV-1` a `DENV-4`) e alertas municipais.
- **Machine Learning Acelerado por GPU (NVIDIA CUDA):**
  - **Classificador Clínico (`XGBClassifier` em CUDA):** treinado no esquema oficial de 32 variáveis do SINAN Dengue (`CLASSI_FIN`: 10=Dengue, 11=Sinais de Alarme, 12=Dengue Grave).
  - **Previsor Epidemiológico (`XGBRegressor` em CUDA):** consome a **API oficial InfoDengue (Fiocruz/FGV)** combinando histórico semanal, `Rt`, temperatura, umidade e sazonalidade para projetar casos e níveis de alerta.
- **Multi-provedor de IA via `.env`:** alterna facilmente entre **Ollama local na GPU** (`llama3.1` / `llava`), **OpenAI** (`gpt-4o`) e **Google Gemini** (`gemini-2.5-pro`).
- **Dockerizado com suporte a GPU NVIDIA:** `Dockerfile` *multi-stage* não-root e `docker-compose.yml` orquestrando `qdrant`, `neo4j` e `dengue-ai`.

---

## Arquitetura do Fluxo (LangGraph)

```mermaid
flowchart TD
    START((Início)) --> router[router_node]
    router --> retrieval["retrieval_node (Qdrant RAG + Neo4j GraphRAG)"]
    retrieval -->|clinical / hybrid| triage["clinical_triage_node (XGBoost GPU + LLM Estruturado)"]
    retrieval -->|epidemiological| forecast["epidemiological_forecast_node (InfoDengue + XGBoost)"]
    retrieval -->|knowledge| synthesis[synthesis_node]
    triage --> guardrail["protocol_guardrail_node (Validador MS 6ª ed.)"]
    guardrail -->|inconsistência: retry| triage
    guardrail -->|hybrid validado| forecast
    guardrail -->|clinical validado| synthesis
    forecast --> synthesis
    synthesis --> END((Fim))
```

Para detalhes profundos de arquitetura, ontologia Neo4j e decisões de engenharia, consulte:
- [docs/architecture.md](docs/architecture.md) — Arquitetura, grafo LangGraph, Hybrid RAG/GraphRAG e guardrails.
- [docs/data_and_ml.md](docs/data_and_ml.md) — Datasets (SINAN, InfoDengue, MS 6ª ed.), *feature engineering* e modelos GPU.
- [docs/api_and_operations.md](docs/api_and_operations.md) — Referência da API REST, CLI, variáveis `.env`, Docker GPU e *troubleshooting*.

---

## Estrutura do Projeto

```text
ia_langchain_langgraph/
├── Dockerfile                         # Build multi-stage com PyTorch CUDA 12.4 e usuário não-root
├── docker-compose.yml                 # Orquestração: Qdrant + Neo4j 5 (APOC) + dengue-ai (GPU)
├── pyproject.toml                     # Dependências (uv), ruff e pytest
├── .env.example                       # Modelo documentado de variáveis de ambiente
├── docs/                              # Documentação técnica detalhada
│   ├── architecture.md
│   ├── data_and_ml.md
│   └── api_and_operations.md
├── data/
│   ├── knowledge_base/                # Protocolo MS 6ª ed. + Dicionário SINAN (+ PDFs extras)
│   ├── raw/                           # Cache Parquet InfoDengue + arquivos SINAN opcionais
│   └── models/                        # Artefatos treinados (clinical_classifier.json)
├── src/dengue_ai/
│   ├── config.py                      # Settings tipados via Pydantic BaseSettings
│   ├── logging_config.py              # Logging estruturado
│   ├── domain/schemas.py              # Schemas Pydantic v2 (SINAN, Grupos A-D, Forecast)
│   ├── infrastructure/
│   │   ├── llm_factory.py             # Factory OpenAI / Gemini / Ollama + Embeddings CUDA
│   │   ├── vector_store.py            # Repositório Qdrant (ingestão idempotente + busca)
│   │   └── graph_store.py             # Repositório Neo4j (constraints, ontologia, Cypher)
│   ├── data/
│   │   ├── infodengue_client.py       # Cliente HTTP InfoDengue API com retry e cache Parquet
│   │   ├── sinan_loader.py            # Parser SINAN oficial + dataset bootstrap realista
│   │   └── knowledge_seed.py          # Chunker Markdown/PDF + ontologia clínica/sorotipos
│   ├── ml/
│   │   ├── clinical_classifier.py     # XGBoost GPU para gravidade clínica (CLASSI_FIN)
│   │   └── epidemiological_forecaster.py # XGBoost GPU multi-horizonte com clima e Rt
│   ├── agents/
│   │   ├── state.py                   # DengueAgentState (TypedDict)
│   │   ├── tools.py                   # LangChain @tool wrappers reutilizáveis
│   │   ├── nodes.py                   # Nós do grafo + guardrail determinístico
│   │   └── graph.py                   # Compilação do StateGraph + MemorySaver
│   ├── api/app.py                     # API REST FastAPI (/health, /ingest, /train, /forecast, /ask)
│   └── cli.py                         # CLI interativa com Typer + Rich
└── tests/                             # Suíte de testes unitários e de integração (pytest)
```

---

## Uso de GPU (RTX 3060 12 GB)

| Componente | Modelo / Motor | Aceleração | Uso aproximado de VRAM |
| :--- | :--- | :--- | :--- |
| **Embeddings (RAG)** | `intfloat/multilingual-e5-base` (ou `nomic-embed-text` no Ollama) | PyTorch CUDA (`HF_DEVICE=cuda`) | ~1,1 GB |
| **Classificador Clínico** | `XGBClassifier` (`tree_method="hist"`) | CUDA (`device="cuda"`) | < 0,5 GB |
| **Previsor Epidemiológico** | `XGBRegressor` (`tree_method="hist"`) | CUDA (`device="cuda"`) | < 0,5 GB |
| **LLM Local (Ollama)** | `llama3.1` (texto/JSON) / `llava` (visão) | Ollama GPU no host | ~4,9 GB |

> Todos os componentes ML/embeddings possuem **fallback automático para CPU** caso rode em ambiente sem GPU.

---

## Início Rápido

### 1. Configurar variáveis de ambiente
Copie `.env.example` para `.env` (caso ainda não exista) e ajuste o provedor desejado (`llama`, `openai` ou `gemini`):

```powershell
Copy-Item .env.example .env
```

### 2. Opção A — Subir toda a stack via Docker Compose (GPU)
Requer Docker com **NVIDIA Container Toolkit** (no Windows, Docker Desktop com backend WSL2 habilitado):

```powershell
docker compose up -d --build
```

Serviços expostos:
- **FastAPI (Swagger UI):** `http://localhost:8000/docs`
- **Qdrant Dashboard:** `http://localhost:6333/dashboard`
- **Neo4j Browser:** `http://localhost:7474` (usuário `neo4j` / senha `password123`)

### 3. Opção B — Desenvolvimento Local com `uv`

```powershell
# Instalar dependências (com PyTorch CUDA 12.4 e ferramentas dev)
uv sync --extra dev

# 1. Subir apenas Qdrant e Neo4j no Docker
docker compose up -d qdrant neo4j

# 2. Verificar GPU, Qdrant, Neo4j e LLM
uv run dengue-ai check-gpu

# 3. Popular Qdrant (vetores) e Neo4j (ontologia clínica e sorotipos)
uv run dengue-ai ingest

# 4. Treinar o classificador clínico XGBoost em GPU
uv run dengue-ai train

# 5. Pesquisar códigos IBGE de qualquer cidade e rodar previsão por nome + UF
uv run dengue-ai municipios --uf MG --busca belo
uv run dengue-ai forecast --cidade "Belo Horizonte" --uf MG --horizon 4

# 6. Executar consulta completa no grafo LangGraph
uv run dengue-ai ask "Qual a conduta para dengue com sinais de alarme e tendência em Belo Horizonte?"
```

---

## Exemplo de Chamada à API (`POST /ask`)

Consulta **híbrida** (triagem clínica + previsão epidemiológica do Rio de Janeiro `3304557`):

```powershell
$body = @{
  query = "Avalie o risco clínico desta paciente e a tendência de dengue no Rio de Janeiro."
  municipality_geocode = 3304557
  horizon_weeks = 4
  patient_data = @{
    age_years = 67
    sex = "F"
    days_of_symptoms = 4
    fever = $true
    myalgia = $true
    diabetes = $true
    alarm_abdominal_pain = $true
    alarm_persistent_vomiting = $true
    suspected_serotype = "DENV-3"
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri "http://localhost:8000/ask" -Method Post -ContentType "application/json" -Body $body
```

---

## Como Plugar Dados Reais (SINAN + PDFs Oficiais)

1. **SINAN Dengue (OpenDataSUS):** salve um recorte `.parquet` ou `.csv` contendo `sinan` no nome em `data/raw/` (ex.: `data/raw/sinan_dengue_sp_2024.parquet`) e execute `uv run dengue-ai train` (ou `POST /train`). O loader decodifica automaticamente `NU_IDADE_N`, `CS_GESTANT`, variáveis binárias `1/2/9`, `SOROTIPO` e `CLASSI_FIN`.
2. **Protocolos e Boletins em PDF:** adicione PDFs oficiais (como o *Manual de Diagnóstico e Manejo Clínico da Dengue — 6ª ed.* ou notas técnicas de sorotipos) em `data/knowledge_base/` e execute `uv run dengue-ai ingest` (ou `POST /ingest`).

---

## Qualidade de Código e Testes

```powershell
# Formatação e análise estática
uv run ruff format --check src tests
uv run ruff check src tests

# Suíte de testes unitários e de integração
uv run pytest -v
```
