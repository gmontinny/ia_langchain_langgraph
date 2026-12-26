# Guia de Operação, API REST, CLI e Docker GPU

---

## 1. Referência de Variáveis de Ambiente (`.env`)

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `VLM_PROVIDER` | `llama` | Provedor ativo de LLM: `llama`, `openai` ou `gemini`. |
| `LLAMA_MODEL` | `llava` | Modelo VLM no Ollama. Se começar com `llava`, o texto usa `LLM_LOCAL_MODEL` ou `llama3.1`. |
| `LLM_LOCAL_MODEL` | *(auto)* | Modelo textual explícito no Ollama (ex.: `llama3.1`, `gemma3`). |
| `LLAMA_BASE_URL` | `http://localhost:11434` | URL do Ollama (dentro do Docker Compose é sobrescrita para `http://host.docker.internal:11434`). |
| `VLM_OPENAI_MODEL` / `OPENAI_API_KEY` | `gpt-4o` | Modelo e chave OpenAI (quando `VLM_PROVIDER=openai`). |
| `VLM_GEMINI_MODEL` / `GEMINI_API_KEY` | `gemini-2.5-pro` | Modelo e chave Google Gemini (quando `VLM_PROVIDER=gemini`). |
| `HF_DEVICE` | `cuda` | Dispositivo PyTorch/XGBoost (`cuda` ou `cpu`). |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` (roda em CUDA local) ou `ollama` (`nomic-embed-text`). |
| `HF_EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | Modelo Hugging Face de embeddings. |
| `QDRANT_URL` / `QDRANT_COLLECTION` | `http://localhost:6333` / `dengue_protocols_v1` | Endpoint e coleção do Qdrant. |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | `bolt://localhost:7687` / `neo4j` / `password123` | Credenciais do Neo4j. |
| `DEFAULT_MUNICIPALITY_GEOCODE` | `3550308` | Código IBGE padrão (São Paulo/SP). |

---

## 2. Referência da API REST (FastAPI)

Subindo via Docker Compose ou `uv run uvicorn dengue_ai.api.app:app --reload`:
Documentação interativa disponível em `http://localhost:8000/docs`.

### `GET /health`
Verifica status da API, dispositivo de computação (`cuda`/`cpu`), provedor LLM ativo e conectividade com Qdrant e Neo4j.

### `GET /ufs`
Lista as **27 Unidades Federativas do Brasil** (com filtro opcional `?regiao=Sudeste`).

### `GET /municipios`
Pesquisa qualquer um dos **5.570 municípios brasileiros** na API oficial do IBGE (com cache local), filtrando por `?uf=MG&busca=belo&limite=50` e retornando `geocode`, `nome`, `uf` e `uf_nome`.

### `GET /municipios/{geocode}`
Consulta o nome oficial e a UF correspondentes a um código IBGE de 7 dígitos (ex.: `GET /municipios/3106200` $\rightarrow$ Belo Horizonte/MG).

### `POST /ingest`
Executa ingestão idempotente dos documentos de `data/knowledge_base/` no Qdrant (com embeddings em GPU) e popula a ontologia clínica/sorotipos no Neo4j.

### `POST /train`
Treina o classificador clínico `XGBClassifier` em GPU usando o dataset SINAN em `data/raw/` (ou bootstrap) e salva o artefato em `data/models/`.

### `POST /forecast`
Executa previsão epidemiológica municipal via API InfoDengue + `XGBRegressor`. Aceita **`municipality_name` + `uf`** (sem precisar decorar código IBGE) ou `municipality_geocode`:

```json
{
  "municipality_name": "Belo Horizonte",
  "uf": "MG",
  "horizon_weeks": 4
}
```

### `POST /ask`
Executa o grafo LangGraph completo (roteador $\rightarrow$ Hybrid RAG/GraphRAG $\rightarrow$ Triagem ML + Guardrail cíclico $\rightarrow$ Previsão $\rightarrow$ Síntese). Aceita `municipality_name` + `uf`, `municipality_geocode` ou detecção direta pela `query`:

```json
{
  "query": "Paciente com febre, dor abdominal intensa e vômitos persistentes em Belo Horizonte. Qual o grupo e a tendência local?",
  "municipality_name": "Belo Horizonte",
  "uf": "MG",
  "horizon_weeks": 4,
  "thread_id": "sessao-001",
  "patient_data": {
    "age_years": 54,
    "sex": "M",
    "days_of_symptoms": 4,
    "fever": true,
    "alarm_abdominal_pain": true,
    "alarm_persistent_vomiting": true,
    "suspected_serotype": "DENV-2"
  }
}
```

---

## 3. Referência da CLI (`dengue-ai`)

```powershell
# Diagnóstico de GPU, Qdrant, Neo4j e LLM
uv run dengue-ai check-gpu

# Vetorizar base no Qdrant e popular grafo no Neo4j
uv run dengue-ai ingest

# Treinar classificador clínico XGBoost (GPU)
uv run dengue-ai train

# Previsão epidemiológica municipal
uv run dengue-ai forecast --geocode 3304557 --horizon 4

# Consulta no LangGraph (use --no-llm para testar sem chamar o LLM)
uv run dengue-ai ask "Diferença entre Grupo B e Grupo C na dengue?"
uv run dengue-ai ask "Previsão para Salvador" --geocode 2927408 --no-llm
```

---

## 4. Docker com GPU e Troubleshooting

### Verificar GPU dentro do Docker
```powershell
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

### Problemas Comuns
1. **Container `dengue-ai` não consegue acessar o Ollama do host Windows:**
   - Certifique-se de que o Ollama está escutando na rede local definindo `OLLAMA_HOST=0.0.0.0:11434` nas variáveis de ambiente do Windows e reiniciando o Ollama.
2. **VRAM cheia (12 GB) ao rodar Ollama + Embeddings HuggingFace juntos:**
   - `llama3.1` (~4,9 GB) + `multilingual-e5-base` (~1,1 GB) + XGBoost (< 0,5 GB) consomem ~6,5 GB (cabe com folga na RTX 3060 12 GB).
   - Se usar modelos Ollama maiores (ex.: 12 GB), altere `EMBEDDING_PROVIDER=ollama` (`nomic-embed-text`, ~274 MB) ou `HF_DEVICE=cpu` para os embeddings.
3. **Neo4j demora para ficar `healthy` na primeira subida:**
   - Na inicialização inicial, o Neo4j baixa/carrega o plugin APOC (~20–40 s). O `docker-compose.yml` já aguarda o `condition: service_healthy` antes de iniciar `dengue-ai`.
