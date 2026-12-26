# Dengue AI: Inteligência Artificial Multiagente para Triagem Clínica e Vigilância Epidemiológica

**Autor:** Giovanny Montinny  
**Área:** Engenharia de IA aplicada à Saúde Pública  
**Tecnologias:** LangChain · LangGraph · XGBoost CUDA · Qdrant · Neo4j · FastAPI

---

## Prefácio: Uma Trajetória na Vigilância em Saúde

Antes de falar de código, é preciso falar de contexto. Durante anos trabalhando na vigilância em saúde em Cuiabá/MT — passando pela Vigilância Sanitária, Epidemiológica e Zoonoses — ficou evidente uma realidade que qualquer profissional da área conhece bem: a informação existe, os protocolos existem, os dados existem. O que falta, quase sempre, é a capacidade de conectar tudo isso no momento certo, para a pessoa certa, com a velocidade que uma emergência epidemiológica exige.

Sistemas foram construídos ao longo dessa trajetória. Alguns foram adotados e fizeram diferença. Outros, por razões que vão desde resistência institucional até falta de infraestrutura, nunca saíram da gaveta. Essa experiência acumulada — de quem preencheu fichas SINAN, acompanhou surtos de dengue no verão mato-grossense, entendeu o peso de uma notificação mal classificada — é o que fundamenta cada decisão de arquitetura deste projeto.

O **Dengue AI** não nasceu de um laboratório acadêmico desconectado da realidade. Nasceu da frustração produtiva de quem sabe que a tecnologia pode fazer mais pela saúde pública brasileira.

---

## 1. O Problema: Por Que Dengue e Por Que Agora

A dengue é endêmica no Brasil. Com quatro sorotipos circulantes (DENV-1 a DENV-4), o país enfrenta epidemias cíclicas que sobrecarregam o sistema de saúde, especialmente nas regiões Centro-Oeste e Norte, onde Cuiabá/MT historicamente registra altas incidências durante o período chuvoso.

O desafio clínico central é a **classificação de risco**. O Manual de Diagnóstico e Manejo Clínico da Dengue do Ministério da Saúde (6ª edição, 2024) define quatro grupos:

| Grupo | Cor | Conduta |
|:------|:----|:--------|
| A | Azul | Ambulatorial, hidratação oral domiciliar |
| B | Verde | Observação em unidade de saúde + hemograma |
| C | Amarelo | Internação hospitalar, hidratação venosa imediata |
| D | Vermelho | UTI, expansão volêmica urgente |

Um erro de classificação — colocar um paciente Grupo C como Grupo A — pode ser fatal. E esse erro acontece, especialmente em unidades de saúde sobrecarregadas, com profissionais exaustos, sem acesso rápido ao protocolo completo.

Paralelamente, o desafio epidemiológico é a **antecipação**. Saber que um município está entrando em tendência de alta duas ou três semanas antes do pico permite mobilizar recursos, abrir leitos, intensificar o controle vetorial. A API InfoDengue (Fiocruz/FGV) fornece dados semanais com número reprodutivo efetivo (Rt), temperatura e umidade — exatamente o que um modelo preditivo precisa.

O Dengue AI ataca os dois problemas simultaneamente, com uma arquitetura que integra linguagem natural, machine learning em GPU e bases de conhecimento estruturadas.

---

## 2. Visão Geral da Arquitetura

O sistema é construído sobre quatro pilares tecnológicos que se complementam:

```
Pergunta em linguagem natural
         │
         ▼
   [LangGraph StateGraph]
         │
    ┌────┴────┐
    │ Router  │ ← classifica intenção: clinical / epidemiological / hybrid / knowledge
    └────┬────┘
         │
    ┌────┴────────────────────────────┐
    │ Retrieval (Hybrid RAG + GraphRAG)│
    │  ├── Qdrant (busca semântica)    │
    │  └── Neo4j (ontologia clínica)   │
    └────┬────────────────────────────┘
         │
    ┌────┴──────────────────────────────────┐
    │  clinical_triage_node                  │
    │  ├── XGBoost GPU (CLASSI_FIN)          │
    │  └── LLM com structured output         │
    └────┬──────────────────────────────────┘
         │
    ┌────┴──────────────────────────────────┐
    │  protocol_guardrail_node               │
    │  └── Validação determinística MS 6ª ed │
    │       (ciclo de retry até 2x)          │
    └────┬──────────────────────────────────┘
         │
    ┌────┴──────────────────────────────────┐
    │  epidemiological_forecast_node         │
    │  ├── InfoDengue API (Fiocruz)          │
    │  └── XGBoost Regressor GPU             │
    └────┬──────────────────────────────────┘
         │
    ┌────┴──────────────────────────────────┐
    │  synthesis_node                        │
    │  └── Resposta consolidada em português │
    └───────────────────────────────────────┘
```

---

## 3. LangChain: A Fundação da Cadeia de Raciocínio

### O que é LangChain

LangChain é um framework open-source para construção de aplicações baseadas em modelos de linguagem (LLMs). Sua proposta central é fornecer abstrações reutilizáveis — chamadas de **chains** (cadeias) — que conectam LLMs a fontes de dados externas, ferramentas e memória de forma composável.

No Dengue AI, o LangChain é usado em três frentes principais:

### 3.1 Abstração Multi-Provedor de LLM

O projeto precisa funcionar tanto em ambiente de desenvolvimento local (sem custo de API) quanto em produção com modelos de ponta. O LangChain resolve isso com uma interface unificada `BaseChatModel`:

```python
# src/dengue_ai/infrastructure/llm_factory.py

def build_chat_model(settings, provider=None, temperature=0.1) -> BaseChatModel:
    if active_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o", ...)

    if active_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model="gemini-2.5-pro", ...)

    if active_provider == "llama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model="llama3.1", base_url="http://localhost:11434", ...)
```

Trocar de `llama3.1` para `gpt-4o` é uma linha no `.env`. O restante do sistema não muda. Isso é crítico em projetos de saúde pública, onde o orçamento disponível varia enormemente entre municípios e estados.

### 3.2 Structured Output para Triagem Clínica

O recurso mais importante do LangChain neste projeto é o `with_structured_output`. Em vez de receber texto livre do LLM e tentar parsear, o sistema força o modelo a retornar um objeto Pydantic validado:

```python
structured_llm = self._llm.with_structured_output(ClinicalRiskAssessment)
result = structured_llm.invoke(messages)
# result é garantidamente um ClinicalRiskAssessment válido
```

O schema `ClinicalRiskAssessment` define campos obrigatórios como `clinical_group` (A/B/C/D), `triage_color`, `hydration_plan` e `recommended_exams`. O LLM não pode "inventar" um formato — ele precisa preencher exatamente esses campos. Isso é fundamental em aplicações clínicas onde a saída precisa ser processável por sistemas downstream.

### 3.3 Embeddings em GPU para RAG

O LangChain também abstrai a camada de embeddings, permitindo usar modelos Hugging Face diretamente na GPU:

```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-base",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
)
```

O modelo `multilingual-e5-base` foi escolhido por seu excelente desempenho em português clínico, gerando vetores de 768 dimensões que capturam semântica médica com precisão.

---

## 4. LangGraph: Orquestração Multiagente com Estado

### Por que LangGraph e não uma Chain simples

Uma chain LangChain tradicional é linear: entrada → processamento → saída. Para o Dengue AI, isso é insuficiente. O sistema precisa:

1. **Tomar decisões de roteamento** baseadas no tipo de consulta
2. **Executar nós em paralelo ou sequência** dependendo da intenção
3. **Implementar ciclos de retry** quando a triagem clínica falha na validação
4. **Manter estado compartilhado** entre todos os nós do fluxo
5. **Persistir memória de sessão** para conversas multi-turno

LangGraph resolve tudo isso com o conceito de **StateGraph**: um grafo dirigido onde cada nó é uma função Python que lê e escreve em um estado compartilhado tipado.

### 4.1 O Estado Compartilhado

```python
# src/dengue_ai/agents/state.py

class DengueAgentState(TypedDict, total=False):
    query: str
    intent: IntentType
    patient_data: PatientClinicalInput | None
    municipality_geocode: int | None
    rag_chunks: list[dict]
    graph_insights: list[str]
    clinical_ml_prediction: ClinicalMLPrediction | None
    clinical_assessment: ClinicalRiskAssessment | None
    epidemiological_forecast: EpidemiologicalForecast | None
    validation_errors: list[str]
    retry_count: int
    final_response: AgentWorkflowResponse | None
```

Cada nó recebe o estado completo e retorna apenas os campos que modificou. O LangGraph faz o merge automaticamente. Isso garante que o nó de síntese final tenha acesso a tudo que foi produzido ao longo do fluxo.

### 4.2 Compilação do Grafo

```python
# src/dengue_ai/agents/graph.py

builder = StateGraph(DengueAgentState)
builder.add_node("router", nodes.router_node)
builder.add_node("retrieval", nodes.retrieval_node)
builder.add_node("clinical_triage", nodes.clinical_triage_node)
builder.add_node("protocol_guardrail", nodes.protocol_guardrail_node)
builder.add_node("epidemiological_forecast", nodes.epidemiological_forecast_node)
builder.add_node("synthesis", nodes.synthesis_node)

builder.add_edge(START, "router")
builder.add_edge("router", "retrieval")
builder.add_conditional_edges("retrieval", _route_after_retrieval, {...})
builder.add_edge("clinical_triage", "protocol_guardrail")
builder.add_conditional_edges("protocol_guardrail", _route_after_guardrail, {...})
builder.add_edge("epidemiological_forecast", "synthesis")
builder.add_edge("synthesis", END)

graph = builder.compile(checkpointer=MemorySaver())
```

O `MemorySaver` persiste o estado por `thread_id`, permitindo que uma conversa continue de onde parou. Um médico pode perguntar sobre um paciente, receber a triagem, e na mensagem seguinte perguntar "e se ele tiver diabetes?" — o sistema mantém o contexto.

### 4.3 O Ciclo de Guardrail: A Inovação Central

O nó mais importante do grafo é o `protocol_guardrail_node`. Ele implementa um **ciclo determinístico de segurança** que nenhuma chain linear conseguiria fazer:

```
clinical_triage_node
        │
        ▼
protocol_guardrail_node
        │
        ├── [sem erros] ──────────────────► synthesis / forecast
        │
        └── [com erros, retry < 2] ──────► clinical_triage_node (com feedback)
                                                      │
                                           [retry >= 2] ──► override determinístico
```

As regras de validação são extraídas diretamente do Manual do MS:

- Presença de `GRAV_*` (choque, sangramento grave, disfunção de órgão) → **mínimo Grupo D**
- Presença de `ALRM_*` (dor abdominal, vômitos persistentes, etc.) → **mínimo Grupo C**
- Gestante, idade < 2 ou ≥ 65, comorbidades, petéquias → **mínimo Grupo B**

Se o LLM classificar um paciente com choque circulatório como Grupo B, o guardrail detecta o subestadiamento, envia o erro de volta ao nó de triagem com feedback explícito, e tenta novamente. Após duas tentativas, aplica um override determinístico seguro — garantindo que nenhum caso crítico seja subestadiado, independentemente do comportamento do LLM.

Essa é a diferença entre um sistema de IA para entretenimento e um sistema de IA para saúde: **o protocolo clínico tem precedência sobre o modelo de linguagem**.

---

## 5. Hybrid RAG + GraphRAG: Conhecimento Estruturado e Semântico

### 5.1 Qdrant — Busca Semântica Vetorial

O Qdrant armazena chunks do protocolo clínico do Ministério da Saúde e do dicionário SINAN como vetores de 768 dimensões. Quando uma consulta chega, o sistema busca os trechos mais semanticamente relevantes:

```python
docs = self._vector_repo.search(query=query, top_k=4)
```

A idempotência é garantida por UUID determinístico via SHA-256 do conteúdo — rodar `dengue-ai ingest` múltiplas vezes não duplica vetores.

### 5.2 Neo4j — Ontologia Clínica em Grafo

O Neo4j armazena relações estruturadas que um banco vetorial não consegue representar:

```
(Symptom {sinan_col: "ALRM_ABDOM"}) -[:INDICATES_GROUP]-> (ClinicalGroup {code: "C"})
(Comorbidity {sinan_col: "DIABETES"}) -[:REQUIRES_MINIMUM_GROUP]-> (ClinicalGroup {code: "B"})
(Municipality {geocode: 3550308}) -[:CIRCULATES_SEROTYPE]-> (Serotype {code: "DENV-3"})
```

Quando um paciente tem `alarm_abdominal_pain=True` e `diabetes=True`, o sistema consulta o grafo e retorna insights como:

- *"Sintoma 'Dor abdominal intensa' (alarme) → Grupo C"*
- *"Comorbidade 'Diabetes' exige no mínimo Grupo B"*

Esses insights são passados diretamente ao LLM como contexto adicional, enriquecendo a triagem com conhecimento estruturado que vai além da busca semântica.

### 5.3 Por que os dois juntos

RAG vetorial é excelente para recuperar texto relevante de documentos. GraphRAG é excelente para navegar relações explícitas entre entidades clínicas. A combinação — **Hybrid RAG** — garante que o LLM receba tanto o texto do protocolo quanto as relações ontológicas, produzindo triagens mais precisas e fundamentadas.

---

## 6. Machine Learning em GPU: XGBoost com CUDA

### 6.1 Classificador Clínico de Gravidade

O `ClinicalSeverityClassifier` é um `XGBClassifier` multiclasse treinado no esquema oficial do SINAN Dengue:

- **Objetivo:** `multi:softprob` — retorna probabilidades para cada classe
- **Classes:** `CLASSI_FIN` 10 (Dengue), 11 (Sinais de Alarme), 12 (Dengue Grave)
- **32 features:** idade, sexo, gestação, 11 sintomas clássicos, 6 comorbidades, 8 sinais de alarme (`ALRM_*`), 3 sinais de gravidade (`GRAV_*`) e sorotipo
- **Aceleração:** `tree_method="hist"`, `device="cuda"` com fallback automático para CPU
- **Avaliação:** F1-Macro e ROC-AUC OvR em divisão estratificada 80/20

A explicabilidade por paciente extrai os top-5 fatores de risco ativos ordenados pela importância do modelo:

```python
# Exemplo de saída para paciente com dor abdominal e diabetes
top_risk_factors = [
    "ALRM_ABDOM (peso=0.187)",
    "DIABETES (peso=0.143)",
    "AGE_YEARS (peso=0.121)",
    "ALRM_VOM (peso=0.098)",
    "FEBRE (peso=0.076)"
]
```

Isso não é apenas uma predição — é uma explicação auditável, essencial em contexto clínico.

### 6.2 Previsor Epidemiológico Multi-Horizonte

O `EpidemiologicalForecaster` é um `XGBRegressor` que projeta casos de dengue para as próximas 1 a 12 semanas epidemiológicas:

**Engenharia de features (15 variáveis):**

| Categoria | Features |
|:----------|:---------|
| Autorregressivos | `lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_8` |
| Estatísticas móveis | `roll_mean_4`, `roll_std_4`, `growth_1w` |
| Transmissão | `rt_lag_1` (número reprodutivo efetivo Rt) |
| Clima com defasagem biológica | `tempmed`, `umidmed`, `temp_lag_2`, `umid_lag_2` |
| Sazonalidade cíclica (Fourier) | `sin_week`, `cos_week` |

A defasagem climática de 2 semanas (`temp_lag_2`, `umid_lag_2`) é biologicamente fundamentada: o ciclo de vida do *Aedes aegypti* do ovo ao adulto leva aproximadamente 10-14 dias em condições ideais de temperatura e umidade.

O alvo é `log(1 + casos_est)`, garantindo previsões não-negativas. Os intervalos de confiança são calibrados pelo resíduo histórico: `±1.64 × σ × √h`, onde `h` é o horizonte em semanas.

### 6.3 Por que XGBoost e não Redes Neurais

XGBoost foi escolhido por razões práticas e técnicas:

1. **Dados tabulares:** séries epidemiológicas e fichas SINAN são dados tabulares — domínio onde XGBoost historicamente supera redes neurais
2. **Interpretabilidade:** importância de features nativa, essencial para auditoria clínica
3. **Eficiência em GPU:** o `tree_method="hist"` com CUDA é extremamente eficiente, treinando em segundos mesmo em datasets grandes
4. **Robustez a dados faltantes:** o SINAN tem muitos campos com valor 9 (ignorado) — XGBoost lida nativamente com isso
5. **Sem necessidade de grandes volumes:** redes neurais profundas precisam de muito mais dados para generalizar; XGBoost funciona bem com os volumes típicos de notificações municipais

---

## 7. Os Modelos de LLM: Escolhas e Justificativas

### 7.1 Llama 3.1 via Ollama (padrão local)

O modelo padrão do projeto é o `llama3.1` rodando localmente via Ollama na GPU do desenvolvedor. Para uma RTX 3060 12GB, o modelo ocupa ~4,9GB de VRAM, deixando espaço para embeddings (~1,1GB) e XGBoost (<0,5GB).

**Por que Llama 3.1:**
- Excelente desempenho em português sem fine-tuning
- Suporte nativo a structured output via Ollama
- Zero custo de API — crítico para prototipagem e para municípios com orçamento limitado
- Privacidade total: dados de pacientes nunca saem da máquina local

### 7.2 GPT-4o (OpenAI)

Para produção com maior precisão clínica, o `gpt-4o` é a opção recomendada. Seu suporte a structured output via JSON Schema é robusto e o desempenho em raciocínio clínico em português é superior.

### 7.3 Gemini 2.5 Pro (Google)

O `gemini-2.5-pro` é a opção para quem já usa infraestrutura Google Cloud. Seu contexto longo (1M tokens) permite ingerir documentos clínicos completos sem chunking.

### 7.4 A Decisão Arquitetural: LLM como Componente, não como Sistema

O ponto mais importante sobre o uso de LLMs neste projeto: **o LLM é um componente do sistema, não o sistema em si**. Ele é responsável por:

- Interpretar linguagem natural e classificar intenção
- Sintetizar informações de múltiplas fontes em linguagem clara
- Preencher schemas estruturados de triagem clínica

Ele **não** é responsável por:
- Decidir o grupo clínico final (isso é o guardrail determinístico)
- Calcular probabilidades de gravidade (isso é o XGBoost)
- Buscar informações no protocolo (isso é o RAG)
- Navegar relações clínicas (isso é o Neo4j)

Essa separação de responsabilidades é o que torna o sistema confiável para uso em saúde pública.

---

## 8. Integração com Dados Reais: SINAN e InfoDengue

### 8.1 SINAN Dengue (DATASUS/OpenDataSUS)

O SINAN é o Sistema de Informação de Agravos de Notificação do Ministério da Saúde. Quem trabalhou na vigilância epidemiológica conhece bem suas peculiaridades:

- Idade codificada como `NU_IDADE_N`: `4035` = 35 anos, `3006` = 6 meses, `2015` = 15 dias
- Variáveis binárias com codificação `1=Sim, 2=Não, 9=Ignorado`
- Sorotipo em campo separado `SOROTIPO` (0=não tipado, 1-4=DENV-1 a DENV-4)
- `CLASSI_FIN` como variável alvo: 10, 11 ou 12

O `sinan_loader.py` decodifica tudo isso automaticamente. Se não houver arquivo SINAN disponível, um dataset sintético calibrado clinicamente é gerado para permitir treino imediato — útil para municípios que ainda não exportaram seus dados.

### 8.2 InfoDengue API (Fiocruz/FGV)

A API InfoDengue fornece séries semanais com casos estimados, Rt, temperatura e umidade para qualquer município brasileiro pelo código IBGE. O cliente implementa:

- Cache local em Parquet para evitar requisições repetidas
- Retry automático em caso de falha de rede
- Mapeamento de capitais brasileiras por nome (incluindo Cuiabá/MT — `5103403`)

---

## 9. Infraestrutura e Deploy

### 9.1 Docker Compose

```yaml
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports: ["6333:6333", "6334:6334"]
    volumes: [qdrant_data:/qdrant/storage]

  neo4j:
    image: neo4j:5
    ports: ["7474:7474", "7687:7687"]
    environment:
      NEO4J_AUTH: neo4j/password123
      NEO4J_PLUGINS: '["apoc"]'
    volumes: [neo4j_data:/data]
```

### 9.2 API REST com FastAPI

O sistema expõe cinco endpoints:

| Endpoint | Método | Função |
|:---------|:-------|:-------|
| `/health` | GET | Status de GPU, Qdrant, Neo4j e LLM |
| `/ingest` | POST | Vetoriza base documental + popula Neo4j |
| `/train` | POST | Treina XGBoost clínico em GPU |
| `/forecast` | POST | Previsão epidemiológica municipal |
| `/ask` | POST | Fluxo completo LangGraph |

### 9.3 Uso de VRAM (RTX 3060 12GB)

| Componente | VRAM |
|:-----------|:-----|
| Llama 3.1 (Ollama) | ~4,9 GB |
| multilingual-e5-base (embeddings) | ~1,1 GB |
| XGBoost Classificador + Previsor | < 0,5 GB |
| **Total** | **~6,5 GB** |

Folga de ~5,5GB para outros processos — o sistema roda confortavelmente em uma RTX 3060 12GB.

---

## 10. Qualidade, Testes e Segurança

### 10.1 Suíte de Testes

O projeto inclui testes unitários e de integração cobrindo:

- `test_sinan_and_ml.py` — decodificação SINAN, treino e inferência XGBoost
- `test_forecaster.py` — previsão epidemiológica com dados reais InfoDengue
- `test_guardrails_and_graph.py` — ciclo de guardrail clínico e compilação do grafo
- `test_api.py` — endpoints FastAPI com mocks de dependências
- `test_config.py` — carregamento de configurações e resolução de device

### 10.2 Segurança de Dados

- Credenciais isoladas em `SecretStr` via Pydantic Settings
- Dockerfile multi-stage com usuário não-root
- Dados de pacientes nunca persistidos além da sessão (MemorySaver em memória)
- `.env` nunca commitado (`.gitignore` configurado)

---

## 11. Limitações e Trabalhos Futuros

**Limitações atuais:**
- O classificador XGBoost é treinado em dados sintéticos por padrão — a precisão aumenta significativamente com dados SINAN reais
- O previsor epidemiológico não incorpora dados de cobertura vacinal (disponíveis no SIPNI)
- Sem suporte a imagens (radiografias, USG) — o modelo `llava` está configurado mas não integrado ao fluxo clínico

**Próximos passos:**
- Integração com SIPNI para ajuste de Rt por cobertura vacinal
- Fine-tuning do LLM em casos clínicos reais anonimizados
- Interface web para uso por agentes de saúde em campo
- Integração com o sistema e-SUS para notificação automática ao SINAN
- Expansão para outras arboviroses: Zika, Chikungunya (DENV compartilha vetor e muitos sintomas)

---

## 12. Conclusão

O Dengue AI demonstra que é possível construir sistemas de IA para saúde pública que são ao mesmo tempo tecnicamente sofisticados e clinicamente seguros. A chave está na arquitetura de responsabilidades:

- **LangChain** fornece a cola que conecta LLMs, embeddings e ferramentas externas com uma interface unificada
- **LangGraph** transforma um fluxo linear em um grafo inteligente com ciclos de validação, roteamento condicional e memória de sessão
- **XGBoost em GPU** entrega predições rápidas, interpretáveis e robustas sobre dados tabulares do SINAN
- **Qdrant + Neo4j** garantem que o LLM sempre tenha acesso ao protocolo clínico correto e às relações ontológicas relevantes
- **O guardrail determinístico** garante que nenhuma alucinação do LLM resulte em subestadiamento clínico perigoso

Para quem passou anos na vigilância em saúde vendo sistemas serem construídos e abandonados, este projeto representa uma aposta diferente: não apenas na tecnologia, mas na arquitetura que coloca o protocolo clínico acima do modelo de linguagem, os dados reais acima dos dados sintéticos, e a segurança do paciente acima da elegância do código.

A dengue mata. A IA bem aplicada pode ajudar a evitar isso.

---

## Referências

- Ministério da Saúde. *Manual de Diagnóstico e Manejo Clínico da Dengue*, 6ª edição, 2024.
- InfoDengue / Fiocruz / FGV. API de Alertas Municipais. https://info.dengue.mat.br
- DATASUS / OpenDataSUS. Sistema de Informação de Agravos de Notificação (SINAN). https://opendatasus.saude.gov.br
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*.
- LangChain Documentation. https://python.langchain.com
- LangGraph Documentation. https://langchain-ai.github.io/langgraph
- Wang, L. et al. (2024). *multilingual-e5-base*. Microsoft Research / Hugging Face.
