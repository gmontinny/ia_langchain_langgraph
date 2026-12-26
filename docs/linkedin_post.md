# Post LinkedIn — Dengue AI

---

Passei anos na vigilância em saúde em Cuiabá/MT — Vigilância Sanitária, Epidemiológica e Zoonoses. Preenchi fichas SINAN, acompanhei surtos de dengue no verão mato-grossense, vi notificações mal classificadas chegarem tarde demais.

Construí sistemas ao longo desse tempo. Alguns foram usados. Outros nunca saíram da gaveta.

Essa experiência toda foi o que me fez construir o **Dengue AI** de um jeito diferente.

---

🦟 **O problema real**

Um erro de triagem na dengue pode ser fatal. O protocolo do Ministério da Saúde define 4 grupos clínicos — do ambulatorial (Grupo A) à UTI (Grupo D). Em unidades sobrecarregadas, com profissionais exaustos, esse protocolo nem sempre é aplicado com a precisão que deveria.

Paralelamente: saber que um município está entrando em tendência de alta 2 ou 3 semanas antes do pico permite mobilizar recursos, abrir leitos, intensificar o controle vetorial. Essa janela de antecipação salva vidas.

---

⚙️ **O que o sistema faz**

O Dengue AI é um sistema multiagente que ataca os dois problemas ao mesmo tempo:

→ **Triagem clínica** com XGBoost treinado no esquema oficial do SINAN (32 variáveis, acelerado em GPU), combinado com LLM via LangChain para gerar condutas estruturadas em linguagem natural

→ **Previsão epidemiológica** com XGBoost Regressor consumindo a API InfoDengue (Fiocruz/FGV) — lags autorregressivos, número reprodutivo Rt, temperatura e umidade com defasagem biológica do *Aedes aegypti*

→ **Hybrid RAG + GraphRAG** — Qdrant para busca semântica no protocolo do MS, Neo4j para navegar a ontologia clínica (sintomas → grupos, comorbidades → grupos mínimos, sorotipos por município)

→ **Guardrail clínico determinístico** — se o LLM subestagia um paciente com sinais de alarme, o sistema detecta, corrige e, se necessário, aplica override protocolar. O protocolo clínico tem precedência sobre o modelo de linguagem. Sempre.

---

🧠 **Stack técnica**

LangGraph (StateGraph com ciclos de retry) · LangChain · XGBoost CUDA · Qdrant · Neo4j 5 + APOC · FastAPI · Llama 3.1 / GPT-4o / Gemini 2.5 Pro · multilingual-e5-base · Docker GPU

---

💡 **O que aprendi construindo isso**

A tentação em projetos de IA para saúde é colocar o LLM no centro de tudo. Esse é o erro.

O LLM é excelente para interpretar linguagem natural e sintetizar informações. Péssimo para garantir que um paciente em choque não seja mandado pra casa com hidratação oral.

A arquitetura certa separa o que cada componente faz melhor — e coloca regras determinísticas onde a margem de erro é zero.

---

Esse projeto ainda é um protótipo. Mas é um protótipo construído por quem conhece o problema por dentro.

Se você trabalha com saúde pública, vigilância epidemiológica, ou IA aplicada à saúde — vamos conversar.

#InteligenciaArtificial #SaudePublica #Dengue #LangChain #LangGraph #MachineLearning #VigilanciaEpidemiologica #Python #HealthAI #XGBoost
