# Dados, Datasets e Modelos de Machine Learning

Este guia descreve as fontes de dados suportadas pelo projeto, o esquema de *features* e o funcionamento dos dois modelos XGBoost acelerados em GPU.

---

## 1. Fontes de Dados Integradas

### A. SINAN Dengue (OpenDataSUS / DATASUS) — Classificação Clínica & Sorotipos
O módulo `src/dengue_ai/data/sinan_loader.py` implementa o esquema oficial das fichas de notificação do SINAN:

- **Decodificação automática de idade (`NU_IDADE_N`):**
  - `4035` $\rightarrow$ `35.0` anos (`4` = anos)
  - `3006` $\rightarrow$ `0.5` anos (`3` = meses)
  - `2015` $\rightarrow$ `0.041` anos (`2` = dias)
- **Codificação binária oficial:** converte automaticamente `1=Sim, 2=Não, 9/NaN=Ignorado` (ou já binarizado `0/1`) para `{0, 1}`.
- **Sorotipo (`SOROTIPO`):** `0` (não tipado), `1` (DENV-1), `2` (DENV-2), `3` (DENV-3), `4` (DENV-4).
- **Variável alvo (`CLASSI_FIN`):** filtra casos confirmados:
  - `10`: Dengue (sem sinais de alarme)
  - `11`: Dengue com Sinais de Alarme
  - `12`: Dengue Grave
- **Modo Bootstrap:** caso ainda não haja um arquivo `*sinan*.parquet` ou `*sinan*.csv` em `data/raw/`, o loader gera automaticamente um dataset sintético calibrado clinicamente no esquema exato do SINAN para permitir treino e testes imediatos.

### B. InfoDengue API (Fiocruz / FGV) — Séries Epidemiológicas + Clima
O módulo `src/dengue_ai/data/infodengue_client.py` consulta o endpoint oficial:

```text
https://info.dengue.mat.br/api/alertcity?geocode=3550308&disease=dengue&format=csv&ew_start=1&ew_end=52&ey_start=2022&ey_end=2025
```

- **Cache local automático:** salva cada série baixada em `data/raw/infodengue_dengue_{geocode}_{ey_start}_{ey_end}.parquet`.
- **Colunas normalizadas:** `SE` (semana epidemiológica `AAAASS`), `casos`, `casos_est`, `Rt`, `nivel` (1–4), `tempmin`, `tempmed`, `tempmax`, `umidmin`, `umidmed`, `umidmax`.
- **Capitais pré-mapeadas (`BRAZIL_CAPITALS`):** São Paulo (`3550308`), Rio de Janeiro (`3304557`), Belo Horizonte (`3106200`), Brasília (`5300108`), Salvador (`2927408`), Fortaleza (`2304400`), Recife (`2611606`), Curitiba (`4106902`), Porto Alegre (`4314902`), Manaus (`1302603`) e Goiânia (`5208707`). Qualquer outro código IBGE de 7 dígitos também é aceito diretamente.

### C. Base Documental (RAG)
Localizada em `data/knowledge_base/`:
- `protocolo_manejo_clinico_ms_6ed.md`: resumo estruturado do Manual do MS (6ª ed., 2024) com critérios dos Grupos A, B, C e D, hidratação oral/venosa, exames e sorotipos.
- `dicionario_sinan_dengue.md`: dicionário das colunas oficiais do SINAN.
- **Extensão com PDFs:** basta copiar o PDF completo do Manual do MS ou boletins epidemiológicos para `data/knowledge_base/` e rodar `dengue-ai ingest`. O loader usa `pypdf` e divide o texto com `RecursiveCharacterTextSplitter` (`chunk_size=750`, `chunk_overlap=120`).

---

## 2. Modelo 1 — Classificador Clínico de Gravidade (`ClinicalSeverityClassifier`)

Arquivo: `src/dengue_ai/ml/clinical_classifier.py`

- **Algoritmo:** `xgboost.XGBClassifier` (`objective="multi:softprob"`, `num_class=3`, `tree_method="hist"`, `device="cuda"` com fallback automático para `cpu`).
- **32 Features (esquema SINAN):** idade, sexo feminino, gestante, 11 sintomas clássicos, 6 comorbidades, 8 sinais de alarme (`ALRM_*`), 3 sinais de gravidade (`GRAV_*`) e `SOROTIPO_NUM`.
- **Avaliação:** divisão estratificada 80/20 reportando **F1-Macro** e **ROC-AUC OvR**.
- **Explicabilidade por paciente:** extrai os top-5 fatores ativos no paciente ordenados pela importância do modelo (`top_risk_factors`).
- **Persistência:** salva `data/models/clinical_classifier.json` e metadados em `data/models/clinical_classifier_meta.json`.

---

## 3. Modelo 2 — Previsor Epidemiológico Multi-Horizonte (`EpidemiologicalForecaster`)

Arquivo: `src/dengue_ai/ml/epidemiological_forecaster.py`

- **Alvo:** $\log(1 + \text{casos\_est})$ (garante previsões estritamente não-negativas ao aplicar $\exp(\hat{y}) - 1$).
- **Engenharia de Atributos (15 features):**
  - *Lags* autorregressivos: `lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_8`;
  - Estatísticas móveis: `roll_mean_4`, `roll_std_4`, `growth_1w`;
  - Transmissão: `rt_lag_1` (número reprodutivo efetivo);
  - Clima com defasagem biológica do vetor (*Aedes aegypti*): `tempmed`, `umidmed`, `temp_lag_2`, `umid_lag_2`;
  - Sazonalidade cíclica (Fourier): `sin_week`, `cos_week`.
- **Validação cronológica:** separa as últimas semanas como conjunto de validação temporal (sem vazamento futuro) e calcula **MAE**, **MAPE (%)** e desvio padrão dos resíduos.
- **Previsão recursiva e intervalos:** projeta `horizon_weeks` (1 a 12 semanas) com faixa de confiança calibrada pelo resíduo histórico ($\pm 1.64 \cdot \sigma \cdot \sqrt{h}$) e classificação de alerta (`verde`, `amarelo`, `laranja`, `vermelho`).
