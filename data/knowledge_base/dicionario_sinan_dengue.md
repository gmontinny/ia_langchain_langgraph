# Dicionário de Variáveis Principais — SINAN Dengue (DATASUS / OpenDataSUS)

## Identificação Temporal e Geográfica
- `DT_NOTIFIC`: Data de notificação do caso (AAAA-MM-DD).
- `SEM_NOT`: Semana epidemiológica da notificação (formato AAAASS, ex: 202412).
- `SG_UF_NOT`: Código IBGE da Unidade Federativa de notificação.
- `ID_MUNICIP`: Código IBGE do município de notificação (6 ou 7 dígitos).

## Perfil Demográfico
- `NU_IDADE_N`: Código de idade do SINAN. O primeiro dígito indica a unidade (`1`=hora, `2`=dia, `3`=mês, `4`=ano). Exemplo: `4035` = 35 anos; `3008` = 8 meses.
- `CS_SEXO`: `M` (Masculino), `F` (Feminino), `I` (Ignorado).
- `CS_GESTANT`: `1` (1º trimestre), `2` (2º trimestre), `3` (3º trimestre), `4` (idade gestacional ignorada), `5` (Não), `6` (Não se aplica).

## Sintomas Clínicos (Domínio padrão: 1=Sim, 2=Não)
- `FEBRE`, `MIALGIA`, `CEFALEIA`, `EXANTEMA`, `VOMITO`, `NAUSEA`, `DOR_COSTAS`, `CONJUNTVIT`, `ARTRITE`, `ARTRALGIA`, `PETEQUIA_N`, `LEUCOPENIA`, `LACO` (Prova do Laço), `DOR_RETRO` (Dor retro-orbital).

## Doenças Pré-Existentes / Comorbidades (1=Sim, 2=Não)
- `DIABETES`, `HEMATOLOG` (Doenças hematológicas), `HEPATOPAT` (Hepatopatias), `RENAL` (Doença renal crônica), `HIPERTENSA` (Hipertensão arterial), `ACIDO_PEPT` (Doença ácido-péptica), `AUTO_IMUNE` (Doenças autoimunes).

## Sinais de Alarme — Grupo C (1=Sim, 2=Não)
- `ALRM_HIPOT` (Hipotensão postural / lipotimia), `ALRM_PLAQ` (Queda abrupta de plaquetas), `ALRM_VOM` (Vômitos persistentes), `ALRM_SANG` (Sangramento de mucosa), `ALRM_HEMAT` (Aumento progressivo do hematócrito), `ALRM_ABDOM` (Dor abdominal intensa e contínua), `ALRM_LETAR` (Letargia ou irritabilidade), `ALRM_HEPAT` (Hepatomegalia > 2 cm), `ALRM_LIQ` (Acúmulo de líquidos).

## Sinais de Gravidade — Grupo D (1=Sim, 2=Não)
- `GRAV_PULSO`, `GRAV_CONV` (PA convergente), `GRAV_ENCH` (Enchimento capilar lento), `GRAV_INSUF` (Insuficiência respiratória), `GRAV_TAQUI`, `GRAV_EXTRE`, `GRAV_HIPOT`, `GRAV_HEMAT`, `GRAV_MELEN`, `GRAV_METRO`, `GRAV_SANG`, `GRAV_AST`, `GRAV_MIOC`, `GRAV_CONSC`, `GRAV_ORGAO`.

## Variantes / Sorotipo e Encerramento
- `SOROTIPO`: `1` (DENV-1), `2` (DENV-2), `3` (DENV-3), `4` (DENV-4).
- `CLASSI_FIN`: `10` (Dengue), `11` (Dengue com Sinais de Alarme), `12` (Dengue Grave), `5` (Descartado), `13` (Chikungunya).
- `HOSPITALIZ`: `1` (Sim), `2` (Não), `9` (Ignorado).
- `EVOLUCAO`: `1` (Cura), `2` (Óbito pelo agravo), `3` (Óbito por outras causas), `4` (Óbito em investigação), `9` (Ignorado).
