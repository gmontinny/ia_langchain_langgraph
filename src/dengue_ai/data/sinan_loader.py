"""SINAN Dengue dataset loader, feature mapper, and schema-faithful bootstrap generator."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from dengue_ai.domain.schemas import PatientClinicalInput, Serotype

logger = logging.getLogger(__name__)

# Official SINAN feature columns used by the clinical severity classifier
CLINICAL_FEATURE_COLUMNS: list[str] = [
    "AGE_YEARS",
    "SEX_FEMALE",
    "PREGNANT",
    "FEBRE",
    "MIALGIA",
    "CEFALEIA",
    "EXANTEMA",
    "VOMITO",
    "NAUSEA",
    "DOR_RETRO",
    "ARTRALGIA",
    "PETEQUIA_N",
    "LACO",
    "LEUCOPENIA",
    "DIABETES",
    "HIPERTENSA",
    "HEMATOLOG",
    "HEPATOPAT",
    "RENAL",
    "AUTO_IMUNE",
    "ALRM_ABDOM",
    "ALRM_VOM",
    "ALRM_HIPOT",
    "ALRM_SANG",
    "ALRM_LETAR",
    "ALRM_HEPAT",
    "ALRM_LIQ",
    "ALRM_HEMAT",
    "GRAV_HIPOT",
    "GRAV_SANG",
    "GRAV_ORGAO",
    "SOROTIPO_NUM",
]

SEROTYPE_TO_NUM: dict[Serotype, int] = {
    Serotype.UNKNOWN: 0,
    Serotype.DENV1: 1,
    Serotype.DENV2: 2,
    Serotype.DENV3: 3,
    Serotype.DENV4: 4,
}

CLASSI_FIN_LABELS: dict[int, str] = {
    10: "Dengue (sem sinais de alarme)",
    11: "Dengue com Sinais de Alarme",
    12: "Dengue Grave",
}


def decode_sinan_age(raw_age: float | int | str | None) -> float:
    """Decode SINAN NU_IDADE_N encoding (e.g., 4035 -> 35.0 years, 3006 -> 0.5 years)."""
    if raw_age is None or pd.isna(raw_age):
        return 30.0
    try:
        code = int(float(raw_age))
    except (TypeError, ValueError):
        return 30.0
    if code < 1000:
        return float(np.clip(code, 0, 120))
    unit = code // 1000
    value = code % 1000
    if unit == 4:
        return float(min(value, 120))
    if unit == 3:
        return round(value / 12.0, 2)
    if unit == 2:
        return round(value / 365.0, 3)
    return 0.0


def _sinan_binary(series: pd.Series) -> pd.Series:
    """Map official SINAN coding (1=Sim, 2=Não, 9/NaN=Ignorado) to {0, 1}."""
    numeric = pd.to_numeric(series, errors="coerce")
    return (numeric == 1).astype(int)


def preprocess_raw_sinan_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Transform a raw OpenDataSUS/SINAN DataFrame into the ML feature matrix + target."""
    df = raw_df.copy()
    # Keep only confirmed dengue outcomes (10=Dengue, 11=Alarme, 12=Grave)
    if "CLASSI_FIN" not in df.columns:
        raise ValueError("Dataset SINAN precisa conter a coluna CLASSI_FIN.")
    df["CLASSI_FIN"] = pd.to_numeric(df["CLASSI_FIN"], errors="coerce")
    df = df[df["CLASSI_FIN"].isin([10, 11, 12])].copy()
    if df.empty:
        raise ValueError("Nenhum registro com CLASSI_FIN em {10, 11, 12} encontrado.")

    out = pd.DataFrame(index=df.index)
    if "AGE_YEARS" in df.columns:
        out["AGE_YEARS"] = pd.to_numeric(df["AGE_YEARS"], errors="coerce").fillna(30.0)
    elif "NU_IDADE_N" in df.columns:
        out["AGE_YEARS"] = df["NU_IDADE_N"].map(decode_sinan_age)
    else:
        out["AGE_YEARS"] = 30.0

    if "SEX_FEMALE" in df.columns:
        out["SEX_FEMALE"] = pd.to_numeric(df["SEX_FEMALE"], errors="coerce").fillna(0).astype(int)
    elif "CS_SEXO" in df.columns:
        out["SEX_FEMALE"] = (df["CS_SEXO"].astype(str).str.upper() == "F").astype(int)
    else:
        out["SEX_FEMALE"] = 0

    if "PREGNANT" in df.columns:
        out["PREGNANT"] = pd.to_numeric(df["PREGNANT"], errors="coerce").fillna(0).astype(int)
    elif "CS_GESTANT" in df.columns:
        gest = pd.to_numeric(df["CS_GESTANT"], errors="coerce")
        out["PREGNANT"] = gest.isin([1, 2, 3, 4]).astype(int)
    else:
        out["PREGNANT"] = 0

    binary_cols = [
        c
        for c in CLINICAL_FEATURE_COLUMNS
        if c not in {"AGE_YEARS", "SEX_FEMALE", "PREGNANT", "SOROTIPO_NUM"}
    ]
    for col in binary_cols:
        if col in df.columns:
            # Handle already-binary {0,1} OR official SINAN {1,2,9}
            unique_vals = set(pd.to_numeric(df[col], errors="coerce").dropna().unique())
            if unique_vals.issubset({0, 1}):
                out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
            else:
                out[col] = _sinan_binary(df[col])
        else:
            out[col] = 0

    if "SOROTIPO_NUM" in df.columns:
        out["SOROTIPO_NUM"] = pd.to_numeric(df["SOROTIPO_NUM"], errors="coerce").fillna(0).astype(int)
    elif "SOROTIPO" in df.columns:
        out["SOROTIPO_NUM"] = pd.to_numeric(df["SOROTIPO"], errors="coerce").fillna(0).clip(0, 4).astype(int)
    else:
        out["SOROTIPO_NUM"] = 0

    out["CLASSI_FIN"] = df["CLASSI_FIN"].astype(int)
    return out.reset_index(drop=True)


def patient_input_to_feature_row(patient: PatientClinicalInput) -> pd.DataFrame:
    """Convert structured PatientClinicalInput into a 1-row DataFrame matching SINAN features."""
    row = {
        "AGE_YEARS": float(patient.age_years),
        "SEX_FEMALE": int(patient.sex == "F"),
        "PREGNANT": int(patient.pregnant),
        "FEBRE": int(patient.fever),
        "MIALGIA": int(patient.myalgia),
        "CEFALEIA": int(patient.headache),
        "EXANTEMA": int(patient.rash),
        "VOMITO": int(patient.vomiting),
        "NAUSEA": int(patient.nausea),
        "DOR_RETRO": int(patient.retro_orbital_pain),
        "ARTRALGIA": int(patient.arthralgia),
        "PETEQUIA_N": int(patient.petechiae),
        "LACO": int(patient.tourniquet_test_positive),
        "LEUCOPENIA": int(patient.leukopenia),
        "DIABETES": int(patient.diabetes),
        "HIPERTENSA": int(patient.hypertension),
        "HEMATOLOG": int(patient.hematologic_disease),
        "HEPATOPAT": int(patient.hepatopathy),
        "RENAL": int(patient.chronic_kidney_disease),
        "AUTO_IMUNE": int(patient.autoimmune_disease),
        "ALRM_ABDOM": int(patient.alarm_abdominal_pain),
        "ALRM_VOM": int(patient.alarm_persistent_vomiting),
        "ALRM_HIPOT": int(patient.alarm_postural_hypotension),
        "ALRM_SANG": int(patient.alarm_mucosal_bleeding),
        "ALRM_LETAR": int(patient.alarm_lethargy_irritability),
        "ALRM_HEPAT": int(patient.alarm_hepatomegaly),
        "ALRM_LIQ": int(patient.alarm_fluid_accumulation),
        "ALRM_HEMAT": int(patient.alarm_hematocrit_rise),
        "GRAV_HIPOT": int(patient.severe_shock),
        "GRAV_SANG": int(patient.severe_bleeding),
        "GRAV_ORGAO": int(patient.severe_organ_dysfunction),
        "SOROTIPO_NUM": SEROTYPE_TO_NUM[patient.suspected_serotype],
    }
    return pd.DataFrame([row], columns=CLINICAL_FEATURE_COLUMNS)


def generate_bootstrap_sinan_dataset(n_samples: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generate a clinically grounded SINAN-schema dataset for local prototyping and CI tests.

    Real SINAN CSV/Parquet files downloaded from OpenDataSUS drop right into the same pipeline.
    """
    rng = np.random.default_rng(seed)

    age = np.clip(rng.gamma(shape=3.2, scale=11.5, size=n_samples), 0, 95).round(1)
    sex_female = rng.binomial(1, 0.52, n_samples)
    pregnant = (sex_female == 1) & (age >= 15) & (age <= 45) & (rng.random(n_samples) < 0.06)

    # Classic symptoms
    febre = rng.binomial(1, 0.92, n_samples)
    mialgia = rng.binomial(1, 0.78, n_samples)
    cefaleia = rng.binomial(1, 0.80, n_samples)
    exantema = rng.binomial(1, 0.28, n_samples)
    vomito = rng.binomial(1, 0.35, n_samples)
    nausea = rng.binomial(1, 0.52, n_samples)
    dor_retro = rng.binomial(1, 0.55, n_samples)
    artralgia = rng.binomial(1, 0.45, n_samples)
    petequia = rng.binomial(1, 0.14, n_samples)
    laco = rng.binomial(1, 0.12, n_samples)
    leucopenia = rng.binomial(1, 0.30, n_samples)

    # Comorbidities correlated with age
    age_factor = np.clip((age - 30) / 50.0, 0.05, 1.0)
    diabetes = (rng.random(n_samples) < 0.18 * age_factor).astype(int)
    hipertensa = (rng.random(n_samples) < 0.30 * age_factor).astype(int)
    hematolog = rng.binomial(1, 0.025, n_samples)
    hepatopat = rng.binomial(1, 0.025, n_samples)
    renal = (rng.random(n_samples) < 0.05 * age_factor).astype(int)
    auto_imune = rng.binomial(1, 0.02, n_samples)

    # Serotype distribution (realistic sparse lab typing: 0 = not typed)
    sorotipo = rng.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.65, 0.14, 0.11, 0.08, 0.02])

    # Latent severity propensity (comorbidities, extremes of age, DENV-2/DENV-3 increase risk)
    risk_score = (
        -1.35
        + 0.75 * (age >= 65)
        + 0.65 * (age < 2)
        + 0.55 * pregnant.astype(int)
        + 0.45 * diabetes
        + 0.35 * hipertensa
        + 0.55 * renal
        + 0.50 * hepatopat
        + 0.45 * np.isin(sorotipo, [2, 3]).astype(int)
        + 0.35 * petequia
        + 0.35 * vomito
        + rng.normal(0, 0.95, n_samples)
    )

    is_severe = risk_score > 0.75
    is_alarm = (~is_severe) & (risk_score > -0.35)

    # Alarm signs strongly present in alarm/severe cases
    def _symptom_by_tier(p_base: float, p_alarm: float, p_severe: float) -> np.ndarray:
        probs = np.where(is_severe, p_severe, np.where(is_alarm, p_alarm, p_base))
        return (rng.random(n_samples) < probs).astype(int)

    alrm_abdom = _symptom_by_tier(0.01, 0.62, 0.75)
    alrm_vom = _symptom_by_tier(0.01, 0.48, 0.60)
    alrm_hipot = _symptom_by_tier(0.005, 0.25, 0.55)
    alrm_sang = _symptom_by_tier(0.005, 0.30, 0.50)
    alrm_letar = _symptom_by_tier(0.005, 0.22, 0.52)
    alrm_hepat = _symptom_by_tier(0.002, 0.15, 0.35)
    alrm_liq = _symptom_by_tier(0.002, 0.14, 0.45)
    alrm_hemat = _symptom_by_tier(0.005, 0.32, 0.60)

    grav_hipot = _symptom_by_tier(0.0, 0.01, 0.68)
    grav_sang = _symptom_by_tier(0.0, 0.01, 0.42)
    grav_orgao = _symptom_by_tier(0.0, 0.005, 0.38)

    # Ensure label consistency with clinical manifestation
    has_grav = (grav_hipot + grav_sang + grav_orgao) > 0
    has_alrm = (
        alrm_abdom + alrm_vom + alrm_hipot + alrm_sang + alrm_letar + alrm_hepat + alrm_liq + alrm_hemat
    ) > 0
    classi_fin = np.where(is_severe | has_grav, 12, np.where(is_alarm | has_alrm, 11, 10))

    return pd.DataFrame(
        {
            "AGE_YEARS": age,
            "SEX_FEMALE": sex_female,
            "PREGNANT": pregnant.astype(int),
            "FEBRE": febre,
            "MIALGIA": mialgia,
            "CEFALEIA": cefaleia,
            "EXANTEMA": exantema,
            "VOMITO": vomito,
            "NAUSEA": nausea,
            "DOR_RETRO": dor_retro,
            "ARTRALGIA": artralgia,
            "PETEQUIA_N": petequia,
            "LACO": laco,
            "LEUCOPENIA": leucopenia,
            "DIABETES": diabetes,
            "HIPERTENSA": hipertensa,
            "HEMATOLOG": hematolog,
            "HEPATOPAT": hepatopat,
            "RENAL": renal,
            "AUTO_IMUNE": auto_imune,
            "ALRM_ABDOM": alrm_abdom,
            "ALRM_VOM": alrm_vom,
            "ALRM_HIPOT": alrm_hipot,
            "ALRM_SANG": alrm_sang,
            "ALRM_LETAR": alrm_letar,
            "ALRM_HEPAT": alrm_hepat,
            "ALRM_LIQ": alrm_liq,
            "ALRM_HEMAT": alrm_hemat,
            "GRAV_HIPOT": grav_hipot,
            "GRAV_SANG": grav_sang,
            "GRAV_ORGAO": grav_orgao,
            "SOROTIPO_NUM": sorotipo,
            "CLASSI_FIN": classi_fin,
        }
    )


def load_sinan_dataset(raw_dir: Path) -> tuple[pd.DataFrame, str]:
    """Load real SINAN Parquet/CSV if present in data/raw/, else bootstrap realistic dataset."""
    candidates = sorted(
        list(raw_dir.glob("*sinan*.parquet"))
        + list(raw_dir.glob("*dengue*.parquet"))
        + list(raw_dir.glob("*sinan*.csv"))
    )
    for path in candidates:
        if "infodengue" in path.name.lower():
            continue
        logger.info("Carregando dataset SINAN real: %s", path)
        raw_df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, low_memory=False)
        return preprocess_raw_sinan_dataframe(raw_df), f"SINAN ({path.name})"

    logger.info(
        "Nenhum arquivo SINAN real encontrado em %s; gerando dataset bootstrap no esquema SINAN.", raw_dir
    )
    return generate_bootstrap_sinan_dataset(), "SINAN Bootstrap (esquema oficial DATASUS)"
