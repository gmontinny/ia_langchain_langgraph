"""Tests for SINAN preprocessing and GPU/CPU XGBoost clinical severity classifier."""

from pathlib import Path

import pandas as pd

from dengue_ai.config import Settings
from dengue_ai.data.sinan_loader import (
    decode_sinan_age,
    generate_bootstrap_sinan_dataset,
    preprocess_raw_sinan_dataframe,
)
from dengue_ai.domain.schemas import PatientClinicalInput, Serotype
from dengue_ai.ml.clinical_classifier import ClinicalSeverityClassifier


def test_decode_sinan_age_formats() -> None:
    assert decode_sinan_age(4035) == 35.0
    assert decode_sinan_age(3006) == 0.5
    assert decode_sinan_age(2015) == round(15 / 365.0, 3)
    assert decode_sinan_age(None) == 30.0


def test_preprocess_raw_sinan_official_coding() -> None:
    raw = pd.DataFrame(
        [
            {
                "NU_IDADE_N": 4070,
                "CS_SEXO": "F",
                "CS_GESTANT": 5,
                "FEBRE": 1,
                "DIABETES": 1,
                "ALRM_ABDOM": 1,
                "ALRM_VOM": 2,
                "SOROTIPO": 3,
                "CLASSI_FIN": 11,
            },
            {
                "NU_IDADE_N": 4025,
                "CS_SEXO": "M",
                "CS_GESTANT": 6,
                "FEBRE": 1,
                "DIABETES": 2,
                "ALRM_ABDOM": 2,
                "ALRM_VOM": 2,
                "SOROTIPO": 1,
                "CLASSI_FIN": 5,  # Descartado — deve ser filtrado
            },
        ]
    )
    processed = preprocess_raw_sinan_dataframe(raw)
    assert len(processed) == 1
    assert processed.loc[0, "AGE_YEARS"] == 70.0
    assert processed.loc[0, "SEX_FEMALE"] == 1
    assert processed.loc[0, "PREGNANT"] == 0
    assert processed.loc[0, "ALRM_ABDOM"] == 1
    assert processed.loc[0, "ALRM_VOM"] == 0
    assert processed.loc[0, "SOROTIPO_NUM"] == 3
    assert processed.loc[0, "CLASSI_FIN"] == 11


def test_clinical_classifier_train_and_predict(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, data_dir=tmp_path, hf_device="cuda")
    classifier = ClinicalSeverityClassifier(settings=cfg)
    df = generate_bootstrap_sinan_dataset(n_samples=600, seed=7)

    result = classifier.train(df=df)
    assert result["metrics"]["f1_macro"] > 0.75
    assert classifier.model_path.exists()

    severe_patient = PatientClinicalInput(
        age_years=72,
        sex="F",
        fever=True,
        diabetes=True,
        alarm_abdominal_pain=True,
        alarm_persistent_vomiting=True,
        severe_shock=True,
        suspected_serotype=Serotype.DENV2,
    )
    prediction = classifier.predict(severe_patient)
    assert prediction.predicted_class_code == 12
    assert abs(sum(prediction.probabilities.values()) - 1.0) < 0.02
    assert len(prediction.top_risk_factors) > 0
