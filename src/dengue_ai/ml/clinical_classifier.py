"""GPU-accelerated XGBoost clinical severity classifier trained on SINAN Dengue schema."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from dengue_ai.config import Settings, get_settings
from dengue_ai.data.sinan_loader import (
    CLASSI_FIN_LABELS,
    CLINICAL_FEATURE_COLUMNS,
    load_sinan_dataset,
    patient_input_to_feature_row,
)
from dengue_ai.domain.schemas import ClinicalMLPrediction, PatientClinicalInput

logger = logging.getLogger(__name__)

CLASS_INDEX_TO_SINAN = {0: 10, 1: 11, 2: 12}
SINAN_TO_CLASS_INDEX = {10: 0, 11: 1, 12: 2}


class ClinicalSeverityClassifier:
    """XGBoost multiclass classifier predicting SINAN CLASSI_FIN (10, 11, 12) with CUDA support."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model_path = self._settings.models_dir / "clinical_classifier.json"
        self._meta_path = self._settings.models_dir / "clinical_classifier_meta.json"
        self._model: xgb.XGBClassifier | None = None
        self._device_used: str = "cpu"
        self._metrics: dict[str, float] = {}

    @property
    def model_path(self) -> Path:
        return self._model_path

    def _fit_with_device_fallback(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        preferred_device: str,
    ) -> tuple[xgb.XGBClassifier, str]:
        """Try CUDA first on RTX 3060, falling back cleanly to CPU if unavailable."""
        devices = [preferred_device] if preferred_device == "cpu" else ["cuda", "cpu"]
        last_error: Exception | None = None
        for dev in devices:
            try:
                model = xgb.XGBClassifier(
                    n_estimators=220,
                    max_depth=5,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    objective="multi:softprob",
                    num_class=3,
                    tree_method="hist",
                    device=dev,
                    eval_metric="mlogloss",
                    random_state=42,
                )
                model.fit(x_train, y_train)
                # Switch booster inference to CPU for zero-warning pandas predictions
                if dev == "cuda":
                    model.set_params(device="cpu")
                logger.info("ClinicalSeverityClassifier treinado em device=%s", dev)
                return model, dev
            except xgb.core.XGBoostError as exc:
                logger.warning("Falha ao treinar XGBoost em %s (%s); tentando fallback.", dev, exc)
                last_error = exc
        raise RuntimeError(f"Não foi possível treinar o XGBoost: {last_error}")

    def train(self, df: pd.DataFrame | None = None) -> dict[str, Any]:
        """Train and persist the clinical severity classifier."""
        source = "custom DataFrame"
        if df is None:
            df, source = load_sinan_dataset(self._settings.raw_data_dir)

        x = df[CLINICAL_FEATURE_COLUMNS].copy()
        y = df["CLASSI_FIN"].map(SINAN_TO_CLASS_INDEX).to_numpy()

        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

        preferred_device = self._settings.resolve_torch_device()
        model, device_used = self._fit_with_device_fallback(x_train, y_train, preferred_device)

        y_pred = model.predict(x_test)
        y_proba = model.predict_proba(x_test)

        f1_macro = float(f1_score(y_test, y_pred, average="macro"))
        unique_test_classes = np.unique(y_test)
        if len(unique_test_classes) == y_proba.shape[1]:
            roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"))
        else:
            roc_auc = 0.0

        self._model = model
        self._device_used = device_used
        self._metrics = {"f1_macro": round(f1_macro, 4), "roc_auc_ovr": round(roc_auc, 4)}

        self._settings.models_dir.mkdir(parents=True, exist_ok=True)
        model.save_model(self._model_path)
        self._meta_path.write_text(
            json.dumps(
                {
                    "source": source,
                    "n_samples": len(df),
                    "device_used": device_used,
                    "metrics": self._metrics,
                    "features": CLINICAL_FEATURE_COLUMNS,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        logger.info("Modelo clínico salvo em %s (métricas=%s)", self._model_path, self._metrics)
        return {
            "model_path": str(self._model_path),
            "source": source,
            "device_used": device_used,
            "metrics": self._metrics,
        }

    def load_or_train(self) -> None:
        """Load persisted model from disk, or bootstrap-train if not present yet."""
        if self._model is not None:
            return
        if self._model_path.exists():
            model = xgb.XGBClassifier()
            model.load_model(self._model_path)
            self._model = model
            if self._meta_path.exists():
                meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
                self._device_used = str(meta.get("device_used", "cpu"))
                self._metrics = dict(meta.get("metrics", {}))
            logger.info("Modelo clínico carregado de %s", self._model_path)
        else:
            self.train()

    def predict(self, patient: PatientClinicalInput) -> ClinicalMLPrediction:
        """Run severity inference for a single patient and extract active risk drivers."""
        self.load_or_train()
        assert self._model is not None

        features_df = patient_input_to_feature_row(patient)
        proba = self._model.predict_proba(features_df)[0]
        best_idx = int(np.argmax(proba))
        sinan_code = CLASS_INDEX_TO_SINAN[best_idx]

        probabilities = {
            CLASSI_FIN_LABELS[CLASS_INDEX_TO_SINAN[i]]: round(float(p), 4) for i, p in enumerate(proba)
        }

        importances = self._model.feature_importances_
        row_values = features_df.iloc[0]
        active_drivers: list[tuple[str, float]] = []
        for col, imp in zip(CLINICAL_FEATURE_COLUMNS, importances, strict=True):
            val = float(row_values[col])
            if (col == "AGE_YEARS" and (val < 2 or val >= 65)) or (col != "AGE_YEARS" and val > 0):
                active_drivers.append((col, float(imp)))

        active_drivers.sort(key=lambda item: item[1], reverse=True)
        top_factors = [f"{col} (peso={imp:.3f})" for col, imp in active_drivers[:5]]

        return ClinicalMLPrediction(
            predicted_class_code=sinan_code,
            predicted_label=CLASSI_FIN_LABELS[sinan_code],
            probabilities=probabilities,
            top_risk_factors=top_factors,
            device_used=self._device_used,
        )
