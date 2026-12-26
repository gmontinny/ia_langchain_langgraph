"""Multi-horizon epidemiological dengue forecaster using lagged cases, Rt, and climate features."""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

from dengue_ai.config import Settings, get_settings
from dengue_ai.data.ibge_client import IBGELocalitiesClient
from dengue_ai.data.infodengue_client import InfoDengueClient
from dengue_ai.domain.schemas import EpidemiologicalForecast, ForecastWeekPoint

logger = logging.getLogger(__name__)

FORECAST_FEATURES: list[str] = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_8",
    "roll_mean_4",
    "roll_std_4",
    "growth_1w",
    "rt_lag_1",
    "tempmed",
    "umidmed",
    "temp_lag_2",
    "umid_lag_2",
    "sin_week",
    "cos_week",
]


def _next_epi_week(se: int) -> int:
    """Advance an epidemiological week integer (YYYYWW) by 1 week."""
    year, week = divmod(int(se), 100)
    if week >= 52:
        return (year + 1) * 100 + 1
    return year * 100 + (week + 1)


def _alert_level_from_cases(
    predicted: float,
    quantiles: tuple[float, float, float],
) -> Literal["verde", "amarelo", "laranja", "vermelho"]:
    q50, q75, q90 = quantiles
    if predicted >= q90:
        return "vermelho"
    if predicted >= q75:
        return "laranja"
    if predicted >= q50:
        return "amarelo"
    return "verde"


class EpidemiologicalForecaster:
    """Forecasts municipal dengue cases over the next N epidemiological weeks (GPU XGBoost)."""

    def __init__(
        self,
        settings: Settings | None = None,
        infodengue_client: InfoDengueClient | None = None,
        ibge_client: IBGELocalitiesClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = infodengue_client or InfoDengueClient(cache_dir=self._settings.raw_data_dir)
        self._ibge = ibge_client or IBGELocalitiesClient(cache_dir=self._settings.raw_data_dir)

    @staticmethod
    def _build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy().reset_index(drop=True)
        target = np.log1p(data["casos_est"].astype(float).clip(lower=0.0))
        data["target_log"] = target

        for lag in (1, 2, 3, 4, 8):
            data[f"lag_{lag}"] = target.shift(lag)

        data["roll_mean_4"] = target.shift(1).rolling(4).mean()
        data["roll_std_4"] = target.shift(1).rolling(4).std().fillna(0.0)
        data["growth_1w"] = (target.shift(1) - target.shift(2)).fillna(0.0)
        data["rt_lag_1"] = data["Rt"].astype(float).shift(1).fillna(1.0)
        data["temp_lag_2"] = data["tempmed"].astype(float).shift(2).bfill()
        data["umid_lag_2"] = data["umidmed"].astype(float).shift(2).bfill()

        week_num = (data["SE"].astype(int) % 100).clip(1, 53)
        data["sin_week"] = np.sin(2.0 * np.pi * week_num / 52.0)
        data["cos_week"] = np.cos(2.0 * np.pi * week_num / 52.0)
        return data

    def _fit_regressor(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> xgb.XGBRegressor:
        preferred = self._settings.resolve_torch_device()
        devices = [preferred] if preferred == "cpu" else ["cuda", "cpu"]
        for dev in devices:
            try:
                model = xgb.XGBRegressor(
                    n_estimators=180,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    tree_method="hist",
                    device=dev,
                    random_state=42,
                )
                model.fit(x_train, y_train)
                if dev == "cuda":
                    model.set_params(device="cpu")
                return model
            except xgb.core.XGBoostError as exc:
                logger.warning("XGBRegressor falhou em %s (%s); tentando fallback.", dev, exc)
        raise RuntimeError("Não foi possível treinar XGBRegressor para previsão epidemiológica.")

    def forecast_municipality(
        self,
        geocode: int | None = None,
        horizon_weeks: int = 4,
        df_override: pd.DataFrame | None = None,
        predominant_serotypes: list[str] | None = None,
    ) -> EpidemiologicalForecast:
        """Fetch municipal InfoDengue series, validate chronologically, and forecast future weeks."""
        target_geocode = geocode or self._settings.default_municipality_geocode
        ibge_match = self._ibge.get_by_geocode(target_geocode)
        if ibge_match is not None:
            city_name, uf = ibge_match.nome, ibge_match.uf
        else:
            city_name, uf = InfoDengueClient.resolve_municipality(target_geocode)

        if df_override is not None:
            df = InfoDengueClient._normalize_dataframe(df_override)
            data_source = "DataFrame fornecido"
        else:
            df, data_source = self._client.fetch_weekly_series(geocode=target_geocode)

        if len(df) < 20:
            raise ValueError(
                f"Série histórica insuficiente ({len(df)} semanas) para previsão em {target_geocode}."
            )

        feat_df = self._build_feature_frame(df).dropna(subset=FORECAST_FEATURES + ["target_log"])
        if len(feat_df) < 12:
            raise ValueError("Série insuficiente após construção de lags semanais.")

        # Chronological holdout evaluation (last 8 weeks or 20%)
        val_size = min(8, max(3, len(feat_df) // 5))
        train_df = feat_df.iloc[:-val_size]
        val_df = feat_df.iloc[-val_size:]

        val_model = self._fit_regressor(train_df[FORECAST_FEATURES], train_df["target_log"])
        val_pred_log = val_model.predict(val_df[FORECAST_FEATURES])
        val_true = np.expm1(val_df["target_log"].to_numpy())
        val_pred = np.maximum(0.0, np.expm1(val_pred_log))

        mae = float(mean_absolute_error(val_true, val_pred))
        mape = float(np.mean(np.abs((val_true - val_pred) / np.maximum(val_true, 1.0))) * 100.0)
        residual_std_log = float(np.std(val_df["target_log"].to_numpy() - val_pred_log))
        residual_std_log = max(residual_std_log, 0.12)

        # Refit on full series for recursive multi-step forecasting
        full_model = self._fit_regressor(feat_df[FORECAST_FEATURES], feat_df["target_log"])

        history_log = list(np.log1p(df["casos_est"].astype(float).clip(lower=0.0).to_numpy()))
        last_se = int(df["SE"].iloc[-1])
        last_cases = float(df["casos_est"].iloc[-1])
        current_rt = float(df["Rt"].iloc[-1]) if pd.notna(df["Rt"].iloc[-1]) else None

        recent_temp = float(df["tempmed"].tail(4).mean())
        recent_umid = float(df["umidmed"].tail(4).mean())
        quantiles = (
            float(df["casos_est"].quantile(0.50)),
            float(df["casos_est"].quantile(0.75)),
            float(df["casos_est"].quantile(0.90)),
        )

        points: list[ForecastWeekPoint] = []
        current_se = last_se
        rolling_rt = current_rt if current_rt is not None else 1.0

        for step in range(1, horizon_weeks + 1):
            current_se = _next_epi_week(current_se)
            week_num = current_se % 100
            row = pd.DataFrame(
                [
                    {
                        "lag_1": history_log[-1],
                        "lag_2": history_log[-2],
                        "lag_3": history_log[-3],
                        "lag_4": history_log[-4],
                        "lag_8": history_log[-8],
                        "roll_mean_4": float(np.mean(history_log[-4:])),
                        "roll_std_4": float(np.std(history_log[-4:])),
                        "growth_1w": history_log[-1] - history_log[-2],
                        "rt_lag_1": rolling_rt,
                        "tempmed": recent_temp,
                        "umidmed": recent_umid,
                        "temp_lag_2": recent_temp,
                        "umid_lag_2": recent_umid,
                        "sin_week": float(np.sin(2.0 * np.pi * week_num / 52.0)),
                        "cos_week": float(np.cos(2.0 * np.pi * week_num / 52.0)),
                    }
                ],
                columns=FORECAST_FEATURES,
            )

            pred_log = float(full_model.predict(row)[0])
            # Uncertainty widens moderately with horizon step
            margin = 1.64 * residual_std_log * np.sqrt(step)
            pred_cases = float(max(0.0, np.expm1(pred_log)))
            lower = float(max(0.0, np.expm1(pred_log - margin)))
            upper = float(max(pred_cases, np.expm1(pred_log + margin)))

            points.append(
                ForecastWeekPoint(
                    epidemiological_week=current_se,
                    predicted_cases=round(pred_cases, 1),
                    lower_bound=round(lower, 1),
                    upper_bound=round(upper, 1),
                    projected_alert_level=_alert_level_from_cases(pred_cases, quantiles),
                )
            )
            history_log.append(pred_log)

        mean_future = float(np.mean([p.predicted_cases for p in points]))
        if mean_future > last_cases * 1.10:
            trend: Literal["alta", "estavel", "queda"] = "alta"
        elif mean_future < last_cases * 0.90:
            trend = "queda"
        else:
            trend = "estavel"

        return EpidemiologicalForecast(
            municipality_geocode=target_geocode,
            municipality_name=f"{city_name}/{uf}",
            horizon_weeks=horizon_weeks,
            last_observed_week=last_se,
            last_observed_cases=round(last_cases, 1),
            current_rt=round(current_rt, 3) if current_rt is not None else None,
            trend=trend,
            predominant_serotypes=predominant_serotypes or ["DENV-1", "DENV-2", "DENV-3"],
            forecast_points=points,
            data_source=data_source,
            model_metrics={"val_mae": round(mae, 2), "val_mape_pct": round(mape, 2)},
        )
