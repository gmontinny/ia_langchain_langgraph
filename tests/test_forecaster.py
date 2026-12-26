"""Tests for InfoDengue fallback series and multi-horizon epidemiological forecaster."""

from pathlib import Path

from dengue_ai.config import Settings
from dengue_ai.data.infodengue_client import InfoDengueClient
from dengue_ai.ml.epidemiological_forecaster import EpidemiologicalForecaster


def test_epidemiological_forecaster_outputs_valid_horizon(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, data_dir=tmp_path, hf_device="cpu")
    df = InfoDengueClient.generate_fallback_series(geocode=3550308, n_weeks=120)
    forecaster = EpidemiologicalForecaster(settings=cfg)

    forecast = forecaster.forecast_municipality(
        geocode=3550308,
        horizon_weeks=4,
        df_override=df,
        predominant_serotypes=["DENV-1", "DENV-3"],
    )

    assert forecast.municipality_geocode == 3550308
    assert forecast.municipality_name == "São Paulo/SP"
    assert len(forecast.forecast_points) == 4
    assert forecast.trend in {"alta", "estavel", "queda"}
    assert "val_mae" in forecast.model_metrics
    for pt in forecast.forecast_points:
        assert pt.predicted_cases >= 0.0
        assert pt.lower_bound <= pt.predicted_cases <= pt.upper_bound
        assert pt.projected_alert_level in {"verde", "amarelo", "laranja", "vermelho"}
