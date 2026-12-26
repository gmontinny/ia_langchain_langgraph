"""Client for the official InfoDengue API (Fiocruz/FGV) with local Parquet caching."""

from __future__ import annotations

import logging
from io import StringIO
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

INFODENGUE_URL = "https://info.dengue.mat.br/api/alertcity"

BRAZIL_CAPITALS: dict[int, tuple[str, str]] = {
    3550308: ("São Paulo", "SP"),
    3304557: ("Rio de Janeiro", "RJ"),
    3106200: ("Belo Horizonte", "MG"),
    5300108: ("Brasília", "DF"),
    2927408: ("Salvador", "BA"),
    2304400: ("Fortaleza", "CE"),
    2611606: ("Recife", "PE"),
    4106902: ("Curitiba", "PR"),
    4314902: ("Porto Alegre", "RS"),
    1302603: ("Manaus", "AM"),
    5208707: ("Goiânia", "GO"),
}

ALERT_LEVEL_MAP = {1: "verde", 2: "amarelo", 3: "laranja", 4: "vermelho"}


class InfoDengueClient:
    """Fetches weekly dengue + climate time series from InfoDengue API with local caching."""

    def __init__(self, cache_dir: Path | None = None, timeout: float = 20.0) -> None:
        self._cache_dir = cache_dir or Path("data/raw")
        self._timeout = timeout

    @staticmethod
    def resolve_municipality(geocode: int) -> tuple[str, str]:
        return BRAZIL_CAPITALS.get(geocode, (f"Município {geocode}", "BR"))

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        retry=retry_if_exception_type(httpx.HTTPError),
        reraise=True,
    )
    def _download_csv(self, params: dict[str, str | int]) -> str:
        with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
            response = client.get(INFODENGUE_URL, params=params)
            response.raise_for_status()
            return response.text

    def fetch_weekly_series(
        self,
        geocode: int = 3550308,
        ey_start: int = 2022,
        ey_end: int = 2025,
        ew_start: int = 1,
        ew_end: int = 52,
        disease: str = "dengue",
        use_cache: bool = True,
        allow_fallback: bool = True,
    ) -> tuple[pd.DataFrame, str]:
        """Download or load cached weekly series from InfoDengue.

        Returns a tuple `(dataframe, source_label)`.
        """
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_dir / f"infodengue_{disease}_{geocode}_{ey_start}_{ey_end}.parquet"

        if use_cache and cache_path.exists():
            df = pd.read_parquet(cache_path)
            if not df.empty:
                logger.info("InfoDengue carregado do cache local: %s (%d semanas)", cache_path, len(df))
                return df, f"InfoDengue (cache: {cache_path.name})"

        params: dict[str, str | int] = {
            "geocode": geocode,
            "disease": disease,
            "format": "csv",
            "ew_start": ew_start,
            "ew_end": ew_end,
            "ey_start": ey_start,
            "ey_end": ey_end,
        }

        try:
            csv_text = self._download_csv(params)
            df = pd.read_csv(StringIO(csv_text))
            df = self._normalize_dataframe(df)
            if df.empty:
                raise ValueError("API do InfoDengue retornou tabela vazia.")
            df.to_parquet(cache_path, index=False)
            logger.info("Baixadas %d semanas reais da API InfoDengue (IBGE %d).", len(df), geocode)
            return df, "InfoDengue API (Fiocruz/FGV)"
        except Exception as exc:  # noqa: BLE001
            if not allow_fallback:
                raise
            logger.warning(
                "Falha ao consultar InfoDengue (%s). Usando série sazonal sintética de fallback.",
                exc,
            )
            return self.generate_fallback_series(geocode=geocode, n_weeks=156), "Fallback sintético sazonal"

    @staticmethod
    def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column types, chronological order, and missing values."""
        if df.empty:
            return df
        df = df.copy()
        if "SE" in df.columns:
            df = df.sort_values("SE").reset_index(drop=True)
        elif "data_iniSE" in df.columns:
            df = df.sort_values("data_iniSE").reset_index(drop=True)

        numeric_cols = [
            "SE",
            "casos",
            "casos_est",
            "p_rt1",
            "Rt",
            "nivel",
            "tempmin",
            "tempmed",
            "tempmax",
            "umidmin",
            "umidmed",
            "umidmax",
            "p_inc100k",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Fill climate gaps smoothly via interpolation
        for climate_col in ("tempmed", "tempmin", "tempmax", "umidmed", "umidmin", "umidmax"):
            if climate_col in df.columns:
                df[climate_col] = df[climate_col].interpolate().bfill().ffill()
            else:
                df[climate_col] = 25.0 if "temp" in climate_col else 72.0

        if "casos" not in df.columns:
            df["casos"] = 0.0
        df["casos"] = df["casos"].fillna(0.0).clip(lower=0.0)

        if "casos_est" not in df.columns:
            df["casos_est"] = df["casos"]
        else:
            df["casos_est"] = df["casos_est"].fillna(df["casos"]).clip(lower=0.0)

        if "Rt" not in df.columns:
            df["Rt"] = 1.0
        else:
            df["Rt"] = df["Rt"].fillna(1.0)

        if "nivel" not in df.columns:
            df["nivel"] = 1
        else:
            df["nivel"] = df["nivel"].fillna(1).astype(int)

        return df

    @staticmethod
    def generate_fallback_series(geocode: int = 3550308, n_weeks: int = 156) -> pd.DataFrame:
        """Generate realistic Brazilian dengue seasonal + climate time series for offline dev/tests."""
        rng = np.random.default_rng(geocode % 10_000)
        weeks = np.arange(n_weeks)
        week_of_year = (weeks % 52) + 1
        year = 2022 + (weeks // 52)
        se = year * 100 + week_of_year

        # Brazilian seasonal peak typically around epidemiological weeks 10-20 (March-May)
        seasonality = np.exp(-0.5 * ((week_of_year - 14) / 7.5) ** 2)
        tempmed = 22.0 + 4.5 * np.cos(2 * np.pi * (week_of_year - 6) / 52) + rng.normal(0, 1.0, n_weeks)
        umidmed = 68.0 + 12.0 * np.cos(2 * np.pi * (week_of_year - 8) / 52) + rng.normal(0, 3.0, n_weeks)

        base_cases = 80.0 + 1400.0 * seasonality * (1.0 + 0.25 * (year - 2022))
        noise = rng.normal(1.0, 0.12, n_weeks).clip(0.5, 1.8)
        casos = np.round(np.maximum(5.0, base_cases * noise))
        rt = np.clip(1.0 + 0.55 * np.gradient(np.log1p(casos)), 0.4, 2.6)
        nivel = np.select(
            [casos >= 900, casos >= 450, casos >= 180],
            [4, 3, 2],
            default=1,
        )

        return pd.DataFrame(
            {
                "SE": se,
                "casos": casos,
                "casos_est": casos * 1.04,
                "Rt": np.round(rt, 3),
                "nivel": nivel,
                "tempmin": np.round(tempmed - 4.0, 2),
                "tempmed": np.round(tempmed, 2),
                "tempmax": np.round(tempmed + 5.0, 2),
                "umidmin": np.round(np.clip(umidmed - 15.0, 20, 95), 2),
                "umidmed": np.round(np.clip(umidmed, 30, 98), 2),
                "umidmax": np.round(np.clip(umidmed + 10.0, 40, 100), 2),
            }
        )
