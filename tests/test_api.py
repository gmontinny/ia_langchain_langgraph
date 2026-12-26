"""FastAPI endpoint integration tests using isolated ServiceContainer."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from dengue_ai.api.app import ServiceContainer, create_app
from dengue_ai.config import Settings
from dengue_ai.data.infodengue_client import InfoDengueClient
from dengue_ai.ml.epidemiological_forecaster import EpidemiologicalForecaster


class _StubRepo:
    def health_check(self) -> bool:
        return False

    def search(self, query: str, top_k: int = 4, category: str | None = None):
        return []

    def query_clinical_context(self, **kwargs: Any):
        return []

    def upsert_municipality_snapshot(self, **kwargs: Any) -> None:
        return None


class _OfflineInfoDengue(InfoDengueClient):
    def fetch_weekly_series(self, geocode: int = 3550308, **kwargs: Any):
        return self.generate_fallback_series(geocode=geocode, n_weeks=80), "Offline test"


def test_api_health_forecast_and_ask(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, data_dir=tmp_path, hf_device="cpu")
    container = ServiceContainer(settings=cfg)
    container.vector_repo = _StubRepo()  # type: ignore[assignment]
    container.graph_repo = _StubRepo()  # type: ignore[assignment]
    container.forecaster = EpidemiologicalForecaster(
        settings=cfg, infodengue_client=_OfflineInfoDengue(tmp_path)
    )
    # Force deterministic graph without external LLM call
    from dengue_ai.agents.graph import build_dengue_graph

    container._graph = build_dengue_graph(
        llm=None,
        vector_repo=None,
        graph_repo=None,
        classifier=container.classifier,
        forecaster=container.forecaster,
        settings=cfg,
    )

    client = TestClient(create_app(container=container))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    fc = client.post("/forecast", json={"municipality_geocode": 3550308, "horizon_weeks": 3})
    assert fc.status_code == 200
    assert len(fc.json()["forecast_points"]) == 3

    ask = client.post(
        "/ask",
        json={
            "query": "Paciente gestante com febre e petéquias, sem sinais de alarme.",
            "patient_data": {
                "age_years": 29,
                "sex": "F",
                "pregnant": True,
                "fever": True,
                "petechiae": True,
            },
        },
    )
    assert ask.status_code == 200
    body = ask.json()
    assert body["clinical_assessment"]["clinical_group"] == "B"
    assert body["clinical_assessment"]["triage_color"] == "Verde"
