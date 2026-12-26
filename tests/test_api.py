"""FastAPI endpoint integration tests using isolated ServiceContainer."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from dengue_ai.agents.graph import build_dengue_graph
from dengue_ai.api.app import ServiceContainer, create_app
from dengue_ai.config import Settings
from dengue_ai.data.ibge_client import IBGELocalitiesClient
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


def test_api_health_localities_forecast_and_ask(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, data_dir=tmp_path, hf_device="cpu")
    container = ServiceContainer(settings=cfg)
    container.ibge_client = IBGELocalitiesClient(cache_dir=tmp_path, allow_network=False)
    container.vector_repo = _StubRepo()  # type: ignore[assignment]
    container.graph_repo = _StubRepo()  # type: ignore[assignment]
    container.forecaster = EpidemiologicalForecaster(
        settings=cfg,
        infodengue_client=_OfflineInfoDengue(tmp_path),
        ibge_client=container.ibge_client,
    )
    container._graph = build_dengue_graph(
        llm=None,
        vector_repo=None,
        graph_repo=None,
        classifier=container.classifier,
        forecaster=container.forecaster,
        ibge_client=container.ibge_client,
        settings=cfg,
    )

    client = TestClient(create_app(container=container))

    # Health
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Localidades: UFs e Municípios
    ufs = client.get("/ufs")
    assert ufs.status_code == 200
    assert len(ufs.json()) == 27

    munis = client.get("/municipios", params={"uf": "MG", "busca": "belo"})
    assert munis.status_code == 200
    assert munis.json()[0]["geocode"] == 3106200
    assert munis.json()[0]["nome"] == "Belo Horizonte"

    bh = client.get("/municipios/3106200")
    assert bh.status_code == 200
    assert bh.json()["uf"] == "MG"

    missing = client.get("/municipios/9999999")
    assert missing.status_code == 404

    # Forecast usando nome + UF (sem código IBGE!)
    fc = client.post(
        "/forecast",
        json={"municipality_name": "Belo Horizonte", "uf": "MG", "horizon_weeks": 3},
    )
    assert fc.status_code == 200
    assert fc.json()["municipality_geocode"] == 3106200
    assert fc.json()["municipality_name"] == "Belo Horizonte/MG"
    assert len(fc.json()["forecast_points"]) == 3

    # Ask com triagem clínica + previsão via nome do município
    ask = client.post(
        "/ask",
        json={
            "query": "Paciente gestante com febre e petéquias em Campinas.",
            "municipality_name": "Campinas",
            "uf": "SP",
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
    assert body["epidemiological_forecast"]["municipality_geocode"] == 3509502

    # OpenAPI / Swagger pt-BR
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    spec = openapi.json()
    assert "Dengue AI — API Multiagente" in spec["info"]["title"]
    tag_names = {tag["name"] for tag in spec["tags"]}
    assert "Localidades (UFs e Municípios IBGE)" in tag_names
    assert "Orquestração Multiagente (LangGraph)" in tag_names
    assert "/ufs" in spec["paths"]
    assert "/municipios" in spec["paths"]
    assert "/municipios/{geocode}" in spec["paths"]
    ask_examples = spec["paths"]["/ask"]["post"]["requestBody"]["content"]["application/json"]["examples"]
    assert "hibrido_grupo_c_por_nome" in ask_examples
