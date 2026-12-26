"""Tests for IBGE localities client (UFs, municipalities, accent-insensitive search, text detection)."""

from pathlib import Path

from dengue_ai.data.ibge_client import IBGELocalitiesClient


def test_list_all_27_ufs_and_filter_by_region(tmp_path: Path) -> None:
    ibge = IBGELocalitiesClient(cache_dir=tmp_path, allow_network=False)
    all_ufs = ibge.list_ufs()
    assert len(all_ufs) == 27
    sudeste = ibge.list_ufs(regiao="Sudeste")
    assert {u.sigla for u in sudeste} == {"ES", "MG", "RJ", "SP"}


def test_resolve_municipality_by_name_uf_and_slash_format(tmp_path: Path) -> None:
    ibge = IBGELocalitiesClient(cache_dir=tmp_path, allow_network=False)

    bh = ibge.resolve_municipality(name="Belo Horizonte", uf="MG")
    assert bh is not None
    assert bh.geocode == 3106200
    assert bh.uf == "MG"

    campinas = ibge.resolve_municipality(name="Campinas/SP")
    assert campinas is not None
    assert campinas.geocode == 3509502

    sp_sem_acento = ibge.resolve_municipality(name="sao paulo")
    assert sp_sem_acento is not None
    assert sp_sem_acento.geocode == 3550308


def test_detect_municipality_in_free_text(tmp_path: Path) -> None:
    ibge = IBGELocalitiesClient(cache_dir=tmp_path, allow_network=False)
    detected = ibge.detect_municipality_in_text(
        "Paciente com febre e dor abdominal em Belo Horizonte. Qual a tendência?"
    )
    assert detected is not None
    assert detected.geocode == 3106200
    assert detected.uf == "MG"
