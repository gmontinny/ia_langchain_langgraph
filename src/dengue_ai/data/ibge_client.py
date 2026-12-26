"""Cliente da API de Localidades do IBGE (27 UFs e 5.570 municípios) com cache local."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from dengue_ai.domain.schemas import MunicipalityInfo, UFInfo

logger = logging.getLogger(__name__)

IBGE_MUNICIPIOS_URL = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"

# Todas as 27 UFs oficiais do Brasil (disponíveis instantaneamente mesmo offline)
BRAZIL_UFS: tuple[UFInfo, ...] = (
    UFInfo(id=12, sigla="AC", nome="Acre", regiao="Norte"),
    UFInfo(id=27, sigla="AL", nome="Alagoas", regiao="Nordeste"),
    UFInfo(id=16, sigla="AP", nome="Amapá", regiao="Norte"),
    UFInfo(id=13, sigla="AM", nome="Amazonas", regiao="Norte"),
    UFInfo(id=29, sigla="BA", nome="Bahia", regiao="Nordeste"),
    UFInfo(id=23, sigla="CE", nome="Ceará", regiao="Nordeste"),
    UFInfo(id=53, sigla="DF", nome="Distrito Federal", regiao="Centro-Oeste"),
    UFInfo(id=32, sigla="ES", nome="Espírito Santo", regiao="Sudeste"),
    UFInfo(id=52, sigla="GO", nome="Goiás", regiao="Centro-Oeste"),
    UFInfo(id=21, sigla="MA", nome="Maranhão", regiao="Nordeste"),
    UFInfo(id=51, sigla="MT", nome="Mato Grosso", regiao="Centro-Oeste"),
    UFInfo(id=50, sigla="MS", nome="Mato Grosso do Sul", regiao="Centro-Oeste"),
    UFInfo(id=31, sigla="MG", nome="Minas Gerais", regiao="Sudeste"),
    UFInfo(id=15, sigla="PA", nome="Pará", regiao="Norte"),
    UFInfo(id=25, sigla="PB", nome="Paraíba", regiao="Nordeste"),
    UFInfo(id=41, sigla="PR", nome="Paraná", regiao="Sul"),
    UFInfo(id=26, sigla="PE", nome="Pernambuco", regiao="Nordeste"),
    UFInfo(id=22, sigla="PI", nome="Piauí", regiao="Nordeste"),
    UFInfo(id=33, sigla="RJ", nome="Rio de Janeiro", regiao="Sudeste"),
    UFInfo(id=24, sigla="RN", nome="Rio Grande do Norte", regiao="Nordeste"),
    UFInfo(id=43, sigla="RS", nome="Rio Grande do Sul", regiao="Sul"),
    UFInfo(id=11, sigla="RO", nome="Rondônia", regiao="Norte"),
    UFInfo(id=14, sigla="RR", nome="Roraima", regiao="Norte"),
    UFInfo(id=42, sigla="SC", nome="Santa Catarina", regiao="Sul"),
    UFInfo(id=35, sigla="SP", nome="São Paulo", regiao="Sudeste"),
    UFInfo(id=28, sigla="SE", nome="Sergipe", regiao="Nordeste"),
    UFInfo(id=17, sigla="TO", nome="Tocantins", regiao="Norte"),
)

UF_BY_SIGLA: dict[str, UFInfo] = {u.sigla: u for u in BRAZIL_UFS}

# Fallback mínimo (capitais + grandes polos) caso não haja internet nem cache local
FALLBACK_MUNICIPALITIES: tuple[MunicipalityInfo, ...] = (
    MunicipalityInfo(geocode=1200401, nome="Rio Branco", uf="AC", uf_nome="Acre"),
    MunicipalityInfo(geocode=2704302, nome="Maceió", uf="AL", uf_nome="Alagoas"),
    MunicipalityInfo(geocode=1600303, nome="Macapá", uf="AP", uf_nome="Amapá"),
    MunicipalityInfo(geocode=1302603, nome="Manaus", uf="AM", uf_nome="Amazonas"),
    MunicipalityInfo(geocode=2927408, nome="Salvador", uf="BA", uf_nome="Bahia"),
    MunicipalityInfo(geocode=2304400, nome="Fortaleza", uf="CE", uf_nome="Ceará"),
    MunicipalityInfo(geocode=5300108, nome="Brasília", uf="DF", uf_nome="Distrito Federal"),
    MunicipalityInfo(geocode=3205309, nome="Vitória", uf="ES", uf_nome="Espírito Santo"),
    MunicipalityInfo(geocode=5208707, nome="Goiânia", uf="GO", uf_nome="Goiás"),
    MunicipalityInfo(geocode=2111300, nome="São Luís", uf="MA", uf_nome="Maranhão"),
    MunicipalityInfo(geocode=5103403, nome="Cuiabá", uf="MT", uf_nome="Mato Grosso"),
    MunicipalityInfo(geocode=5002704, nome="Campo Grande", uf="MS", uf_nome="Mato Grosso do Sul"),
    MunicipalityInfo(geocode=3106200, nome="Belo Horizonte", uf="MG", uf_nome="Minas Gerais"),
    MunicipalityInfo(geocode=1501402, nome="Belém", uf="PA", uf_nome="Pará"),
    MunicipalityInfo(geocode=2507507, nome="João Pessoa", uf="PB", uf_nome="Paraíba"),
    MunicipalityInfo(geocode=4106902, nome="Curitiba", uf="PR", uf_nome="Paraná"),
    MunicipalityInfo(geocode=2611606, nome="Recife", uf="PE", uf_nome="Pernambuco"),
    MunicipalityInfo(geocode=2211001, nome="Teresina", uf="PI", uf_nome="Piauí"),
    MunicipalityInfo(geocode=3304557, nome="Rio de Janeiro", uf="RJ", uf_nome="Rio de Janeiro"),
    MunicipalityInfo(geocode=2408102, nome="Natal", uf="RN", uf_nome="Rio Grande do Norte"),
    MunicipalityInfo(geocode=4314902, nome="Porto Alegre", uf="RS", uf_nome="Rio Grande do Sul"),
    MunicipalityInfo(geocode=1100205, nome="Porto Velho", uf="RO", uf_nome="Rondônia"),
    MunicipalityInfo(geocode=1400100, nome="Boa Vista", uf="RR", uf_nome="Roraima"),
    MunicipalityInfo(geocode=4205407, nome="Florianópolis", uf="SC", uf_nome="Santa Catarina"),
    MunicipalityInfo(geocode=3550308, nome="São Paulo", uf="SP", uf_nome="São Paulo"),
    MunicipalityInfo(geocode=3509502, nome="Campinas", uf="SP", uf_nome="São Paulo"),
    MunicipalityInfo(geocode=2800308, nome="Aracaju", uf="SE", uf_nome="Sergipe"),
    MunicipalityInfo(geocode=1721000, nome="Palmas", uf="TO", uf_nome="Tocantins"),
)


def normalize_locality_text(text: str) -> str:
    """Remove acentos, espaços extras e converte para minúsculas para busca tolerante."""
    decomposed = unicodedata.normalize("NFKD", text.strip().lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", without_accents)


def _parse_ibge_item(item: dict[str, Any]) -> MunicipalityInfo | None:
    """Extrai geocode, nome e UF do payload JSON da API oficial do IBGE."""
    try:
        geocode = int(item["id"])
        nome = str(item["nome"]).strip()
        uf_obj = (
            item.get("microrregiao", {}).get("mesorregiao", {}).get("UF")
            or item.get("regiao-imediata", {}).get("regiao-intermediaria", {}).get("UF")
            or {}
        )
        sigla = str(uf_obj.get("sigla", "")).upper()
        if not sigla:
            uf_prefix = geocode // 100_000
            matched = next((u for u in BRAZIL_UFS if u.id == uf_prefix), None)
            sigla = matched.sigla if matched else "BR"
            uf_nome = matched.nome if matched else "Brasil"
        else:
            uf_nome = str(
                uf_obj.get("nome")
                or UF_BY_SIGLA.get(sigla, UFInfo(id=0, sigla=sigla, nome=sigla, regiao="")).nome
            )
        return MunicipalityInfo(geocode=geocode, nome=nome, uf=sigla, uf_nome=uf_nome)
    except Exception:  # noqa: BLE001
        return None


class IBGELocalitiesClient:
    """Consulta, armazena em cache e resolve UFs e municípios brasileiros via API do IBGE."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        timeout: float = 20.0,
        allow_network: bool = True,
    ) -> None:
        self._cache_dir = cache_dir or Path("data/raw")
        self._timeout = timeout
        self._allow_network = allow_network
        self._municipalities: list[MunicipalityInfo] | None = None
        self._by_geocode: dict[int, MunicipalityInfo] = {}

    @property
    def cache_path(self) -> Path:
        return self._cache_dir / "ibge_municipios.json"

    def list_ufs(self, regiao: str | None = None) -> list[UFInfo]:
        """Retorna todas as 27 UFs brasileiras (opcionalmente filtradas por região)."""
        ufs = list(BRAZIL_UFS)
        if regiao:
            target = normalize_locality_text(regiao)
            ufs = [u for u in ufs if normalize_locality_text(u.regiao) == target]
        return sorted(ufs, key=lambda u: u.sigla)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type(httpx.HTTPError),
        reraise=True,
    )
    def _download_ibge_municipalities(self) -> list[MunicipalityInfo]:
        with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
            response = client.get(IBGE_MUNICIPIOS_URL, params={"orderBy": "nome"})
            response.raise_for_status()
            payload = response.json()

        parsed = [m for item in payload if (m := _parse_ibge_item(item)) is not None]
        if not parsed:
            raise ValueError("API de Localidades do IBGE retornou lista vazia.")
        return parsed

    def _load_all(self) -> list[MunicipalityInfo]:
        if self._municipalities is not None:
            return self._municipalities

        if self.cache_path.exists():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                loaded = [MunicipalityInfo.model_validate(item) for item in raw]
                if loaded:
                    self._municipalities = loaded
                    self._by_geocode = {m.geocode: m for m in loaded}
                    return self._municipalities
            except Exception as exc:  # noqa: BLE001
                logger.warning("Cache IBGE corrompido (%s); recarregando.", exc)

        if self._allow_network:
            try:
                downloaded = self._download_ibge_municipalities()
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(
                    json.dumps([m.model_dump() for m in downloaded], ensure_ascii=False),
                    encoding="utf-8",
                )
                logger.info(
                    "Baixados %d municípios brasileiros da API do IBGE (cache: %s).",
                    len(downloaded),
                    self.cache_path,
                )
                self._municipalities = downloaded
                self._by_geocode = {m.geocode: m for m in downloaded}
                return self._municipalities
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falha ao consultar API do IBGE (%s); usando lista fallback.", exc)

        self._municipalities = list(FALLBACK_MUNICIPALITIES)
        self._by_geocode = {m.geocode: m for m in self._municipalities}
        return self._municipalities

    def get_by_geocode(self, geocode: int) -> MunicipalityInfo | None:
        """Retorna os metadados oficiais de um município a partir do código IBGE de 7 dígitos."""
        self._load_all()
        return self._by_geocode.get(int(geocode))

    def search_municipalities(
        self,
        uf: str | None = None,
        busca: str | None = None,
        limite: int = 50,
    ) -> list[MunicipalityInfo]:
        """Filtra municípios por UF e/ou trecho do nome (sem diferenciação de acentos)."""
        items = self._load_all()
        if uf:
            uf_clean = uf.strip().upper()
            items = [m for m in items if m.uf == uf_clean]

        if busca:
            q = normalize_locality_text(busca)
            exact: list[MunicipalityInfo] = []
            prefix: list[MunicipalityInfo] = []
            contains: list[MunicipalityInfo] = []
            for m in items:
                norm_name = normalize_locality_text(m.nome)
                if norm_name == q:
                    exact.append(m)
                elif norm_name.startswith(q):
                    prefix.append(m)
                elif q in norm_name:
                    contains.append(m)
            items = exact + prefix + contains

        return items[:limite]

    def resolve_municipality(
        self,
        geocode: int | None = None,
        name: str | None = None,
        uf: str | None = None,
    ) -> MunicipalityInfo | None:
        """Resolve um município por código IBGE ou por nome (aceitando 'Cidade/UF' ou 'Cidade - UF')."""
        if geocode is not None:
            found = self.get_by_geocode(geocode)
            if found is not None:
                return found

        if not name or not name.strip():
            return None

        raw_name = name.strip()
        resolved_uf = uf.strip().upper() if uf else None

        # Suporta formatos "Belo Horizonte/MG", "Belo Horizonte - MG", "Belo Horizonte, MG"
        match = re.match(r"^(.*?)\s*(?:/|-|,)\s*([A-Za-z]{2})$", raw_name)
        if match:
            candidate_uf = match.group(2).upper()
            if candidate_uf in UF_BY_SIGLA:
                raw_name = match.group(1).strip()
                resolved_uf = resolved_uf or candidate_uf

        candidates = self.search_municipalities(uf=resolved_uf, busca=raw_name, limite=10)
        if not candidates:
            return None

        norm_target = normalize_locality_text(raw_name)
        for cand in candidates:
            if normalize_locality_text(cand.nome) == norm_target:
                return cand
        return candidates[0]

    def detect_municipality_in_text(self, text: str) -> MunicipalityInfo | None:
        """Identifica menção a um município brasileiro em texto livre (priorizando nomes mais longos)."""
        if not text or not text.strip():
            return None

        norm_text = f" {normalize_locality_text(text)} "
        # Verifica se há sigla de UF explícita no texto (ex.: "/MG", "- SP")
        uf_hint: str | None = None
        uf_match = re.search(r"(?:/|-|\s)([a-z]{2})(?:\b|\s|[?.!,])", norm_text)
        if uf_match and uf_match.group(1).upper() in UF_BY_SIGLA:
            uf_hint = uf_match.group(1).upper()

        items = self._load_all()
        # Evita falsos positivos com nomes muito curtos (<= 3 chars)
        candidates: list[MunicipalityInfo] = []
        for m in items:
            norm_name = normalize_locality_text(m.nome)
            if len(norm_name) <= 3:
                continue
            if f" {norm_name} " in norm_text or re.search(rf"\b{re.escape(norm_name)}\b", norm_text):
                candidates.append(m)

        if not candidates:
            return None

        if uf_hint:
            uf_candidates = [c for c in candidates if c.uf == uf_hint]
            if uf_candidates:
                candidates = uf_candidates

        # Prefere o nome mais específico (maior comprimento), depois capitais conhecidas
        fallback_codes = {m.geocode for m in FALLBACK_MUNICIPALITIES}
        candidates.sort(
            key=lambda m: (len(normalize_locality_text(m.nome)), m.geocode in fallback_codes),
            reverse=True,
        )
        return candidates[0]
