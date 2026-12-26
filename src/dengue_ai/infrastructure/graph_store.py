"""Neo4j Knowledge Graph repository for clinical-epidemiological GraphRAG."""

from __future__ import annotations

import logging
from typing import Any

from neo4j import Driver, GraphDatabase

from dengue_ai.config import Settings, get_settings

logger = logging.getLogger(__name__)


class Neo4jGraphRepository:
    """Manages Neo4j ontology ingestion and structured Cypher queries for Dengue."""

    def __init__(self, settings: Settings | None = None, driver: Driver | None = None) -> None:
        self._settings = settings or get_settings()
        self._driver = driver

    def _get_driver(self) -> Driver:
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                self._settings.neo4j_uri,
                auth=(
                    self._settings.neo4j_user,
                    self._settings.neo4j_password.get_secret_value(),
                ),
            )
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def health_check(self) -> bool:
        try:
            with self._get_driver().session() as session:
                result = session.run("RETURN 1 AS ok").single()
                return bool(result and result["ok"] == 1)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Neo4j indisponível: %s", exc)
            return False

    def init_constraints(self) -> None:
        """Create uniqueness constraints idempotently."""
        statements = [
            "CREATE CONSTRAINT clinical_group_code IF NOT EXISTS "
            "FOR (g:ClinicalGroup) REQUIRE g.code IS UNIQUE",
            "CREATE CONSTRAINT serotype_code IF NOT EXISTS FOR (s:Serotype) REQUIRE s.code IS UNIQUE",
            "CREATE CONSTRAINT symptom_sinan IF NOT EXISTS FOR (sym:Symptom) REQUIRE sym.sinan_col IS UNIQUE",
            "CREATE CONSTRAINT comorbidity_sinan IF NOT EXISTS "
            "FOR (c:Comorbidity) REQUIRE c.sinan_col IS UNIQUE",
            "CREATE CONSTRAINT municipality_geocode IF NOT EXISTS "
            "FOR (m:Municipality) REQUIRE m.geocode IS UNIQUE",
        ]
        with self._get_driver().session() as session:
            for stmt in statements:
                session.run(stmt)

    def seed_clinical_ontology(self, ontology: dict[str, Any]) -> dict[str, int]:
        """Populate Neo4j with Dengue serotypes, clinical groups, symptoms, and conducts."""
        self.init_constraints()
        counts = {"groups": 0, "serotypes": 0, "symptoms": 0, "comorbidities": 0}

        with self._get_driver().session() as session:
            for group in ontology["clinical_groups"]:
                session.run(
                    """
                    MERGE (g:ClinicalGroup {code: $code})
                    SET g.color = $color,
                        g.care_setting = $care_setting,
                        g.hydration = $hydration,
                        g.summary = $summary
                    """,
                    **group,
                )
                counts["groups"] += 1

            for serotype in ontology["serotypes"]:
                session.run(
                    """
                    MERGE (s:Serotype {code: $code})
                    SET s.genotypes = $genotypes,
                        s.epidemiological_note = $epidemiological_note,
                        s.secondary_infection_risk = $secondary_infection_risk
                    """,
                    **serotype,
                )
                counts["serotypes"] += 1

            for sym in ontology["symptoms"]:
                session.run(
                    """
                    MERGE (sym:Symptom {sinan_col: $sinan_col})
                    SET sym.name = $name, sym.severity_tier = $severity_tier
                    WITH sym
                    MATCH (g:ClinicalGroup {code: $indicates_group})
                    MERGE (sym)-[:INDICATES_GROUP]->(g)
                    """,
                    **sym,
                )
                counts["symptoms"] += 1

            for com in ontology["comorbidities"]:
                session.run(
                    """
                    MERGE (c:Comorbidity {sinan_col: $sinan_col})
                    SET c.name = $name
                    WITH c
                    MATCH (g:ClinicalGroup {code: $minimum_group})
                    MERGE (c)-[:REQUIRES_MINIMUM_GROUP]->(g)
                    """,
                    **com,
                )
                counts["comorbidities"] += 1

        logger.info("Ontologia clínica inserida no Neo4j: %s", counts)
        return counts

    def upsert_municipality_snapshot(
        self,
        geocode: int,
        name: str,
        uf: str,
        last_week: int,
        cases: float,
        rt: float | None,
        alert_level: str,
        predominant_serotypes: list[str],
    ) -> None:
        """Store municipality epidemiological state and predominant serotypes in the graph."""
        with self._get_driver().session() as session:
            session.run(
                """
                MERGE (m:Municipality {geocode: $geocode})
                SET m.name = $name,
                    m.uf = $uf,
                    m.last_week = $last_week,
                    m.last_cases = $cases,
                    m.current_rt = $rt,
                    m.alert_level = $alert_level
                """,
                geocode=geocode,
                name=name,
                uf=uf,
                last_week=last_week,
                cases=cases,
                rt=rt,
                alert_level=alert_level,
            )
            for code in predominant_serotypes:
                session.run(
                    """
                    MATCH (m:Municipality {geocode: $geocode})
                    MERGE (s:Serotype {code: $code})
                    MERGE (m)-[:CIRCULATES_SEROTYPE]->(s)
                    """,
                    geocode=geocode,
                    code=code,
                )

    def query_clinical_context(
        self,
        sinan_columns: list[str],
        serotype: str | None = None,
        geocode: int | None = None,
    ) -> list[str]:
        """Retrieve human-readable GraphRAG insights via deterministic Cypher traversals."""
        insights: list[str] = []
        with self._get_driver().session() as session:
            if sinan_columns:
                records = session.run(
                    """
                    MATCH (sym:Symptom)-[:INDICATES_GROUP]->(g:ClinicalGroup)
                    WHERE sym.sinan_col IN $cols
                    RETURN sym.name AS symptom, sym.severity_tier AS tier,
                           g.code AS group_code, g.care_setting AS care_setting,
                           g.hydration AS hydration
                    ORDER BY g.code DESC
                    """,
                    cols=sinan_columns,
                )
                for r in records:
                    insights.append(
                        f"Sintoma '{r['symptom']}' ({r['tier']}) -> Grupo {r['group_code']} "
                        f"({r['care_setting']}; hidratação: {r['hydration']})."
                    )

                com_records = session.run(
                    """
                    MATCH (c:Comorbidity)-[:REQUIRES_MINIMUM_GROUP]->(g:ClinicalGroup)
                    WHERE c.sinan_col IN $cols
                    RETURN c.name AS comorbidity, g.code AS group_code, g.care_setting AS setting
                    """,
                    cols=sinan_columns,
                )
                for r in com_records:
                    insights.append(
                        f"Comorbidade '{r['comorbidity']}' exige no mínimo Grupo {r['group_code']} "
                        f"({r['setting']})."
                    )

            if serotype and serotype != "DESCONHECIDO":
                rec = session.run(
                    """
                    MATCH (s:Serotype {code: $code})
                    RETURN s.code AS code, s.genotypes AS genotypes,
                           s.epidemiological_note AS note,
                           s.secondary_infection_risk AS risk
                    """,
                    code=serotype,
                ).single()
                if rec:
                    insights.append(
                        f"Sorotipo {rec['code']} (genótipos: {rec['genotypes']}): "
                        f"{rec['note']} Risco em infecção secundária: {rec['risk']}"
                    )

            if geocode is not None:
                m_rec = session.run(
                    """
                    MATCH (m:Municipality {geocode: $geocode})
                    OPTIONAL MATCH (m)-[:CIRCULATES_SEROTYPE]->(s:Serotype)
                    RETURN m.name AS name, m.uf AS uf, m.alert_level AS alert,
                           m.current_rt AS rt, collect(s.code) AS serotypes
                    """,
                    geocode=geocode,
                ).single()
                if m_rec:
                    seros = ", ".join(m_rec["serotypes"]) if m_rec["serotypes"] else "não informado"
                    insights.append(
                        f"Município {m_rec['name']}/{m_rec['uf']} (IBGE {geocode}): "
                        f"alerta={m_rec['alert']}, Rt={m_rec['rt']}, sorotipos={seros}."
                    )

        return insights
