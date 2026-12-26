"""Knowledge base document chunking (for Qdrant) and clinical ontology seed (for Neo4j)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

CLINICAL_ONTOLOGY: dict[str, Any] = {
    "clinical_groups": [
        {
            "code": "A",
            "color": "Azul",
            "care_setting": "Ambulatorial (domicílio)",
            "hydration": "Oral 60 mL/kg/dia (1/3 SRO + 2/3 líquidos caseiros)",
            "summary": "Sem sinais de alarme, sem sangramento de pele, sem comorbidades ou risco social.",
        },
        {
            "code": "B",
            "color": "Verde",
            "care_setting": "Observação na unidade até hemograma (2-4h)",
            "hydration": "Oral supervisionada 60 mL/kg/dia enquanto aguarda hemograma",
            "summary": "Sangramento de pele/prova do laço+ ou comorbidades/gestação/<2 anos/>=65 anos.",
        },
        {
            "code": "C",
            "color": "Amarelo",
            "care_setting": "Internação hospitalar (enfermaria/observação intensiva >=48h)",
            "hydration": "Venosa imediata: SF 0,9% ou Ringer Lactato 10 mL/kg na 1ª hora",
            "summary": "Presença de pelo menos um sinal de alarme (extravasamento plasmático).",
        },
        {
            "code": "D",
            "color": "Vermelho",
            "care_setting": "Internação imediata em UTI / sala de estabilização",
            "hydration": "Venosa de emergência: 20 mL/kg em até 20 minutos (até 3x)",
            "summary": "Dengue grave: choque circulatório, sangramento grave ou disfunção orgânica.",
        },
    ],
    "serotypes": [
        {
            "code": "DENV-1",
            "genotypes": "Genótipos I a V (V predominante nas Américas)",
            "epidemiological_note": "Historicamene o sorotipo de maior circulação contínua no Brasil.",
            "secondary_infection_risk": "Infecções subsequentes por DENV-2 ou DENV-3 elevam risco de gravidade.",
        },
        {
            "code": "DENV-2",
            "genotypes": "Americano, Asiático-Americano, Cosmopolita (introdução recente no Brasil)",
            "epidemiological_note": "Frequentemente associado a maiores taxas de hospitalização e formas graves.",
            "secondary_infection_risk": "Alto risco de formas graves em infecção secundária (ADE).",
        },
        {
            "code": "DENV-3",
            "genotypes": "Genótipos I a V (reemergência recente do Genótipo III no Brasil)",
            "epidemiological_note": "Baixa imunidade populacional após anos de baixa circulação favorece surtos explosivos.",
            "secondary_infection_risk": "Elevado potencial epidêmico e risco aumentado de gravidade em infecção secundária.",
        },
        {
            "code": "DENV-4",
            "genotypes": "Genótipos I e II",
            "epidemiological_note": "Circulação geralmente mais focal, mas contribui para co-circulação e infecções secundárias.",
            "secondary_infection_risk": "Risco moderado a alto dependendo da sequência sorotípica prévia.",
        },
    ],
    "symptoms": [
        {"sinan_col": "FEBRE", "name": "Febre", "severity_tier": "clássico", "indicates_group": "A"},
        {"sinan_col": "MIALGIA", "name": "Mialgia", "severity_tier": "clássico", "indicates_group": "A"},
        {"sinan_col": "CEFALEIA", "name": "Cefaleia", "severity_tier": "clássico", "indicates_group": "A"},
        {
            "sinan_col": "DOR_RETRO",
            "name": "Dor retro-orbital",
            "severity_tier": "clássico",
            "indicates_group": "A",
        },
        {
            "sinan_col": "PETEQUIA_N",
            "name": "Petéquias / sangramento de pele",
            "severity_tier": "grupo_b",
            "indicates_group": "B",
        },
        {
            "sinan_col": "LACO",
            "name": "Prova do laço positiva",
            "severity_tier": "grupo_b",
            "indicates_group": "B",
        },
        {
            "sinan_col": "ALRM_ABDOM",
            "name": "Dor abdominal intensa e contínua",
            "severity_tier": "alarme",
            "indicates_group": "C",
        },
        {
            "sinan_col": "ALRM_VOM",
            "name": "Vômitos persistentes",
            "severity_tier": "alarme",
            "indicates_group": "C",
        },
        {
            "sinan_col": "ALRM_HIPOT",
            "name": "Hipotensão postural / lipotimia",
            "severity_tier": "alarme",
            "indicates_group": "C",
        },
        {
            "sinan_col": "ALRM_SANG",
            "name": "Sangramento de mucosa",
            "severity_tier": "alarme",
            "indicates_group": "C",
        },
        {
            "sinan_col": "ALRM_LETAR",
            "name": "Letargia ou irritabilidade",
            "severity_tier": "alarme",
            "indicates_group": "C",
        },
        {
            "sinan_col": "ALRM_HEPAT",
            "name": "Hepatomegalia > 2 cm",
            "severity_tier": "alarme",
            "indicates_group": "C",
        },
        {
            "sinan_col": "ALRM_LIQ",
            "name": "Acúmulo de líquidos",
            "severity_tier": "alarme",
            "indicates_group": "C",
        },
        {
            "sinan_col": "ALRM_HEMAT",
            "name": "Aumento progressivo do hematócrito",
            "severity_tier": "alarme",
            "indicates_group": "C",
        },
        {
            "sinan_col": "GRAV_HIPOT",
            "name": "Choque circulatório",
            "severity_tier": "gravidade",
            "indicates_group": "D",
        },
        {
            "sinan_col": "GRAV_SANG",
            "name": "Sangramento grave",
            "severity_tier": "gravidade",
            "indicates_group": "D",
        },
        {
            "sinan_col": "GRAV_ORGAO",
            "name": "Disfunção grave de órgãos",
            "severity_tier": "gravidade",
            "indicates_group": "D",
        },
    ],
    "comorbidities": [
        {"sinan_col": "DIABETES", "name": "Diabetes mellitus", "minimum_group": "B"},
        {"sinan_col": "HIPERTENSA", "name": "Hipertensão arterial", "minimum_group": "B"},
        {"sinan_col": "RENAL", "name": "Doença renal crônica", "minimum_group": "B"},
        {"sinan_col": "HEMATOLOG", "name": "Doença hematológica crônica", "minimum_group": "B"},
        {"sinan_col": "HEPATOPAT", "name": "Hepatopatia", "minimum_group": "B"},
        {"sinan_col": "AUTO_IMUNE", "name": "Doença autoimune", "minimum_group": "B"},
        {"sinan_col": "CS_GESTANT", "name": "Gestação", "minimum_group": "B"},
    ],
}


def load_knowledge_documents(knowledge_dir: Path) -> list[Document]:
    """Load Markdown, TXT, and PDF files from knowledge_base/ and split into RAG chunks."""
    if not knowledge_dir.exists():
        logger.warning("Diretório da base de conhecimento não encontrado: %s", knowledge_dir)
        return []

    raw_docs: list[Document] = []
    for path in sorted(knowledge_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        category = "sinan_dictionary" if "sinan" in path.stem.lower() else "clinical_protocol"

        if suffix in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
            raw_docs.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "category": category},
                )
            )
        elif suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            for idx, page in enumerate(reader.pages, start=1):
                content = (page.extract_text() or "").strip()
                if content:
                    raw_docs.append(
                        Document(
                            page_content=content,
                            metadata={"source": path.name, "page": idx, "category": category},
                        )
                    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=120,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(raw_docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    logger.info("Carregados %d chunks a partir de %d documentos.", len(chunks), len(raw_docs))
    return chunks
