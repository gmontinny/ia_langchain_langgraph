"""Data ingestion, InfoDengue API client, SINAN preprocessing, and knowledge base loaders."""

from dengue_ai.data.ibge_client import BRAZIL_UFS, IBGELocalitiesClient
from dengue_ai.data.infodengue_client import BRAZIL_CAPITALS, InfoDengueClient
from dengue_ai.data.knowledge_seed import CLINICAL_ONTOLOGY, load_knowledge_documents
from dengue_ai.data.sinan_loader import (
    CLINICAL_FEATURE_COLUMNS,
    generate_bootstrap_sinan_dataset,
    load_sinan_dataset,
    patient_input_to_feature_row,
)

__all__ = [
    "BRAZIL_CAPITALS",
    "BRAZIL_UFS",
    "CLINICAL_FEATURE_COLUMNS",
    "CLINICAL_ONTOLOGY",
    "IBGELocalitiesClient",
    "InfoDengueClient",
    "generate_bootstrap_sinan_dataset",
    "load_knowledge_documents",
    "load_sinan_dataset",
    "patient_input_to_feature_row",
]
