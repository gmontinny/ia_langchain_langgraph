"""Rich Typer CLI for ingesting Qdrant/Neo4j, training GPU models, and running LangGraph queries."""

from __future__ import annotations

import json
import uuid

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dengue_ai.agents.graph import build_dengue_graph
from dengue_ai.config import get_settings
from dengue_ai.data.ibge_client import IBGELocalitiesClient
from dengue_ai.data.knowledge_seed import CLINICAL_ONTOLOGY, load_knowledge_documents
from dengue_ai.domain.schemas import PatientClinicalInput
from dengue_ai.infrastructure.graph_store import Neo4jGraphRepository
from dengue_ai.infrastructure.llm_factory import build_chat_model
from dengue_ai.infrastructure.vector_store import QdrantVectorRepository
from dengue_ai.logging_config import setup_logging
from dengue_ai.ml.clinical_classifier import ClinicalSeverityClassifier
from dengue_ai.ml.epidemiological_forecaster import EpidemiologicalForecaster

app = typer.Typer(
    name="dengue-ai",
    help="CLI do sistema multiagente LangChain + LangGraph para Dengue (GPU/Qdrant/Neo4j).",
    no_args_is_help=True,
)
console = Console()


@app.command("check-gpu")
def check_gpu() -> None:
    """Verifica disponibilidade da GPU NVIDIA (CUDA), Qdrant, Neo4j e provedor LLM."""
    settings = get_settings()
    device = settings.resolve_torch_device()
    gpu_name = "CPU"
    vram = "-"
    if device == "cuda":
        import torch

        gpu_name = torch.cuda.get_device_name(0)
        vram = f"{torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB"

    qdrant_ok = QdrantVectorRepository(settings=settings).health_check()
    neo4j_repo = Neo4jGraphRepository(settings=settings)
    neo4j_ok = neo4j_repo.health_check()
    neo4j_repo.close()

    table = Table(title="Diagnóstico do Ambiente Dengue AI")
    table.add_column("Componente", style="cyan")
    table.add_column("Status / Valor", style="green")
    table.add_row("Compute Device", f"{device} ({gpu_name}, VRAM: {vram})")
    table.add_row(
        "LLM Provider", f"{settings.vlm_provider} (Ollama text: {settings.effective_ollama_text_model})"
    )
    table.add_row("Embedding Provider", f"{settings.embedding_provider} ({settings.hf_embedding_model})")
    table.add_row("Qdrant", f"{'OK' if qdrant_ok else 'OFFLINE'} ({settings.qdrant_url})")
    table.add_row("Neo4j", f"{'OK' if neo4j_ok else 'OFFLINE'} ({settings.neo4j_uri})")
    console.print(table)


@app.command("ingest")
def ingest() -> None:
    """Vetoriza os protocolos clínicos no Qdrant (usando GPU) e popula o grafo no Neo4j."""
    settings = get_settings()
    setup_logging(settings.log_level)

    docs = load_knowledge_documents(settings.knowledge_base_dir)
    vector_repo = QdrantVectorRepository(settings=settings)
    qdrant_count = vector_repo.upsert_documents(docs)

    graph_repo = Neo4jGraphRepository(settings=settings)
    neo4j_counts = graph_repo.seed_clinical_ontology(CLINICAL_ONTOLOGY)
    graph_repo.close()

    console.print(
        Panel.fit(
            f"[bold green]Ingestão concluída![/bold green]\n"
            f"- Qdrant chunks indexados: {qdrant_count}\n"
            f"- Neo4j ontologia: {neo4j_counts}",
            title="Qdrant + Neo4j",
        )
    )


@app.command("train")
def train() -> None:
    """Treina e salva o classificador clínico XGBoost (GPU/CUDA) no esquema SINAN."""
    settings = get_settings()
    setup_logging(settings.log_level)
    classifier = ClinicalSeverityClassifier(settings=settings)
    result = classifier.train()
    console.print_json(json.dumps(result, ensure_ascii=False))


@app.command("municipios")
def municipios(
    uf: str | None = typer.Option(None, help="Sigla da UF com 2 letras (ex: MG, SP)."),
    busca: str | None = typer.Option(None, help="Trecho do nome da cidade (ex: belo, campinas)."),
    limite: int = typer.Option(20, min=1, max=200, help="Limite de resultados."),
) -> None:
    """Pesquisa municípios brasileiros e seus códigos IBGE de 7 dígitos."""
    settings = get_settings()
    ibge = IBGELocalitiesClient(cache_dir=settings.raw_data_dir)
    results = ibge.search_municipalities(uf=uf, busca=busca, limite=limite)
    table = Table(title=f"Municípios IBGE ({len(results)} exibidos)")
    table.add_column("Código IBGE", style="cyan")
    table.add_column("Município", style="green")
    table.add_column("UF", style="yellow")
    for m in results:
        table.add_row(str(m.geocode), m.nome, f"{m.uf} ({m.uf_nome})")
    console.print(table)


@app.command("forecast")
def forecast(
    geocode: int | None = typer.Option(None, help="Código IBGE de 7 dígitos (opcional se passar --cidade)."),
    cidade: str | None = typer.Option(
        None, help="Nome do município (ex: 'Belo Horizonte' ou 'Campinas/SP')."
    ),
    uf: str | None = typer.Option(None, help="Sigla opcional da UF (ex: MG, SP)."),
    horizon: int = typer.Option(4, min=1, max=12, help="Número de semanas futuras."),
) -> None:
    """Executa previsão epidemiológica municipal com dados da API InfoDengue + XGBoost."""
    settings = get_settings()
    setup_logging(settings.log_level)
    ibge = IBGELocalitiesClient(cache_dir=settings.raw_data_dir)
    target_geocode = geocode
    if target_geocode is None and cidade:
        resolved = ibge.resolve_municipality(name=cidade, uf=uf)
        if resolved is None:
            console.print(f"[bold red]Município '{cidade}' não encontrado.[/bold red]")
            raise typer.Exit(code=1)
        target_geocode = resolved.geocode
    forecaster = EpidemiologicalForecaster(settings=settings, ibge_client=ibge)
    result = forecaster.forecast_municipality(geocode=target_geocode, horizon_weeks=horizon)
    console.print_json(result.model_dump_json())


@app.command("ask")
def ask(
    query: str = typer.Argument(..., help="Consulta em linguagem natural."),
    geocode: int | None = typer.Option(None, help="Código IBGE opcional do município."),
    patient_json: str | None = typer.Option(None, help="JSON opcional seguindo PatientClinicalInput."),
    no_llm: bool = typer.Option(False, help="Executa apenas motor determinístico/ML sem chamar LLM."),
) -> None:
    """Executa o grafo LangGraph completo (roteamento + RAG + GraphRAG + ML + guardrails)."""
    settings = get_settings()
    setup_logging(settings.log_level)
    llm = None if no_llm else build_chat_model(settings=settings)
    graph = build_dengue_graph(
        llm=llm,
        vector_repo=QdrantVectorRepository(settings=settings),
        graph_repo=Neo4jGraphRepository(settings=settings),
        settings=settings,
    )
    patient = PatientClinicalInput.model_validate_json(patient_json) if patient_json else None
    result = graph.invoke(
        {
            "query": query,
            "patient_data": patient,
            "municipality_geocode": geocode,
            "horizon_weeks": 4,
        },
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )
    final_resp = result["final_response"]
    console.print_json(final_resp.model_dump_json())


if __name__ == "__main__":
    app()
