"""Application settings loaded from environment variables (.env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, strongly-typed configuration following 12-Factor App principles."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- LLM / VLM providers (compatible with existing .env keys) ---
    vlm_provider: Literal["openai", "gemini", "llama"] = Field(
        default="llama",
        description="Provedor principal de LLM/VLM: openai | gemini | llama",
    )
    vlm_openai_model: str = Field(default="gpt-4o")
    openai_api_key: SecretStr | None = Field(default=None)

    vlm_gemini_model: str = Field(default="gemini-2.5-pro")
    gemini_api_key: SecretStr | None = Field(default=None)

    llama_model: str = Field(default="llava")
    llm_local_model: str | None = Field(
        default=None,
        description="Modelo textual no Ollama para raciocínio/JSON (ex: llama3.1).",
    )
    llama_base_url: str = Field(default="http://localhost:11434")

    # --- GPU & Embeddings ---
    hf_device: Literal["cuda", "cpu"] = Field(default="cuda")
    embedding_provider: Literal["huggingface", "ollama"] = Field(default="huggingface")
    hf_embedding_model: str = Field(default="intfloat/multilingual-e5-base")
    ollama_embedding_model: str = Field(default="nomic-embed-text")

    # --- Vector DB (Qdrant) ---
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_collection: str = Field(default="dengue_protocols_v1")

    # --- Graph DB (Neo4j) ---
    neo4j_uri: str = Field(default="bolt://localhost:7687")
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: SecretStr = Field(default=SecretStr("password123"))

    # --- App & Data ---
    log_level: str = Field(default="INFO")
    data_dir: Path = Field(default=Path("data"))
    default_municipality_geocode: int = Field(default=3550308)  # São Paulo - IBGE

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def knowledge_base_dir(self) -> Path:
        return self.data_dir / "knowledge_base"

    @property
    def effective_ollama_text_model(self) -> str:
        """Select a text-capable Ollama model for LangGraph reasoning.

        If `LLM_LOCAL_MODEL` is explicitly configured, use it. Otherwise, if
        `LLAMA_MODEL` is a vision-only model such as `llava`, default to
        `llama3.1` (widely used for tool calling and structured JSON).
        """
        if self.llm_local_model:
            return self.llm_local_model
        if self.llama_model.lower().startswith("llava"):
            return "llama3.1"
        return self.llama_model

    def resolve_torch_device(self) -> str:
        """Return 'cuda' only when configured for CUDA and GPU is actually available."""
        if self.hf_device != "cuda":
            return "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
