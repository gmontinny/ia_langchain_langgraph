"""Factories for Chat LLMs (OpenAI, Gemini, Ollama) and GPU-accelerated Embeddings."""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from dengue_ai.config import Settings, get_settings

logger = logging.getLogger(__name__)


def build_chat_model(
    settings: Settings | None = None,
    provider: Literal["openai", "gemini", "llama"] | None = None,
    temperature: float = 0.1,
) -> BaseChatModel:
    """Instantiate the configured LangChain chat model cleanly via dependency injection."""
    cfg = settings or get_settings()
    active_provider = provider or cfg.vlm_provider

    if active_provider == "openai":
        if not cfg.openai_api_key:
            raise ValueError("OPENAI_API_KEY não configurada no .env.")
        from langchain_openai import ChatOpenAI

        logger.info("Usando LLM OpenAI: %s", cfg.vlm_openai_model)
        return ChatOpenAI(
            model=cfg.vlm_openai_model,
            api_key=cfg.openai_api_key.get_secret_value(),
            temperature=temperature,
        )

    if active_provider == "gemini":
        if not cfg.gemini_api_key:
            raise ValueError("GEMINI_API_KEY não configurada no .env.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        logger.info("Usando LLM Google Gemini: %s", cfg.vlm_gemini_model)
        return ChatGoogleGenerativeAI(
            model=cfg.vlm_gemini_model,
            google_api_key=cfg.gemini_api_key.get_secret_value(),
            temperature=temperature,
        )

    if active_provider == "llama":
        from langchain_ollama import ChatOllama

        model_name = cfg.effective_ollama_text_model
        logger.info(
            "Usando LLM local Ollama: %s (base_url=%s)",
            model_name,
            cfg.llama_base_url,
        )
        return ChatOllama(
            model=model_name,
            base_url=cfg.llama_base_url,
            temperature=temperature,
        )

    raise ValueError(f"Provedor de LLM não suportado: {active_provider}")


def build_embeddings(settings: Settings | None = None) -> Embeddings:
    """Instantiate embeddings running on NVIDIA CUDA (RTX 3060) or Ollama."""
    cfg = settings or get_settings()

    if cfg.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        logger.info(
            "Usando OllamaEmbeddings: %s (%s)",
            cfg.ollama_embedding_model,
            cfg.llama_base_url,
        )
        return OllamaEmbeddings(
            model=cfg.ollama_embedding_model,
            base_url=cfg.llama_base_url,
        )

    from langchain_huggingface import HuggingFaceEmbeddings

    device = cfg.resolve_torch_device()
    logger.info(
        "Usando HuggingFaceEmbeddings: %s em device=%s",
        cfg.hf_embedding_model,
        device,
    )
    return HuggingFaceEmbeddings(
        model_name=cfg.hf_embedding_model,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
