"""Unit tests for configuration loading and GPU/model selection."""

from dengue_ai.config import Settings


def test_llava_defaults_text_model_to_llama31() -> None:
    cfg = Settings(_env_file=None, llama_model="llava", llm_local_model=None)
    assert cfg.effective_ollama_text_model == "llama3.1"


def test_explicit_local_text_model_takes_precedence() -> None:
    cfg = Settings(_env_file=None, llama_model="llava", llm_local_model="gemma3")
    assert cfg.effective_ollama_text_model == "gemma3"


def test_non_vision_llama_model_is_used_directly() -> None:
    cfg = Settings(_env_file=None, llama_model="llama3.1:latest", llm_local_model=None)
    assert cfg.effective_ollama_text_model == "llama3.1:latest"


def test_resolve_device_respects_cpu_setting() -> None:
    cfg = Settings(_env_file=None, hf_device="cpu")
    assert cfg.resolve_torch_device() == "cpu"
