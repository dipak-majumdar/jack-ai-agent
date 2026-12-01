"""LLM provider factory."""

from app.config import Settings
from app.llm.base import LLMProvider, MockLLMProvider
from app.llm.providers.nvidia_nim import NvidiaNimProvider
from app.llm.providers.openai_compatible import OpenAICompatibleProvider


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Create an LLM provider based on settings."""
    provider = settings.llm_provider.lower()

    if provider == "mock":
        return MockLLMProvider(model=settings.llm_model or "mock")

    if provider == "nvidia_nim":
        if not settings.llm_api_key:
            raise ValueError("LLM_API_KEY is required for NVIDIA NIM provider")
        if not settings.llm_model:
            raise ValueError("LLM_MODEL is required for NVIDIA NIM provider")
        return NvidiaNimProvider(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
        )

    if provider == "openai_compatible":
        if not settings.llm_api_key:
            raise ValueError("LLM_API_KEY is required for OpenAI-compatible provider")
        if not settings.llm_model:
            raise ValueError("LLM_MODEL is required for OpenAI-compatible provider")
        if not settings.llm_base_url:
            raise ValueError("LLM_BASE_URL is required for OpenAI-compatible provider")
        return OpenAICompatibleProvider(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
        )

    raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")