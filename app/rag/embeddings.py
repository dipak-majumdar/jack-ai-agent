"""Embedding provider interface and implementations."""

from abc import ABC, abstractmethod
from typing import Any

from app.config import Settings


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    def __init__(self, model: str, dimensions: int):
        self.model = model
        self.dimensions = dimensions

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        pass

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        """Generate embedding for a single query text."""
        pass


class NvidiaNimEmbeddingProvider(EmbeddingProvider):
    """NVIDIA NIM embedding provider using OpenAI-compatible API."""

    def __init__(
        self,
        model: str,
        dimensions: int,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        api_key: str = "",
    ):
        super().__init__(model, dimensions)
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        # Process in batches to avoid token limits
        batch_size = 100
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = await self.client.embeddings.create(model=self.model, input=batch)
            embeddings = [data.embedding for data in response.data]
            all_embeddings.extend(embeddings)
        return all_embeddings

    async def embed_query(self, text: str) -> list[float]:
        """Generate embedding for a single query."""
        embeddings = await self.embed_texts([text])
        return embeddings[0]


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini embedding provider using google-generativeai SDK."""

    def __init__(
        self,
        model: str,
        dimensions: int,
        api_key: str = "",
    ):
        super().__init__(model, dimensions)
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        self.client = genai

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        import google.generativeai as genai

        all_embeddings = []
        # Gemini embedding API processes one text at a time for embed_content
        for text in texts:
            try:
                result = await genai.embed_content_async(
                    model=self.model,
                    content=text,
                    task_type="retrieval_document",
                )
                embedding = result["embedding"]
                # Ensure correct dimensions (truncate or pad)
                if len(embedding) > self.dimensions:
                    embedding = embedding[: self.dimensions]
                elif len(embedding) < self.dimensions:
                    embedding = embedding + [0.0] * (self.dimensions - len(embedding))
                all_embeddings.append(embedding)
            except Exception as e:
                # Log error and use zero vector as fallback
                import logging

                logging.getLogger(__name__).error(f"Failed to embed text: {e}")
                all_embeddings.append([0.0] * self.dimensions)
        return all_embeddings

    async def embed_query(self, text: str) -> list[float]:
        """Generate embedding for a single query."""
        import google.generativeai as genai

        try:
            result = await genai.embed_content_async(
                model=self.model,
                content=text,
                task_type="retrieval_query",
            )
            embedding = result["embedding"]
            # Ensure correct dimensions
            if len(embedding) > self.dimensions:
                embedding = embedding[: self.dimensions]
            elif len(embedding) < self.dimensions:
                embedding = embedding + [0.0] * (self.dimensions - len(embedding))
            return embedding
        except Exception as e:
            import logging

            logging.getLogger(__name__).error(f"Failed to embed query: {e}")
            return [0.0] * self.dimensions


class MockEmbeddingProvider(EmbeddingProvider):
    """Mock embedding provider for testing."""

    def __init__(self, dimensions: int = 384):
        super().__init__("mock", dimensions)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        import hashlib

        embeddings = []
        for text in texts:
            # Create deterministic pseudo-embedding from text hash
            hash_val = hashlib.md5(text.encode()).hexdigest()
            # Convert to list of floats
            embedding = []
            for i in range(0, min(len(hash_val), self.dimensions * 2), 2):
                val = int(hash_val[i : i + 2], 16) / 255.0
                embedding.append(val)
            # Pad or truncate to dimensions
            while len(embedding) < self.dimensions:
                embedding.append(0.0)
            embeddings.append(embedding[: self.dimensions])
        return embeddings

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_texts([text]))[0]


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Create an embedding provider based on settings."""
    provider = settings.embedding_provider.lower() if hasattr(settings, "embedding_provider") else "mock"

    if provider == "mock":
        dims = getattr(settings, "embedding_dimensions", 384) or 384
        return MockEmbeddingProvider(dimensions=dims)

    if provider == "nvidia_nim":
        model = getattr(settings, "embedding_model", "") or ""
        if not model:
            raise ValueError("EMBEDDING_MODEL is required for NVIDIA NIM embedding provider")
        dims = getattr(settings, "embedding_dimensions", 0) or 0
        if not dims:
            raise ValueError("EMBEDDING_DIMENSIONS is required for NVIDIA NIM embedding provider")
        base_url = getattr(settings, "embedding_base_url", "https://integrate.api.nvidia.com/v1") or ""
        api_key = getattr(settings, "embedding_api_key", "") or ""
        if not api_key:
            # Fall back to LLM API key if embedding key not set
            api_key = settings.llm_api_key
        return NvidiaNimEmbeddingProvider(
            model=model,
            dimensions=dims,
            base_url=base_url,
            api_key=api_key,
        )

    if provider == "gemini":
        model = getattr(settings, "embedding_model", "") or "models/gemini-embedding-2"
        dims = getattr(settings, "embedding_dimensions", 0) or 0
        if not dims:
            raise ValueError("EMBEDDING_DIMENSIONS is required for Gemini embedding provider")
        api_key = getattr(settings, "embedding_api_key", "") or ""
        if not api_key:
            raise ValueError("EMBEDDING_API_KEY is required for Gemini embedding provider")
        return GeminiEmbeddingProvider(
            model=model,
            dimensions=dims,
            api_key=api_key,
        )

    raise ValueError(f"Unknown embedding provider: {provider}")