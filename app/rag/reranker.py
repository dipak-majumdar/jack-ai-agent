"""Reranker for improving retrieval results."""

from abc import ABC, abstractmethod
from typing import Any

from app.rag.retriever import RetrievedChunk


class Reranker(ABC):
    """Abstract base class for rerankers."""

    @abstractmethod
    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        """Rerank chunks by relevance to query."""
        pass


class NoOpReranker(Reranker):
    """No-op reranker that returns chunks as-is."""

    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        return chunks[:top_k]


class CrossEncoderReranker(Reranker):
    """Cross-encoder based reranker (placeholder for future implementation)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        # Would load a cross-encoder model here
        # e.g., from sentence_transformers import CrossEncoder

    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        # Placeholder: would use cross-encoder to rerank
        # For now, return as-is
        return chunks[:top_k]


def create_reranker(provider: str, model: str) -> Reranker:
    """Create a reranker based on provider."""
    if provider == "none" or not provider:
        return NoOpReranker()
    if provider == "cross_encoder":
        return CrossEncoderReranker(model)
    raise ValueError(f"Unknown reranker provider: {provider}")