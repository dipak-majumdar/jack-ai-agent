"""RAG retriever for knowledge base search."""

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import KnowledgeChunk, KnowledgeDocument
from app.rag.embeddings import EmbeddingProvider


@dataclass
class RetrievedChunk:
    """A retrieved chunk with relevance score."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    content: str
    heading_path: str | None
    source_url: str | None
    title: str
    category: str | None
    language: str | None
    score: float
    metadata: dict[str, Any]


class KnowledgeRetriever:
    """Retrieve relevant chunks from the knowledge base."""

    def __init__(
        self,
        db: AsyncSession,
        embedding_provider: EmbeddingProvider,
        top_k: int = 10,
        final_k: int = 5,
        reranker=None,
    ):
        self.db = db
        self.embedding_provider = embedding_provider
        self.top_k = top_k
        self.final_k = final_k
        self.reranker = reranker
        self._is_postgresql = db.bind.dialect.name == "postgresql" if db.bind else False

    def _format_vector(self, embedding: list[float]) -> str:
        """Format embedding list as pgvector string literal."""
        return "[" + ",".join(str(x) for x in embedding) + "]"

    async def retrieve(
        self,
        query: str,
        category: str | None = None,
        language: str | None = None,
        source_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks for a query using hybrid search (vector + keyword)."""
        if self._is_postgresql:
            chunks = await self.retrieve_hybrid(query, category, language, source_type)
        else:
            # Fallback for SQLite/testing: return empty list (no vector search)
            chunks = []

        # Apply reranker if available
        if self.reranker and chunks:
            chunks = await self.reranker.rerank(query, chunks, self.final_k)

        return chunks[: self.final_k]

    async def _retrieve_postgresql(
        self,
        query_embedding: list[float],
        category: str | None = None,
        language: str | None = None,
        source_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve using pgvector similarity search."""
        # Format embedding as pgvector string literal
        query_embedding_str = self._format_vector(query_embedding)

        sql = """
        SELECT
            kc.id as chunk_id,
            kc.document_id,
            kc.content,
            kc.heading_path,
            kc.metadata,
            kd.title,
            kd.source_url,
            kd.category,
            kd.language,
            1 - (kc.embedding <=> :query_embedding) as score
        FROM knowledge_chunks kc
        JOIN knowledge_documents kd ON kc.document_id = kd.id
        WHERE kc.is_active = true
        AND kd.is_active = true
        AND kd.approval_status = 'approved'
        """

        params = {"query_embedding": query_embedding_str, "limit": self.top_k}

        if category:
            sql += " AND kd.category = :category"
            params["category"] = category
        if language:
            sql += " AND kd.language = :language"
            params["language"] = language
        if source_type:
            sql += " AND kd.source_type = :source_type"
            params["source_type"] = source_type

        sql += " ORDER BY kc.embedding <=> :query_embedding LIMIT :limit"

        result = await self.db.execute(text(sql), params)
        rows = result.fetchall()

        chunks = [
            RetrievedChunk(
                chunk_id=row.chunk_id,
                document_id=row.document_id,
                content=row.content,
                heading_path=row.heading_path,
                source_url=row.source_url,
                title=row.title,
                category=row.category,
                language=row.language,
                score=row.score,
                metadata=row.metadata or {},
            )
            for row in rows
        ]

        return chunks

    async def retrieve_keyword(
        self,
        query: str,
        category: str | None = None,
        language: str | None = None,
        source_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve using PostgreSQL full-text search (keyword/BM25-like)."""
        if not self._is_postgresql:
            return []

        # Parse query into tsquery - handle phrases and operators
        import re
        # Simple query parsing: split by spaces, add & for AND logic
        terms = [t for t in re.split(r'\s+', query.strip()) if t]
        if not terms:
            return []
        tsquery = " & ".join(f"{term}:*" for term in terms)

        sql = """
        SELECT
            kc.id as chunk_id,
            kc.document_id,
            kc.content,
            kc.heading_path,
            kc.metadata,
            kd.title,
            kd.source_url,
            kd.category,
            kd.language,
            ts_rank_cd(kc.search_vector, plainto_tsquery('english', :query)) as score
        FROM knowledge_chunks kc
        JOIN knowledge_documents kd ON kc.document_id = kd.id
        WHERE kc.is_active = true
        AND kd.is_active = true
        AND kd.approval_status = 'approved'
        AND kc.search_vector @@ plainto_tsquery('english', :query)
        """

        params = {"query": query, "limit": self.top_k}

        if category:
            sql += " AND kd.category = :category"
            params["category"] = category
        if language:
            sql += " AND kd.language = :language"
            params["language"] = language
        if source_type:
            sql += " AND kd.source_type = :source_type"
            params["source_type"] = source_type

        sql += " ORDER BY score DESC LIMIT :limit"

        result = await self.db.execute(text(sql), params)
        rows = result.fetchall()

        chunks = [
            RetrievedChunk(
                chunk_id=row.chunk_id,
                document_id=row.document_id,
                content=row.content,
                heading_path=row.heading_path,
                source_url=row.source_url,
                title=row.title,
                category=row.category,
                language=row.language,
                score=row.score,
                metadata=row.metadata or {},
            )
            for row in rows
        ]

        return chunks

    async def retrieve_hybrid(
        self,
        query: str,
        category: str | None = None,
        language: str | None = None,
        source_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve using hybrid search (vector + keyword) with Reciprocal Rank Fusion."""
        # Get results from both searches
        vector_chunks = await self._retrieve_postgresql(
            await self.embedding_provider.embed_query(query),
            category, language, source_type
        )
        keyword_chunks = await self.retrieve_keyword(query, category, language, source_type)

        # Reciprocal Rank Fusion (RRF)
        # Score = sum(1 / (k + rank)) for each result list
        k = 60  # RRF constant
        chunk_scores: dict[str, tuple[float, RetrievedChunk]] = {}

        # Process vector results
        for rank, chunk in enumerate(vector_chunks):
            key = str(chunk.chunk_id)
            rrf_score = 1.0 / (k + rank + 1)
            if key not in chunk_scores or chunk_scores[key][0] < rrf_score:
                chunk_scores[key] = (rrf_score, chunk)

        # Process keyword results
        for rank, chunk in enumerate(keyword_chunks):
            key = str(chunk.chunk_id)
            rrf_score = 1.0 / (k + rank + 1)
            if key in chunk_scores:
                chunk_scores[key] = (chunk_scores[key][0] + rrf_score, chunk_scores[key][1])
            else:
                chunk_scores[key] = (rrf_score, chunk)

        # Sort by combined RRF score
        fused_chunks = [chunk for _, chunk in sorted(chunk_scores.values(), key=lambda x: x[0], reverse=True)]

        # Apply reranker if available
        if self.reranker and fused_chunks:
            fused_chunks = await self.reranker.rerank(query, fused_chunks, self.final_k)

        return fused_chunks[: self.final_k]


class Reranker:
    """Base class for rerankers."""

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank chunks by relevance to query."""
        return chunks[:top_k]


class MockReranker(Reranker):
    """Mock reranker for testing."""

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        return chunks[:top_k]


class CrossEncoderReranker(Reranker):
    """Cross-encoder reranker using sentence-transformers."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        self._load_model()

        # Prepare pairs for cross-encoder
        pairs = [(query, chunk.content) for chunk in chunks]

        # Get scores (run in thread pool to avoid blocking)
        import asyncio
        scores = await asyncio.get_event_loop().run_in_executor(
            None, lambda: self._model.predict(pairs)
        )

        # Combine chunks with scores and sort
        scored_chunks = list(zip(chunks, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)

        return [chunk for chunk, _ in scored_chunks[:top_k]]


def create_reranker(settings) -> Reranker | None:
    """Create a reranker based on settings."""
    provider = getattr(settings, "reranker_provider", "none").lower()
    model = getattr(settings, "reranker_model", "")

    if provider == "none" or not provider:
        return None

    if provider == "mock":
        return MockReranker()

    if provider == "cross_encoder":
        if not model:
            model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        return CrossEncoderReranker(model)

    return None


async def create_retriever(
    db: AsyncSession,
    embedding_provider: EmbeddingProvider,
    top_k: int = 10,
    final_k: int = 5,
    reranker=None,
) -> KnowledgeRetriever:
    """Factory function to create a retriever."""
    if reranker is None:
        from app.config import get_settings
        settings = get_settings()
        reranker = create_reranker(settings)

    return KnowledgeRetriever(db, embedding_provider, top_k, final_k, reranker)