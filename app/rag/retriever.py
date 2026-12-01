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
    ):
        self.db = db
        self.embedding_provider = embedding_provider
        self.top_k = top_k
        self.final_k = final_k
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
        """Retrieve relevant chunks for a query."""
        # Generate query embedding
        query_embedding = await self.embedding_provider.embed_query(query)

        if self._is_postgresql:
            return await self._retrieve_postgresql(query_embedding, category, language, source_type)
        else:
            # Fallback for SQLite/testing: return empty list (no vector search)
            return []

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

    async def retrieve_hybrid(
        self,
        query: str,
        category: str | None = None,
        language: str | None = None,
        source_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve using both vector and keyword search (hybrid)."""
        # For now, just use vector search
        # TODO: Implement full hybrid search with keyword/BM25
        return await self.retrieve(query, category, language, source_type)


async def create_retriever(
    db: AsyncSession,
    embedding_provider: EmbeddingProvider,
    top_k: int = 10,
    final_k: int = 5,
) -> KnowledgeRetriever:
    """Factory function to create a retriever."""
    return KnowledgeRetriever(db, embedding_provider, top_k, final_k)