"""Knowledge ingestion pipeline."""

import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import KnowledgeDocument, KnowledgeChunk
from app.rag.chunker import Chunk, TextChunker, chunk_faq
from app.rag.crawler import CrawledPage, WebsiteCrawler
from app.rag.embeddings import EmbeddingProvider, create_embedding_provider
from app.config import Settings


@dataclass
class IngestionResult:
    """Result of an ingestion job."""

    document_id: uuid.UUID
    chunks_created: int
    chunks_updated: int
    errors: list[str]


class IngestionPipeline:
    """Orchestrate the knowledge ingestion process."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedding_provider = create_embedding_provider(settings)
        self.chunker = TextChunker(
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
        )

    async def ingest_crawled_pages(
        self,
        db: AsyncSession,
        pages: list[CrawledPage],
        source_type: str = "website",
        category: str | None = None,
        language: str = "en",
    ) -> list[IngestionResult]:
        """Ingest a list of crawled pages."""
        results = []

        for page in pages:
            result = await self._ingest_single_page(
                db, page, source_type, category, language
            )
            results.append(result)

        await db.commit()
        return results

    async def _ingest_single_page(
        self,
        db: AsyncSession,
        page: CrawledPage,
        source_type: str,
        category: str | None,
        language: str,
    ) -> IngestionResult:
        """Ingest a single page."""
        # Check if document already exists with same content hash
        existing_doc = (
            await db.execute(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.content_hash == page.content_hash,
                    KnowledgeDocument.source_type == source_type,
                )
            )
        ).scalar_one_or_none()

        if existing_doc:
            # Update existing document
            document = existing_doc
            document.title = page.title
            document.source_url = page.url
            document.category = category
            document.language = language
            document.updated_at = datetime.now(UTC)
            document.is_active = True
            chunks_updated = await self._update_chunks(db, document, page)
            return IngestionResult(
                document_id=document.id,
                chunks_created=0,
                chunks_updated=chunks_updated,
                errors=[],
            )

        # Create new document
        document = KnowledgeDocument(
            title=page.title,
            source_type=source_type,
            source_url=page.url,
            category=category,
            language=language,
            content_hash=page.content_hash,
            version=1,
            approval_status="draft",
            is_active=True,
            owner="system",
        )
        db.add(document)
        await db.flush()

        chunks_created = await self._create_chunks(db, document, page)
        return IngestionResult(
            document_id=document.id,
            chunks_created=chunks_created,
            chunks_updated=0,
            errors=[],
        )

    async def _create_chunks(
        self, db: AsyncSession, document: KnowledgeDocument, page: CrawledPage
    ) -> int:
        """Create chunks for a new document."""
        # Determine chunking strategy based on content type
        if "faq" in (document.category or "").lower() or "faq" in page.url.lower():
            chunks = chunk_faq(
                page.content,
                chunk_size=self.settings.rag_chunk_size,
                chunk_overlap=self.settings.rag_chunk_overlap,
            )
        else:
            chunks = self.chunker.split_text(page.content)

        if not chunks:
            return 0

        # Generate embeddings
        texts = [c.content for c in chunks]
        embeddings = await self.embedding_provider.embed_texts(texts)

        # Create chunk records
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            knowledge_chunk = KnowledgeChunk(
                document_id=document.id,
                chunk_index=i,
                heading_path=chunk.heading_path,
                content=chunk.content,
                content_hash=chunk.content_hash,
                embedding=embedding,
                embedding_provider=self.embedding_provider.model,
                embedding_model=self.embedding_provider.model,
                index_version=1,
                metadata=chunk.metadata or {},
                is_active=True,
            )
            db.add(knowledge_chunk)

        return len(chunks)

    async def _update_chunks(
        self, db: AsyncSession, document: KnowledgeDocument, page: CrawledPage
    ) -> int:
        """Update chunks for an existing document."""
        # Deactivate old chunks
        from sqlalchemy import update

        await db.execute(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.document_id == document.id)
            .values(is_active=False)
        )

        # Create new chunks (same as new document)
        document.version += 1
        return await self._create_chunks(db, document, page)

    async def ingest_faq_text(
        self,
        db: AsyncSession,
        faq_text: str,
        title: str,
        category: str = "faq",
        language: str = "en",
    ) -> IngestionResult:
        """Ingest FAQ content from raw text."""
        content_hash = hashlib.sha256(faq_text.encode()).hexdigest()[:16]

        # Check for existing
        existing_doc = (
            await db.execute(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.content_hash == content_hash,
                    KnowledgeDocument.source_type == "faq",
                )
            )
        ).scalar_one_or_none()

        if existing_doc:
            document = existing_doc
            document.title = title
            document.category = category
            document.language = language
            document.updated_at = datetime.now(UTC)
            document.is_active = True
            chunks_updated = await self._update_chunks_from_text(db, document, faq_text)
            await db.commit()
            return IngestionResult(
                document_id=document.id,
                chunks_created=0,
                chunks_updated=chunks_updated,
                errors=[],
            )

        document = KnowledgeDocument(
            title=title,
            source_type="faq",
            source_url=None,
            category=category,
            language=language,
            content_hash=content_hash,
            version=1,
            approval_status="draft",
            is_active=True,
            owner="system",
        )
        db.add(document)
        await db.flush()

        chunks_created = await self._create_chunks_from_text(db, document, faq_text)
        await db.commit()
        return IngestionResult(
            document_id=document.id,
            chunks_created=chunks_created,
            chunks_updated=0,
            errors=[],
        )

    async def _create_chunks_from_text(
        self, db: AsyncSession, document: KnowledgeDocument, text: str
    ) -> int:
        chunks = chunk_faq(
            text,
            chunk_size=self.settings.rag_chunk_size,
            chunk_overlap=self.settings.rag_chunk_overlap,
        )

        if not chunks:
            return 0

        texts = [c.content for c in chunks]
        embeddings = await self.embedding_provider.embed_texts(texts)

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            knowledge_chunk = KnowledgeChunk(
                document_id=document.id,
                chunk_index=i,
                heading_path=chunk.heading_path,
                content=chunk.content,
                content_hash=chunk.content_hash,
                embedding=embedding,
                embedding_provider=self.embedding_provider.model,
                embedding_model=self.embedding_provider.model,
                index_version=document.version,
                metadata=chunk.metadata or {},
                is_active=True,
            )
            db.add(knowledge_chunk)

        return len(chunks)

    async def _update_chunks_from_text(
        self, db: AsyncSession, document: KnowledgeDocument, text: str
    ) -> int:
        from sqlalchemy import update

        await db.execute(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.document_id == document.id)
            .values(is_active=False)
        )

        document.version += 1
        return await self._create_chunks_from_text(db, document, text)

    async def reindex_all(self, db: AsyncSession) -> int:
        """Re-index all active documents with current embedding model."""
        # This would re-embed all chunks - useful when changing embedding models
        # For now, return count of documents that would need reindexing
        result = await db.execute(
            select(KnowledgeDocument).where(KnowledgeDocument.is_active == True)
        )
        documents = list(result.scalars())
        return len(documents)