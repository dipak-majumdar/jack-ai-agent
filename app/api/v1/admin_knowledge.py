"""Admin API for knowledge base management."""

import uuid
from datetime import datetime, UTC
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, HttpUrl
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_db
from app.config import Settings, get_settings
from app.database.models import KnowledgeChunk, KnowledgeDocument, KnowledgeIngestionJob
from app.rag.chunker import TextChunker
from app.rag.crawler import WebsiteCrawler, crawl_sitemap
from app.rag.embeddings import create_embedding_provider
from app.rag.ingestion import IngestionPipeline

router = APIRouter(prefix="/admin/knowledge", tags=["admin-knowledge"])


# ===== Request/Response Models =====

class SourceCreate(BaseModel):
    """Create a new knowledge source."""
    title: str
    source_type: str  # website, faq, document
    source_url: HttpUrl | None = None
    category: str | None = None
    language: str = "en"


class SourceUpdate(BaseModel):
    """Update a knowledge source."""
    title: str | None = None
    category: str | None = None
    language: str | None = None
    approval_status: str | None = None  # draft, approved, archived
    is_active: bool | None = None


class SourceOut(BaseModel):
    """Knowledge source output."""
    id: uuid.UUID
    title: str
    source_type: str
    source_url: str | None
    category: str | None
    language: str
    version: int
    approval_status: str
    is_active: bool
    owner: str | None
    last_reviewed_at: str | None
    chunks_count: int
    created_at: str
    updated_at: str


class IngestionJobCreate(BaseModel):
    """Create an ingestion job."""
    job_type: str  # crawl, ingest_faq, ingest_document, reindex, sitemap
    source_config: dict[str, Any] = {}


class IngestionJobOut(BaseModel):
    """Ingestion job output."""
    id: uuid.UUID
    job_type: str
    status: str
    source_config: dict
    documents_processed: int
    chunks_created: int
    chunks_updated: int
    errors: list[str]
    started_at: str | None
    completed_at: str | None
    error_message: str | None
    created_at: str


class CrawlRequest(BaseModel):
    """Request to crawl a website."""
    base_url: HttpUrl
    max_pages: int = 50
    category: str | None = None
    language: str = "en"


class SitemapRequest(BaseModel):
    """Request to crawl from sitemap."""
    sitemap_url: HttpUrl
    max_pages: int = 100
    category: str | None = None
    language: str = "en"


class ReindexRequest(BaseModel):
    """Request to re-index all documents."""
    pass


# ===== Source Management =====

@router.get("/documents", response_model=list[SourceOut])
async def list_sources(
    approval_status: str | None = Query(None),
    source_type: str | None = Query(None),
    category: str | None = Query(None),
    limit: int = Query(50, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> list[SourceOut]:
    """List all knowledge sources with filters."""
    stmt = select(KnowledgeDocument).order_by(KnowledgeDocument.created_at.desc())

    if approval_status:
        stmt = stmt.where(KnowledgeDocument.approval_status == approval_status)
    if source_type:
        stmt = stmt.where(KnowledgeDocument.source_type == source_type)
    if category:
        stmt = stmt.where(KnowledgeDocument.category == category)

    stmt = stmt.limit(limit).offset(offset)
    result = await db.execute(stmt)
    documents = list(result.scalars())

    # Get chunk counts
    out = []
    for doc in documents:
        chunks_result = await db.execute(
            select(KnowledgeChunk).where(
                KnowledgeChunk.document_id == doc.id,
                KnowledgeChunk.is_active == True
            )
        )
        chunks_count = len(list(chunks_result.scalars()))

        out.append(SourceOut(
            id=doc.id,
            title=doc.title,
            source_type=doc.source_type,
            source_url=doc.source_url,
            category=doc.category,
            language=doc.language,
            version=doc.version,
            approval_status=doc.approval_status,
            is_active=doc.is_active,
            owner=doc.owner,
            last_reviewed_at=doc.last_reviewed_at.isoformat() if doc.last_reviewed_at else None,
            chunks_count=chunks_count,
            created_at=doc.created_at.isoformat(),
            updated_at=doc.updated_at.isoformat(),
        ))

    return out


@router.get("/documents/{document_id}", response_model=SourceOut)
async def get_source(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> SourceOut:
    """Get a single knowledge source."""
    doc = await db.get(KnowledgeDocument, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    chunks_result = await db.execute(
        select(KnowledgeChunk).where(
            KnowledgeChunk.document_id == doc.id,
            KnowledgeChunk.is_active == True
        )
    )
    chunks_count = len(list(chunks_result.scalars()))

    return SourceOut(
        id=doc.id,
        title=doc.title,
        source_type=doc.source_type,
        source_url=doc.source_url,
        category=doc.category,
        language=doc.language,
        version=doc.version,
        approval_status=doc.approval_status,
        is_active=doc.is_active,
        owner=doc.owner,
        last_reviewed_at=doc.last_reviewed_at.isoformat() if doc.last_reviewed_at else None,
        chunks_count=chunks_count,
        created_at=doc.created_at.isoformat(),
        updated_at=doc.updated_at.isoformat(),
    )


@router.patch("/documents/{document_id}", response_model=SourceOut)
async def update_source(
    document_id: uuid.UUID,
    update_data: SourceUpdate,
    db: AsyncSession = Depends(get_db),
) -> SourceOut:
    """Update a knowledge source (e.g., approve, archive)."""
    doc = await db.get(KnowledgeDocument, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    update_dict = update_data.model_dump(exclude_unset=True)
    for key, value in update_dict.items():
        setattr(doc, key, value)

    await db.commit()
    await db.refresh(doc)

    chunks_result = await db.execute(
        select(KnowledgeChunk).where(
            KnowledgeChunk.document_id == doc.id,
            KnowledgeChunk.is_active == True
        )
    )
    chunks_count = len(list(chunks_result.scalars()))

    return SourceOut(
        id=doc.id,
        title=doc.title,
        source_type=doc.source_type,
        source_url=doc.source_url,
        category=doc.category,
        language=doc.language,
        version=doc.version,
        approval_status=doc.approval_status,
        is_active=doc.is_active,
        owner=doc.owner,
        last_reviewed_at=doc.last_reviewed_at.isoformat() if doc.last_reviewed_at else None,
        chunks_count=chunks_count,
        created_at=doc.created_at.isoformat(),
        updated_at=doc.updated_at.isoformat(),
    )


@router.delete("/documents/{document_id}", status_code=204)
async def delete_source(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> None:
    """Delete a knowledge source (soft delete)."""
    doc = await db.get(KnowledgeDocument, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    doc.is_active = False
    doc.deleted_at = db.bind.dialect.normalize_timestamp(
        db.bind.dialect.dbapi_connection  # type: ignore
    ) if False else datetime.now()  # Simplified

    from datetime import datetime, UTC
    doc.deleted_at = datetime.now(UTC)
    doc.approval_status = "archived"

    await db.commit()


# ===== Ingestion Jobs =====

@router.post("/jobs", response_model=IngestionJobOut, status_code=201)
async def create_ingestion_job(
    job_data: IngestionJobCreate,
    db: AsyncSession = Depends(get_db),
) -> IngestionJobOut:
    """Create a new ingestion job."""
    job = KnowledgeIngestionJob(
        job_type=job_data.job_type,
        status="pending",
        source_config=job_data.source_config,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    return IngestionJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        source_config=job.source_config,
        documents_processed=job.documents_processed,
        chunks_created=job.chunks_created,
        chunks_updated=job.chunks_updated,
        errors=job.errors,
        started_at=job.started_at.isoformat() if job.started_at else None,
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        error_message=job.error_message,
        created_at=job.created_at.isoformat(),
    )


@router.get("/jobs", response_model=list[IngestionJobOut])
async def list_ingestion_jobs(
    status: str | None = Query(None),
    job_type: str | None = Query(None),
    limit: int = Query(50, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> list[IngestionJobOut]:
    """List ingestion jobs."""
    stmt = select(KnowledgeIngestionJob).order_by(KnowledgeIngestionJob.created_at.desc())

    if status:
        stmt = stmt.where(KnowledgeIngestionJob.status == status)
    if job_type:
        stmt = stmt.where(KnowledgeIngestionJob.job_type == job_type)

    stmt = stmt.limit(limit).offset(offset)
    result = await db.execute(stmt)
    jobs = list(result.scalars())

    return [
        IngestionJobOut(
            id=job.id,
            job_type=job.job_type,
            status=job.status,
            source_config=job.source_config,
            documents_processed=job.documents_processed,
            chunks_created=job.chunks_created,
            chunks_updated=job.chunks_updated,
            errors=job.errors,
            started_at=job.started_at.isoformat() if job.started_at else None,
            completed_at=job.completed_at.isoformat() if job.completed_at else None,
            error_message=job.error_message,
            created_at=job.created_at.isoformat(),
        )
        for job in jobs
    ]


@router.get("/jobs/{job_id}", response_model=IngestionJobOut)
async def get_ingestion_job(
    job_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> IngestionJobOut:
    """Get ingestion job details."""
    job = await db.get(KnowledgeIngestionJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return IngestionJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        source_config=job.source_config,
        documents_processed=job.documents_processed,
        chunks_created=job.chunks_created,
        chunks_updated=job.chunks_updated,
        errors=job.errors,
        started_at=job.started_at.isoformat() if job.started_at else None,
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        error_message=job.error_message,
        created_at=job.created_at.isoformat(),
    )


# ===== Ingestion Actions =====

@router.post("/crawl", response_model=IngestionJobOut, status_code=201)
async def crawl_website(
    request: CrawlRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> IngestionJobOut:
    """Crawl a website and ingest pages."""
    # Create job
    job = KnowledgeIngestionJob(
        job_type="crawl",
        status="running",
        source_config={
            "base_url": str(request.base_url),
            "max_pages": request.max_pages,
            "category": request.category,
            "language": request.language,
        },
        started_at=datetime.now(UTC),
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    try:
        # Crawl
        crawler = WebsiteCrawler(
            base_url=str(request.base_url),
            max_pages=request.max_pages,
        )
        pages = await crawler.crawl()

        # Ingest
        pipeline = IngestionPipeline(settings)
        results = await pipeline.ingest_crawled_pages(
            db, pages, source_type="website",
            category=request.category, language=request.language
        )

        total_chunks = sum(r.chunks_created for r in results)

        job.status = "completed"
        job.completed_at = datetime.now(UTC)
        job.documents_processed = len(pages)
        job.chunks_created = total_chunks
        await db.commit()

    except Exception as e:
        job.status = "failed"
        job.completed_at = datetime.now(UTC)
        job.error_message = str(e)
        job.errors = [str(e)]
        await db.commit()
        raise HTTPException(status_code=500, detail=f"Crawl failed: {e}")

    await db.refresh(job)
    return IngestionJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        source_config=job.source_config,
        documents_processed=job.documents_processed,
        chunks_created=job.chunks_created,
        chunks_updated=job.chunks_updated,
        errors=job.errors,
        started_at=job.started_at.isoformat() if job.started_at else None,
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        error_message=job.error_message,
        created_at=job.created_at.isoformat(),
    )


@router.post("/sitemap", response_model=IngestionJobOut, status_code=201)
async def crawl_sitemap_endpoint(
    request: SitemapRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> IngestionJobOut:
    """Crawl from a sitemap and ingest pages."""
    # Create job
    job = KnowledgeIngestionJob(
        job_type="sitemap",
        status="running",
        source_config={
            "sitemap_url": str(request.sitemap_url),
            "max_pages": request.max_pages,
            "category": request.category,
            "language": request.language,
        },
        started_at=datetime.now(UTC),
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    try:
        # Get URLs from sitemap
        urls = await crawl_sitemap(str(request.sitemap_url), max_pages=request.max_pages)

        # Crawl each URL
        crawler = WebsiteCrawler(
            base_url=str(request.sitemap_url).replace("/sitemap.xml", ""),
            max_pages=request.max_pages,
        )
        pages = []
        for url in urls:
            try:
                page = await crawler._fetch_page(crawler._client, url)  # type: ignore
                if page:
                    pages.append(page)
            except Exception:
                continue

        # Ingest
        pipeline = IngestionPipeline(settings)
        results = await pipeline.ingest_crawled_pages(
            db, pages, source_type="website",
            category=request.category, language=request.language
        )

        total_chunks = sum(r.chunks_created for r in results)

        job.status = "completed"
        job.completed_at = datetime.now(UTC)
        job.documents_processed = len(pages)
        job.chunks_created = total_chunks
        await db.commit()

    except Exception as e:
        job.status = "failed"
        job.completed_at = datetime.now(UTC)
        job.error_message = str(e)
        job.errors = [str(e)]
        await db.commit()
        raise HTTPException(status_code=500, detail=f"Sitemap crawl failed: {e}")

    await db.refresh(job)
    return IngestionJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        source_config=job.source_config,
        documents_processed=job.documents_processed,
        chunks_created=job.chunks_created,
        chunks_updated=job.chunks_updated,
        errors=job.errors,
        started_at=job.started_at.isoformat() if job.started_at else None,
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        error_message=job.error_message,
        created_at=job.created_at.isoformat(),
    )


class IngestFAQRequest(BaseModel):
    title: str
    faq_text: str
    category: str = "faq"
    language: str = "en"


@router.post("/ingest-faq", response_model=IngestionJobOut, status_code=201)
async def ingest_faq(
    request: IngestFAQRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> IngestionJobOut:
    """Ingest FAQ text content."""
    job = KnowledgeIngestionJob(
        job_type="ingest_faq",
        status="running",
        source_config={
            "title": request.title,
            "category": request.category,
            "language": request.language,
        },
        started_at=datetime.now(UTC),
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    try:
        pipeline = IngestionPipeline(settings)
        result = await pipeline.ingest_faq_text(db, request.faq_text, request.title, request.category, request.language)

        job.status = "completed"
        job.completed_at = datetime.now(UTC)
        job.documents_processed = 1
        job.chunks_created = result.chunks_created
        job.chunks_updated = result.chunks_updated
        job.errors = result.errors
        await db.commit()

    except Exception as e:
        job.status = "failed"
        job.completed_at = datetime.now(UTC)
        job.error_message = str(e)
        job.errors = [str(e)]
        await db.commit()
        raise HTTPException(status_code=500, detail=f"FAQ ingestion failed: {e}")

    await db.refresh(job)
    return IngestionJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        source_config=job.source_config,
        documents_processed=job.documents_processed,
        chunks_created=job.chunks_created,
        chunks_updated=job.chunks_updated,
        errors=job.errors,
        started_at=job.started_at.isoformat() if job.started_at else None,
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        error_message=job.error_message,
        created_at=job.created_at.isoformat(),
    )


class IngestDocumentRequest(BaseModel):
    title: str
    content: str
    source_type: str = "document"
    category: str | None = None
    language: str = "en"


@router.post("/ingest-document", response_model=IngestionJobOut, status_code=201)
async def ingest_document(
    request: IngestDocumentRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> IngestionJobOut:
    """Ingest a document from raw text."""
    job = KnowledgeIngestionJob(
        job_type="ingest_document",
        status="running",
        source_config={
            "title": request.title,
            "source_type": request.source_type,
            "category": request.category,
            "language": request.language,
        },
        started_at=datetime.now(UTC),
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    try:
        pipeline = IngestionPipeline(settings)

        # Create document
        from app.database.models import KnowledgeDocument, KnowledgeChunk
        import hashlib

        content_hash = hashlib.sha256(request.content.encode()).hexdigest()[:16]

        document = KnowledgeDocument(
            title=request.title,
            source_type=request.source_type,
            source_url=None,
            category=request.category,
            language=request.language,
            content_hash=content_hash,
            version=1,
            approval_status="draft",
            is_active=True,
            owner="admin",
        )
        db.add(document)
        await db.flush()

        # Chunk and embed
        chunker = TextChunker(settings.rag_chunk_size, settings.rag_chunk_overlap)
        chunks = chunker.split_text(request.content)
        texts = [c.content for c in chunks]
        embedding_provider = create_embedding_provider(settings)
        embeddings = await embedding_provider.embed_texts(texts)

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            kc = KnowledgeChunk(
                document_id=document.id,
                chunk_index=i,
                heading_path=chunk.heading_path,
                content=chunk.content,
                content_hash=chunk.content_hash,
                embedding=embedding,
                embedding_provider=embedding_provider.model,
                embedding_model=embedding_provider.model,
                index_version=1,
                metadata=chunk.metadata or {},
                is_active=True,
            )
            db.add(kc)

        await db.commit()

        job.status = "completed"
        job.completed_at = datetime.now(UTC)
        job.documents_processed = 1
        job.chunks_created = len(chunks)
        job.chunks_updated = 0
        await db.commit()

    except Exception as e:
        job.status = "failed"
        job.completed_at = datetime.now(UTC)
        job.error_message = str(e)
        job.errors = [str(e)]
        await db.commit()
        raise HTTPException(status_code=500, detail=f"Document ingestion failed: {e}")

    await db.refresh(job)
    return IngestionJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        source_config=job.source_config,
        documents_processed=job.documents_processed,
        chunks_created=job.chunks_created,
        chunks_updated=job.chunks_updated,
        errors=job.errors,
        started_at=job.started_at.isoformat() if job.started_at else None,
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        error_message=job.error_message,
        created_at=job.created_at.isoformat(),
    )


@router.post("/reindex", response_model=IngestionJobOut, status_code=201)
async def reindex_all(
    request: ReindexRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> IngestionJobOut:
    """Re-index all active documents with current embedding model."""
    job = KnowledgeIngestionJob(
        job_type="reindex",
        status="running",
        source_config={},
        started_at=datetime.now(UTC),
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    try:
        pipeline = IngestionPipeline(settings)
        count = await pipeline.reindex_all(db)

        job.status = "completed"
        job.completed_at = datetime.now(UTC)
        job.documents_processed = count
        job.chunks_created = 0  # Would be updated if actual re-embedding happens
        await db.commit()

    except Exception as e:
        job.status = "failed"
        job.completed_at = datetime.now(UTC)
        job.error_message = str(e)
        job.errors = [str(e)]
        await db.commit()
        raise HTTPException(status_code=500, detail=f"Reindex failed: {e}")

    await db.refresh(job)
    return IngestionJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        source_config=job.source_config,
        documents_processed=job.documents_processed,
        chunks_created=job.chunks_created,
        chunks_updated=job.chunks_updated,
        errors=job.errors,
        started_at=job.started_at.isoformat() if job.started_at else None,
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        error_message=job.error_message,
        created_at=job.created_at.isoformat(),
    )


# ===== Stats =====

@router.get("/stats")
async def get_knowledge_stats(
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Get knowledge base statistics."""
    from sqlalchemy import func

    # Document stats
    doc_result = await db.execute(
        select(
            KnowledgeDocument.approval_status,
            func.count(KnowledgeDocument.id)
        ).group_by(KnowledgeDocument.approval_status)
    )
    docs_by_status = {status: count for status, count in doc_result.all()}

    # Chunk stats
    chunk_result = await db.execute(
        select(func.count(KnowledgeChunk.id)).where(KnowledgeChunk.is_active == True)
    )
    active_chunks = chunk_result.scalar() or 0

    # Source type stats
    source_result = await db.execute(
        select(
            KnowledgeDocument.source_type,
            func.count(KnowledgeDocument.id)
        ).group_by(KnowledgeDocument.source_type)
    )
    docs_by_type = {source: count for source, count in source_result.all()}

    # Category stats
    cat_result = await db.execute(
        select(
            KnowledgeDocument.category,
            func.count(KnowledgeDocument.id)
        ).group_by(KnowledgeDocument.category)
    )
    docs_by_category = {cat: count for cat, count in cat_result.all()}

    return {
        "documents_by_status": docs_by_status,
        "documents_by_type": docs_by_type,
        "documents_by_category": docs_by_category,
        "active_chunks": active_chunks,
        "total_documents": sum(docs_by_status.values()),
    }


