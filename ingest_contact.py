import asyncio
import hashlib
from app.config import Settings
from app.database.connection import make_engine, make_session_factory
from app.database.models import KnowledgeDocument, KnowledgeChunk
from app.rag.embeddings import create_embedding_provider
from app.rag.chunker import TextChunker
from app.rag.crawler import WebsiteCrawler

async def ingest_contact():
    settings = Settings()
    engine = make_engine(settings)
    session_factory = make_session_factory(engine)
    embedding_provider = create_embedding_provider(settings)
    chunker = TextChunker(settings.rag_chunk_size, settings.rag_chunk_overlap)
    
    # Crawl contact page
    crawler = WebsiteCrawler(base_url='https://webideasole.com/', max_pages=5)
    page = await crawler._fetch_page_playwright('https://webideasole.com/contact/')
    
    if not page:
        print('Failed to fetch contact page')
        return
    
    print(f'Fetched contact page: {len(page.content)} chars')
    
    # Check if document already exists
    content_hash = hashlib.sha256(page.content.encode()).hexdigest()[:16]
    
    async with session_factory() as db:
        from sqlalchemy import select
        existing = await db.execute(
            select(KnowledgeDocument).where(
                KnowledgeDocument.content_hash == content_hash,
                KnowledgeDocument.source_type == 'website'
            )
        )
        existing_doc = existing.scalar_one_or_none()
        
        if existing_doc:
            print('Document already exists, updating...')
            doc = existing_doc
            doc.title = page.title
            doc.source_url = page.url
            doc.category = 'contact'
            doc.language = 'en'
            doc.updated_at = __import__('datetime').datetime.now(__import__('datetime').UTC)
            doc.is_active = True
            doc.version += 1
            
            # Deactivate old chunks
            from sqlalchemy import update
            await db.execute(
                update(KnowledgeChunk)
                .where(KnowledgeChunk.document_id == doc.id)
                .values(is_active=False)
            )
        else:
            doc = KnowledgeDocument(
                title=page.title,
                source_type='website',
                source_url=page.url,
                category='contact',
                language='en',
                content_hash=content_hash,
                version=1,
                approval_status='approved',
                is_active=True,
                owner='system',
            )
            db.add(doc)
            await db.flush()
        
        # Chunk and embed
        chunks = chunker.split_text(page.content)
        texts = [c.content for c in chunks]
        embeddings = await embedding_provider.embed_texts(texts)
        
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            kc = KnowledgeChunk(
                document_id=doc.id,
                chunk_index=i,
                heading_path=chunk.heading_path,
                content=chunk.content,
                content_hash=chunk.content_hash,
                embedding=embedding,
                embedding_provider=embedding_provider.model,
                embedding_model=embedding_provider.model,
                index_version=doc.version,
                metadata=chunk.metadata or {},
                is_active=True,
            )
            db.add(kc)
        
        await db.commit()
        print(f'Ingested contact page with {len(chunks)} chunks')
    
    await engine.dispose()

asyncio.run(ingest_contact())