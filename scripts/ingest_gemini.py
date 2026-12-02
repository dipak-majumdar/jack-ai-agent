#!/usr/bin/env python
"""Ingest sample FAQ content into the knowledge base using Gemini embeddings."""

import asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlalchemy import update

from app.config import Settings
from app.database.connection import make_session_factory
from app.database.models import Base, KnowledgeDocument, KnowledgeChunk
from app.rag.embeddings import create_embedding_provider
from app.rag.ingestion import IngestionPipeline
from app.rag.chunker import TextChunker


# Sample FAQ content for Web Idea Solution
FAQ_CONTENT = """
Q: What services does Web Idea Solution offer?
A: Web Idea Solution offers a comprehensive range of digital services including custom website development, e-commerce solutions, web application development, mobile app development, digital marketing (SEO, SEM, social media marketing), UI/UX design, and software consulting.

Q: How much does a website cost?
A: Website pricing varies based on project scope, complexity, features, and timeline. We provide customized quotes after understanding your requirements. A basic business website typically starts from a certain range, while complex e-commerce or web applications require detailed scoping. Contact our team for a personalized quote.

Q: What is your development process?
A: Our development process follows these phases: 1) Discovery & Requirements Gathering, 2) Planning & Architecture, 3) Design & Prototyping, 4) Development & Testing, 5) Deployment & Launch, 6) Ongoing Support & Maintenance. We use agile methodology with regular client check-ins.

Q: How long does it take to build a website?
A: Timeline depends on project complexity. A basic business website typically takes 4-6 weeks. E-commerce sites take 8-12 weeks. Complex web applications can take 3-6 months. We provide detailed timelines during the planning phase.

Q: Do you offer ongoing maintenance and support?
A: Yes, we offer comprehensive maintenance packages including security updates, performance monitoring, content updates, backup management, and technical support. Our support plans are tailored to your needs.

Q: What technologies do you use?
A: We work with modern technology stacks including React, Vue.js, Node.js, Python (Django/FastAPI), PHP (Laravel), PostgreSQL, MongoDB, AWS, Docker, and more. Technology selection is based on project requirements.

Q: Can you redesign my existing website?
A: Absolutely! We specialize in website redesigns to improve user experience, modernize design, enhance performance, and align with current business goals. We analyze your current site and create a strategic redesign plan.

Q: Do you provide SEO services?
A: Yes, we offer comprehensive SEO services including technical SEO audits, on-page optimization, content strategy, link building, local SEO, and ongoing SEO management to improve search rankings and organic traffic.

Q: What is your payment structure?
A: We typically work on a milestone-based payment structure: 25% deposit to start, 50% at design approval/development midpoint, 25% at launch. Terms can be customized for larger projects.

Q: How do I get started?
A: Simply contact us through our website, WhatsApp (+91 7699753019), or email. We'll schedule a free consultation to discuss your project, understand your goals, and provide a detailed proposal and timeline.
"""

SERVICE_CONTENT = """# Web Idea Solution - Services Overview

## Custom Website Development
We build responsive, fast, and secure custom websites tailored to your brand and business needs. Our websites are built with modern frameworks, optimized for performance, and designed for conversion.

## E-commerce Solutions
Complete e-commerce platforms with product management, payment integration, inventory tracking, order management, and customer portals. We integrate with popular payment gateways and shipping providers.

## Web Application Development
Custom web applications for business process automation, customer portals, dashboards, SaaS products, and enterprise solutions. Built with scalable architecture and modern tech stacks.

## Mobile App Development
Native and cross-platform mobile applications for iOS and Android. We build apps using React Native, Flutter, or native technologies based on your requirements.

## Digital Marketing Services
### Search Engine Optimization (SEO)
Technical SEO, on-page optimization, content strategy, link building

### Search Engine Marketing (SEM)
Google Ads, Bing Ads, campaign management

### Social Media Marketing
Strategy, content creation, community management, paid social advertising

### Content Marketing
Blog writing, case studies, whitepapers, video content

## UI/UX Design
User research, wireframing, prototyping, visual design, design systems, usability testing. We create intuitive and engaging user experiences.

## Software Consulting
Technology strategy, architecture review, code audits, team augmentation, CTO-as-a-service for startups and growing companies.
"""

COMPANY_POLICIES = """# Web Idea Solution - Company Policies

## Privacy Policy
We collect only necessary information for project delivery and communication. Client data is never sold to third parties. We comply with applicable data protection regulations.

## Project Delivery Policy
We commit to agreed timelines and milestones. Changes in scope are managed through a formal change request process with impact assessment on timeline and cost.

## Support Policy
Post-launch support includes 30 days of free bug fixes. Extended support plans available. Response times: Critical - 4 hours, High - 8 hours, Normal - 24 hours.

## Refund Policy
Deposits are non-refundable once work begins. Milestone payments are due upon delivery of agreed deliverables. Disputes are resolved through mediation.

## Intellectual Property
Client owns all custom code, designs, and content created for their project. We retain rights to our proprietary frameworks and methodologies.

## Confidentiality
All project information, business data, and communications are treated as confidential. We sign NDAs upon request.
"""


async def ingest_sample_data():
    """Ingest sample FAQ and service content using real settings from .env."""
    # Use settings from .env (Supabase + Gemini)
    settings = Settings()

    print(f"Database: {settings.database_url[:50]}...")
    print(f"Embedding Provider: {settings.embedding_provider}")
    print(f"Embedding Model: {settings.embedding_model}")
    print(f"Embedding Dimensions: {settings.embedding_dimensions}")

    engine = create_async_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = make_session_factory(engine)
    embedding_provider = create_embedding_provider(settings)

    async with session_factory() as db:
        pipeline = IngestionPipeline(settings)
        pipeline.embedding_provider = embedding_provider
        pipeline.chunker = TextChunker(settings.rag_chunk_size, settings.rag_chunk_overlap)

        # Ingest FAQ
        print("\nIngesting FAQ...")
        result = await pipeline.ingest_faq_text(db, FAQ_CONTENT, "FAQ - Web Idea Solution", "faq", "en")
        print(f"FAQ ingested: {result.chunks_created} chunks created")

        # Update FAQ to approved
        await db.execute(
            update(KnowledgeDocument)
            .where(KnowledgeDocument.title == "FAQ - Web Idea Solution")
            .values(approval_status="approved")
        )

        # Ingest Services
        print("\nIngesting Services...")
        doc = KnowledgeDocument(
            title="Services Overview",
            source_type="document",
            source_url=None,
            category="services",
            language="en",
            content_hash="services_hash_v2",
            version=1,
            approval_status="approved",
            is_active=True,
            owner="system",
        )
        db.add(doc)
        await db.flush()

        chunks = pipeline.chunker.split_text(SERVICE_CONTENT, "Services")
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
                index_version=1,
                metadata=chunk.metadata or {},
                is_active=True,
            )
            db.add(kc)

        print(f"Services: {len(chunks)} chunks created")

        # Ingest Policies
        print("\nIngesting Policies...")
        doc2 = KnowledgeDocument(
            title="Company Policies",
            source_type="document",
            source_url=None,
            category="policies",
            language="en",
            content_hash="policies_hash_v2",
            version=1,
            approval_status="approved",
            is_active=True,
            owner="system",
        )
        db.add(doc2)
        await db.flush()

        chunks2 = pipeline.chunker.split_text(COMPANY_POLICIES, "Policies")
        texts2 = [c.content for c in chunks2]
        embeddings2 = await embedding_provider.embed_texts(texts2)

        for i, (chunk, embedding) in enumerate(zip(chunks2, embeddings2)):
            kc = KnowledgeChunk(
                document_id=doc2.id,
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

        print(f"Policies: {len(chunks2)} chunks created")

        await db.commit()
        print("\nSample data ingestion completed!")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(ingest_sample_data())