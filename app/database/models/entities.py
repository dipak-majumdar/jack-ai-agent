import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.models.base import Base, JSONType, TimestampMixin, UUIDPKMixin, utcnow


class Customer(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint("identity_status IN ('anonymous','unverified','verified')", name="ck_customers_identity_status"),
    )

    name: Mapped[str | None] = mapped_column(String(200))
    email: Mapped[str | None] = mapped_column(String(320), index=True)
    phone: Mapped[str | None] = mapped_column(String(32))
    company_name: Mapped[str | None] = mapped_column(String(200))
    identity_status: Mapped[str] = mapped_column(String(16), default="anonymous")
    consent_to_contact: Mapped[bool] = mapped_column(Boolean, default=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class VisitorSession(UUIDPKMixin, Base):
    __tablename__ = "visitor_sessions"

    customer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("customers.id", ondelete="SET NULL"))
    session_token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    user_agent_summary: Mapped[str | None] = mapped_column(String(200))


class Conversation(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active','waiting_for_customer','handoff_requested','closed')",
            name="ck_conversations_status",
        ),
        Index("ix_conversations_session", "visitor_session_id"),
    )

    customer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("customers.id", ondelete="SET NULL"))
    visitor_session_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("visitor_sessions.id", ondelete="SET NULL")
    )
    status: Mapped[str] = mapped_column(String(24), default="active")
    channel: Mapped[str] = mapped_column(String(16), default="website")
    summary: Mapped[str | None] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(String(16))
    last_message_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    next_sequence_id: Mapped[int] = mapped_column(Integer, default=1)

    messages: Mapped[list["Message"]] = relationship(back_populates="conversation", cascade="all, delete-orphan")


class Message(UUIDPKMixin, Base):
    __tablename__ = "messages"
    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence_id", name="uq_messages_conversation_sequence"),
        UniqueConstraint("conversation_id", "client_message_id", name="uq_messages_client_message_id"),
        CheckConstraint("role IN ('user','assistant','tool','system')", name="ck_messages_role"),
        CheckConstraint(
            "status IN ('persisted','streaming','completed','failed')", name="ck_messages_status"
        ),
    )

    conversation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    sequence_id: Mapped[int] = mapped_column(BigInteger)
    client_message_id: Mapped[str | None] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), default="persisted")
    message_metadata: Mapped[dict] = mapped_column("metadata", JSONType, default=dict)
    model_provider: Mapped[str | None] = mapped_column(String(64))
    model_name: Mapped[str | None] = mapped_column(String(128))
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class KnowledgeDocument(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "knowledge_documents"
    __table_args__ = (
        CheckConstraint(
            "approval_status IN ('draft','approved','archived')",
            name="ck_knowledge_documents_approval_status",
        ),
        Index("ix_knowledge_documents_active", "is_active"),
    )

    title: Mapped[str] = mapped_column(String(500))
    source_type: Mapped[str] = mapped_column(String(32), index=True)  # website, faq, document, etc.
    source_url: Mapped[str | None] = mapped_column(String(2048))
    category: Mapped[str | None] = mapped_column(String(64), index=True)
    language: Mapped[str | None] = mapped_column(String(16), default="en")
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    approval_status: Mapped[str] = mapped_column(String(16), default="draft")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    owner: Mapped[str | None] = mapped_column(String(100))
    last_reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    chunks: Mapped[list["KnowledgeChunk"]] = relationship(back_populates="document", cascade="all, delete-orphan")


class KnowledgeChunk(UUIDPKMixin, Base):
    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        Index("ix_knowledge_chunks_document", "document_id"),
        Index("ix_knowledge_chunks_active", "is_active"),
        Index("ix_knowledge_chunks_embedding", "embedding", postgresql_using="hnsw", postgresql_ops={"embedding": "vector_cosine_ops"}),
        Index("ix_knowledge_chunks_search_vector", "search_vector", postgresql_using="gin"),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    heading_path: Mapped[str | None] = mapped_column(String(500))
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    embedding: Mapped[list[float]] = mapped_column(Vector(768))  # Gemini embedding-2 dimension
    embedding_provider: Mapped[str] = mapped_column(String(64))
    embedding_model: Mapped[str] = mapped_column(String(128))
    index_version: Mapped[int] = mapped_column(Integer, default=1)
    metadata_: Mapped[dict] = mapped_column("metadata", JSONType, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Full-text search vector (tsvector) - use TSVECTOR for PostgreSQL, Text for SQLite
    search_vector = mapped_column(postgresql.TSVECTOR().with_variant(Text, "sqlite"), nullable=True)

    document: Mapped[KnowledgeDocument] = relationship(back_populates="chunks")


class Lead(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "leads"
    __table_args__ = (
        CheckConstraint(
            "status IN ('new','contacted','qualified','converted','closed')",
            name="ck_leads_status",
        ),
        Index("ix_leads_customer", "customer_id"),
        Index("ix_leads_conversation", "conversation_id"),
    )

    customer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("customers.id", ondelete="SET NULL"))
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"))
    name: Mapped[str | None] = mapped_column(String(200))
    email: Mapped[str | None] = mapped_column(String(320), index=True)
    phone: Mapped[str | None] = mapped_column(String(32), index=True)
    company_name: Mapped[str | None] = mapped_column(String(200))
    service_interest: Mapped[str] = mapped_column(String(200))
    requirements: Mapped[str] = mapped_column(Text)
    budget_range: Mapped[str | None] = mapped_column(String(100))
    expected_timeline: Mapped[str | None] = mapped_column(String(100))
    preferred_contact_method: Mapped[str | None] = mapped_column(String(32))
    consent_to_contact: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16), default="new")


class Complaint(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "complaints"
    __table_args__ = (
        CheckConstraint(
            "priority IN ('low','normal','high','urgent')",
            name="ck_complaints_priority",
        ),
        CheckConstraint(
            "status IN ('new','reviewing','resolved','closed')",
            name="ck_complaints_status",
        ),
        Index("ix_complaints_customer", "customer_id"),
        Index("ix_complaints_conversation", "conversation_id"),
    )

    customer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("customers.id", ondelete="SET NULL"))
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    category: Mapped[str | None] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text)
    priority: Mapped[str] = mapped_column(String(16), default="normal")
    status: Mapped[str] = mapped_column(String(16), default="new")
    assigned_to: Mapped[str | None] = mapped_column(String(100))


class Handoff(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "handoffs"
    __table_args__ = (
        CheckConstraint(
            "destination IN ('whatsapp')",
            name="ck_handoffs_destination",
        ),
        CheckConstraint(
            "status IN ('offered','clicked','human_connected','closed')",
            name="ck_handoffs_status",
        ),
        Index("ix_handoffs_conversation", "conversation_id"),
    )

    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    reason: Mapped[str] = mapped_column(String(64))
    summary: Mapped[str] = mapped_column(Text)
    destination: Mapped[str] = mapped_column(String(16), default="whatsapp")
    status: Mapped[str] = mapped_column(String(16), default="offered")


class KnowledgeIngestionJob(UUIDPKMixin, TimestampMixin, Base):
    """Track knowledge ingestion jobs for monitoring and re-indexing."""
    __tablename__ = "knowledge_ingestion_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending','running','completed','failed','cancelled')",
            name="ck_knowledge_ingestion_jobs_status",
        ),
        CheckConstraint(
            "job_type IN ('crawl','ingest_faq','ingest_document','reindex','sitemap')",
            name="ck_knowledge_ingestion_jobs_type",
        ),
    )

    job_type: Mapped[str] = mapped_column(String(32), index=True)  # crawl, ingest_faq, ingest_document, reindex, sitemap
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    source_config: Mapped[dict] = mapped_column("metadata", JSONType, default=dict)  # URLs, category, etc.
    documents_processed: Mapped[int] = mapped_column(Integer, default=0)
    chunks_created: Mapped[int] = mapped_column(Integer, default=0)
    chunks_updated: Mapped[int] = mapped_column(Integer, default=0)
    errors: Mapped[list[str]] = mapped_column(JSONType, default=list)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_message: Mapped[str | None] = mapped_column(Text)
