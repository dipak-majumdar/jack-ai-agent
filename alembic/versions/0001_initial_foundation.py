"""initial foundation: customers, sessions, conversations, messages

Revision ID: 0001
Revises:
"""
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")  # used from the RAG milestone onward

    op.create_table(
        "customers",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(200)),
        sa.Column("email", sa.String(320)),
        sa.Column("phone", sa.String(32)),
        sa.Column("company_name", sa.String(200)),
        sa.Column("identity_status", sa.String(16), nullable=False, server_default="anonymous"),
        sa.Column("consent_to_contact", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("identity_status IN ('anonymous','unverified','verified')", name="ck_customers_identity_status"),
    )
    op.create_index("ix_customers_email", "customers", ["email"])

    op.create_table(
        "visitor_sessions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("customer_id", sa.Uuid(), sa.ForeignKey("customers.id", ondelete="SET NULL")),
        sa.Column("session_token_hash", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("user_agent_summary", sa.String(200)),
    )
    op.create_index("ix_visitor_sessions_session_token_hash", "visitor_sessions", ["session_token_hash"], unique=True)

    op.create_table(
        "conversations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("customer_id", sa.Uuid(), sa.ForeignKey("customers.id", ondelete="SET NULL")),
        sa.Column("visitor_session_id", sa.Uuid(), sa.ForeignKey("visitor_sessions.id", ondelete="SET NULL")),
        sa.Column("status", sa.String(24), nullable=False, server_default="active"),
        sa.Column("channel", sa.String(16), nullable=False, server_default="website"),
        sa.Column("summary", sa.Text()),
        sa.Column("language", sa.String(16)),
        sa.Column("last_message_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("next_sequence_id", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('active','waiting_for_customer','handoff_requested','closed')",
            name="ck_conversations_status",
        ),
    )
    op.create_index("ix_conversations_session", "conversations", ["visitor_session_id"])

    op.create_table(
        "messages",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("conversation_id", sa.Uuid(), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("sequence_id", sa.BigInteger(), nullable=False),
        sa.Column("client_message_id", sa.String(64)),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="persisted"),
        sa.Column("metadata", JSONType, nullable=False),
        sa.Column("model_provider", sa.String(64)),
        sa.Column("model_name", sa.String(128)),
        sa.Column("input_tokens", sa.Integer()),
        sa.Column("output_tokens", sa.Integer()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("conversation_id", "sequence_id", name="uq_messages_conversation_sequence"),
        sa.UniqueConstraint("conversation_id", "client_message_id", name="uq_messages_client_message_id"),
        sa.CheckConstraint("role IN ('user','assistant','tool','system')", name="ck_messages_role"),
        sa.CheckConstraint("status IN ('persisted','streaming','completed','failed')", name="ck_messages_status"),
    )
    op.create_index("ix_messages_conversation_id", "messages", ["conversation_id"])


def downgrade() -> None:
    op.drop_table("messages")
    op.drop_table("conversations")
    op.drop_table("visitor_sessions")
    op.drop_table("customers")
