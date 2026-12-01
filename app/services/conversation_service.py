import uuid
from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import NotFoundError, UnauthorizedError
from app.core.security import generate_session_token, hash_session_token
from app.database.models import Conversation, Customer, Message, VisitorSession
from app.database.models.base import utcnow


async def create_conversation(
    db: AsyncSession, settings: Settings, user_agent: str | None = None
) -> tuple[Conversation, str]:
    """Create an anonymous customer, session and conversation. Returns (conversation, raw_token)."""
    customer = Customer(identity_status="anonymous")
    db.add(customer)
    await db.flush()

    token = generate_session_token()
    session = VisitorSession(
        customer_id=customer.id,
        session_token_hash=hash_session_token(token, settings.app_secret_key),
        expires_at=utcnow() + timedelta(hours=settings.session_ttl_hours),
        user_agent_summary=(user_agent or "")[:200] or None,
    )
    db.add(session)
    await db.flush()

    conversation = Conversation(customer_id=customer.id, visitor_session_id=session.id)
    db.add(conversation)
    await db.commit()
    return conversation, token


async def authenticate_session(db: AsyncSession, settings: Settings, token: str | None) -> VisitorSession:
    if not token:
        raise UnauthorizedError("Missing session token")
    digest = hash_session_token(token, settings.app_secret_key)
    session = (
        await db.execute(select(VisitorSession).where(VisitorSession.session_token_hash == digest))
    ).scalar_one_or_none()
    now = utcnow()
    if session is None or session.revoked_at is not None or _aware(session.expires_at) <= now:
        raise UnauthorizedError("Invalid or expired session token")
    session.last_seen_at = now
    return session


def _aware(dt):
    from datetime import UTC

    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


async def get_owned_conversation(
    db: AsyncSession, session: VisitorSession, conversation_id: uuid.UUID, lock: bool = False
) -> Conversation:
    stmt = select(Conversation).where(
        Conversation.id == conversation_id, Conversation.visitor_session_id == session.id
    )
    if lock:
        stmt = stmt.with_for_update()
    conversation = (await db.execute(stmt)).scalar_one_or_none()
    if conversation is None:
        # Same response for "missing" and "someone else's" to avoid leaking existence.
        raise NotFoundError("Conversation not found")
    return conversation


async def add_message(
    db: AsyncSession,
    conversation: Conversation,
    role: str,
    content: str,
    client_message_id: str | None = None,
    status: str = "persisted",
) -> tuple[Message, bool]:
    """Persist a message with the next per-conversation sequence id. Idempotent on client_message_id.

    Caller must have loaded `conversation` with lock=True so sequence allocation is race-free.
    Returns (message, created).
    """
    if client_message_id:
        existing = (
            await db.execute(
                select(Message).where(
                    Message.conversation_id == conversation.id,
                    Message.client_message_id == client_message_id,
                )
            )
        ).scalar_one_or_none()
        if existing:
            return existing, False

    seq = conversation.next_sequence_id
    message = Message(
        conversation_id=conversation.id,
        sequence_id=seq,
        client_message_id=client_message_id,
        role=role,
        content=content,
        status=status,
        message_metadata={},
    )
    db.add(message)
    await db.execute(
        update(Conversation)
        .where(Conversation.id == conversation.id)
        .values(next_sequence_id=seq + 1, last_message_at=utcnow())
    )
    await db.commit()
    return message, True


async def list_messages(
    db: AsyncSession, conversation: Conversation, after_sequence_id: int = 0, limit: int = 100
) -> list[Message]:
    stmt = (
        select(Message)
        .where(
            Message.conversation_id == conversation.id,
            Message.sequence_id > after_sequence_id,
            Message.role.in_(("user", "assistant")),  # never expose system/tool messages
        )
        .order_by(Message.sequence_id)
        .limit(limit)
    )
    return list((await db.execute(stmt)).scalars())


async def get_recent_messages(
    db: AsyncSession, conversation: Conversation, limit: int = 15
) -> list[dict]:
    """Get recent messages for context, formatted as dicts."""
    stmt = (
        select(Message)
        .where(
            Message.conversation_id == conversation.id,
            Message.role.in_(("user", "assistant")),
        )
        .order_by(Message.sequence_id.desc())
        .limit(limit)
    )
    messages = list((await db.execute(stmt)).scalars())
    messages.reverse()  # Chronological order
    return [
        {
            "role": m.role,
            "content": m.content,
            "sequence_id": m.sequence_id,
            "created_at": m.created_at.isoformat() if m.created_at else None,
        }
        for m in messages
    ]


async def add_assistant_message(
    db: AsyncSession,
    conversation: Conversation,
    content: str,
    metadata: dict | None = None,
    model_provider: str | None = None,
    model_name: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    status: str = "completed",
) -> Message:
    """Add an assistant message with full metadata."""
    seq = conversation.next_sequence_id
    message = Message(
        conversation_id=conversation.id,
        sequence_id=seq,
        role="assistant",
        content=content,
        status=status,
        message_metadata=metadata or {},
        model_provider=model_provider,
        model_name=model_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    db.add(message)
    await db.execute(
        update(Conversation)
        .where(Conversation.id == conversation.id)
        .values(next_sequence_id=seq + 1, last_message_at=utcnow())
    )
    await db.commit()
    return message
